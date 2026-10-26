// Tests can use unwrap/expect freely - panics are acceptable in test code
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Integration tests for the environment host: a registered client builds
//! conda environments for a real daemon. The fake host here never solves
//! anything; it records requests and answers with a scripted outcome, so the
//! tests run without conda or network access.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use notebook_protocol::connection::{EnvSource, LaunchSpec, PackageManager};
use notebook_sync::connect;
use runtime_doc::{KernelErrorReason, RuntimeLifecycle};
use runtimed::client::PoolClient;
use runtimed::daemon::{Daemon, DaemonConfig};
use runtimed::protocol::{NotebookRequest, NotebookResponse};
use runtimed_client::environment_host::{
    error_kind, CondaHostError, CondaHostErrorItem, CondaHostOp, CondaHostPurpose,
    CondaHostRequest, EnvironmentHostBuilder, EnvironmentHostRegistration, HostEvent,
};
use tempfile::TempDir;

const READY_TIMEOUT: Duration = Duration::from_secs(30);

fn test_config(temp_dir: &TempDir) -> DaemonConfig {
    #[cfg(windows)]
    let socket_path = {
        let unique = temp_dir
            .path()
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        std::path::PathBuf::from(format!(r"\\.\pipe\runtimed-envhost-test-{}", unique))
    };
    #[cfg(not(windows))]
    let socket_path = temp_dir.path().join("test-runtimed.sock");

    DaemonConfig {
        socket_path,
        cache_dir: temp_dir.path().join("envs"),
        blob_store_dir: temp_dir.path().join("blobs"),
        execution_store_dir: temp_dir.path().join("executions"),
        notebook_docs_dir: temp_dir.path().join("notebook-docs"),
        trusted_packages_db_path: temp_dir.path().join("trusted-packages.sqlite"),
        notebook_registry_db_path: temp_dir.path().join("notebook-registry.sqlite"),
        uv_pool_size: 0,
        conda_pool_size: 0,
        max_age_secs: 3600,
        lock_dir: Some(temp_dir.path().to_path_buf()),
        room_eviction_delay_ms: Some(50),
        use_preferred_blob_port: false,
        settings_json_path: Some(temp_dir.path().join("settings.json")),
        runtime_agent_exe: option_env!("CARGO_BIN_EXE_runtimed").map(std::path::PathBuf::from),
        ..Default::default()
    }
}

struct TestDaemon {
    _temp_dir: TempDir,
    socket_path: std::path::PathBuf,
    client: PoolClient,
    task: tokio::task::JoinHandle<()>,
}

impl TestDaemon {
    async fn start(grace: Option<Duration>) -> Self {
        let temp_dir = TempDir::new().unwrap();
        let mut config = test_config(&temp_dir);
        config.environment_host_grace = grace;
        let socket_path = config.socket_path.clone();
        let daemon = Daemon::new_for_test(config).unwrap();
        let task = tokio::spawn(async move {
            daemon.run().await.ok();
        });
        let client = PoolClient::new(socket_path.clone());
        let start = std::time::Instant::now();
        while client.ping().await.is_err() {
            assert!(start.elapsed() < READY_TIMEOUT, "daemon did not start");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Self {
            _temp_dir: temp_dir,
            socket_path,
            client,
            task,
        }
    }

    async fn shutdown(self) {
        self.client.shutdown().await.ok();
        let _ = tokio::time::timeout(Duration::from_secs(2), self.task).await;
    }
}

fn builder(id: &str) -> EnvironmentHostBuilder {
    EnvironmentHostBuilder {
        id: id.into(),
        version: Some("0.0.0-test".into()),
    }
}

/// How the fake host answers requests.
#[derive(Clone)]
enum Answer {
    /// Fail every request with this error.
    Fail(CondaHostError),
    /// Report success without creating anything.
    OkWithoutPython,
}

/// A fake host that records every request and answers with `answer`.
struct FakeHost {
    registration: Arc<EnvironmentHostRegistration>,
    requests: Arc<Mutex<Vec<CondaHostRequest>>>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeHost {
    async fn register(socket_path: &std::path::Path, host_id: &str, answer: Answer) -> Self {
        let registration = EnvironmentHostRegistration::open(socket_path, host_id, builder("fake"))
            .await
            .unwrap()
            .expect("daemon advertises the environment host capability");
        let registration = Arc::new(registration);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let task = {
            let registration = registration.clone();
            let requests = requests.clone();
            tokio::spawn(async move {
                while let Some(event) = registration.next_event().await {
                    if let HostEvent::Request { id, request } = event {
                        requests.lock().unwrap().push(request);
                        let _ = match &answer {
                            Answer::Fail(error) => registration.respond_error(&id, error.clone()),
                            Answer::OkWithoutPython => registration.respond_ok(&id, None),
                        };
                    }
                }
            })
        };
        Self {
            registration,
            requests,
            task,
        }
    }

    fn requests(&self) -> Vec<CondaHostRequest> {
        self.requests.lock().unwrap().clone()
    }

    async fn wait_for_request(&self) -> CondaHostRequest {
        let deadline = tokio::time::Instant::now() + READY_TIMEOUT;
        loop {
            if let Some(request) = self.requests().into_iter().next() {
                return request;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the environment host never received a request"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    fn close(self) {
        self.registration.close();
        self.task.abort();
    }
}

async fn conda_inline_notebook(socket_path: &std::path::Path) -> notebook_sync::DocHandle {
    let result = connect::connect_create(
        socket_path.to_path_buf(),
        connect::CreateNotebookSpec {
            actor_label: "env-host-test".into(),
            package_manager: Some(PackageManager::Conda),
            dependencies: vec!["pillow=8.4.0".to_string()],
            ..connect::CreateNotebookSpec::new("python")
        },
    )
    .await
    .expect("create notebook with conda deps");
    let handle = result.handle;
    tokio::time::timeout(READY_TIMEOUT, handle.await_session_ready())
        .await
        .expect("session ready in time")
        .expect("session ready");
    handle.confirm_sync().await.unwrap();
    handle
}

async fn launch_conda_inline(handle: &notebook_sync::DocHandle) -> NotebookResponse {
    handle
        .send_request(NotebookRequest::LaunchKernel {
            kernel_type: "python".to_string(),
            env_source: LaunchSpec::Concrete(EnvSource::Inline(PackageManager::Conda)),
            notebook_path: None,
        })
        .await
        .unwrap()
}

async fn wait_for_state(
    handle: &notebook_sync::DocHandle,
    predicate: impl Fn(&runtime_doc::RuntimeState) -> bool,
) -> runtime_doc::RuntimeState {
    let deadline = tokio::time::Instant::now() + READY_TIMEOUT;
    loop {
        let state = handle.get_runtime_state().unwrap();
        if predicate(&state) || tokio::time::Instant::now() >= deadline {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

#[tokio::test]
async fn daemon_advertises_capability_and_allows_one_host() {
    let daemon = TestDaemon::start(None).await;
    let info = daemon.client.daemon_info().await.unwrap();
    let capability = info.environment_host.expect("capability advertised");
    assert_eq!(capability.protocol, 1);
    assert!(capability.active_host_id.is_none());

    let first =
        FakeHost::register(&daemon.socket_path, "first-host", Answer::OkWithoutPython).await;
    let info = daemon.client.daemon_info().await.unwrap();
    let capability = info.environment_host.unwrap();
    assert_eq!(capability.active_host_id.as_deref(), Some("first-host"));
    assert_eq!(capability.active_builder.unwrap().id, "fake");

    let second =
        EnvironmentHostRegistration::open(&daemon.socket_path, "second-host", builder("fake"))
            .await;
    assert!(
        matches!(second, Err(runtimed::client::ClientError::DaemonError(ref m)) if m.contains("first-host")),
        "a second host must be rejected with the holder named"
    );

    first.close();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let info = daemon.client.daemon_info().await.unwrap();
        if info.environment_host.unwrap().active_host_id.is_none() {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "closing the registration must free the slot"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let replacement =
        FakeHost::register(&daemon.socket_path, "second-host", Answer::OkWithoutPython).await;
    replacement.close();
    daemon.shutdown().await;
}

#[tokio::test]
async fn host_failure_is_published_as_structured_env_error() {
    let daemon = TestDaemon::start(None).await;
    let mut error = CondaHostError::new(
        error_kind::POLICY_BLOCKED,
        "A package this notebook needs is blocked.",
    );
    error.items = vec![CondaHostErrorItem {
        label: "pillow 8.4.0".into(),
        detail: Some("blocked by policy".into()),
    }];
    error.details = serde_json::json!({"private": "host data"});
    let host = FakeHost::register(&daemon.socket_path, "test-host", Answer::Fail(error)).await;
    let handle = conda_inline_notebook(&daemon.socket_path).await;

    // Auto-launch may already be preparing the env; either attempt must end
    // in the same published failure.
    let response = launch_conda_inline(&handle).await;
    assert!(
        !matches!(response, NotebookResponse::KernelLaunched { .. }),
        "a host failure must not launch a kernel, got {response:?}"
    );

    let request = host.wait_for_request().await;
    assert_eq!(request.op, CondaHostOp::Create);
    assert_eq!(request.purpose, CondaHostPurpose::Inline);
    assert!(request.specs.contains(&"pillow=8.4.0".to_string()));
    assert!(request.specs.iter().any(|s| s.starts_with("ipykernel")));
    assert!(
        request.python.is_none(),
        "no Python was declared, so none is forced"
    );
    assert!(request.default_python.is_some());
    assert!(request.notebook_id.is_some());
    assert!(
        request.prefix.contains("inline-envs"),
        "inline envs live in the inline cache: {}",
        request.prefix
    );

    let state = wait_for_state(&handle, |s| s.env.error.is_some()).await;
    assert_eq!(state.kernel.lifecycle, RuntimeLifecycle::Error);
    assert_eq!(
        state.kernel.error_reason.as_deref(),
        Some(KernelErrorReason::CondaEnvHostFailed.as_str())
    );
    let env_error = state.env.error.expect("env.error is published");
    assert_eq!(env_error.kind, "policy_blocked");
    assert_eq!(env_error.host_id.as_deref(), Some("test-host"));
    assert_eq!(env_error.items[0].label, "pillow 8.4.0");
    assert!(
        state
            .kernel
            .error_details
            .as_deref()
            .unwrap_or_default()
            .contains("Test Host"),
        "error_details names the host for older clients"
    );

    host.close();
    daemon.shutdown().await;
}

#[tokio::test]
async fn ok_without_python_is_reported_as_host_unavailable() {
    let daemon = TestDaemon::start(None).await;
    let host = FakeHost::register(&daemon.socket_path, "test-host", Answer::OkWithoutPython).await;
    let handle = conda_inline_notebook(&daemon.socket_path).await;

    let _ = launch_conda_inline(&handle).await;
    host.wait_for_request().await;
    let state = wait_for_state(&handle, |s| {
        s.kernel.error_reason.as_deref()
            == Some(KernelErrorReason::CondaEnvHostUnavailable.as_str())
    })
    .await;
    assert_eq!(
        state.kernel.error_reason.as_deref(),
        Some(KernelErrorReason::CondaEnvHostUnavailable.as_str())
    );
    assert_eq!(state.env.error.unwrap().kind, "host_unavailable");

    host.close();
    daemon.shutdown().await;
}

#[tokio::test]
async fn grace_period_holds_conda_builds_until_a_host_registers() {
    let daemon = TestDaemon::start(Some(Duration::from_secs(60))).await;
    let handle = conda_inline_notebook(&daemon.socket_path).await;

    let launch = {
        let handle = handle.clone();
        tokio::spawn(async move { launch_conda_inline(&handle).await })
    };
    let state = wait_for_state(&handle, |s| {
        s.env
            .progress
            .as_ref()
            .and_then(|p| p.get("phase"))
            .and_then(|p| p.as_str())
            == Some("awaiting_environment_host")
    })
    .await;
    assert_eq!(
        state
            .env
            .progress
            .as_ref()
            .and_then(|p| p.get("phase"))
            .and_then(|p| p.as_str()),
        Some("awaiting_environment_host"),
        "a conda build during the grace period waits for the host"
    );

    let host = FakeHost::register(
        &daemon.socket_path,
        "late-host",
        Answer::Fail(CondaHostError::new(error_kind::SOLVE_FAILED, "no solution")),
    )
    .await;
    let request = host.wait_for_request().await;
    assert_eq!(request.purpose, CondaHostPurpose::Inline);
    let response = tokio::time::timeout(READY_TIMEOUT, launch)
        .await
        .unwrap()
        .unwrap();
    assert!(!matches!(response, NotebookResponse::KernelLaunched { .. }));
    let state = wait_for_state(&handle, |s| s.env.error.is_some()).await;
    assert_eq!(state.env.error.unwrap().kind, "solve_failed");

    host.close();
    daemon.shutdown().await;
}

#[tokio::test]
async fn new_conda_notebooks_record_host_default_channels() {
    let daemon = TestDaemon::start(None).await;
    let host = FakeHost::register(&daemon.socket_path, "test-host", Answer::OkWithoutPython).await;
    let result = connect::connect_create(
        daemon.socket_path.clone(),
        connect::CreateNotebookSpec {
            actor_label: "env-host-test".into(),
            package_manager: Some(PackageManager::Conda),
            ..connect::CreateNotebookSpec::new("python")
        },
    )
    .await
    .unwrap();
    let handle = result.handle;
    tokio::time::timeout(READY_TIMEOUT, handle.await_session_ready())
        .await
        .unwrap()
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let conda = loop {
        if let Some(conda) = handle.get_notebook_metadata().and_then(|m| m.runt.conda) {
            break conda;
        }
        assert!(tokio::time::Instant::now() < deadline, "no conda metadata");
        tokio::time::sleep(Duration::from_millis(25)).await;
    };
    assert!(
        conda.channels.is_empty(),
        "with a host registered, a new conda notebook defers to the host's channels: {:?}",
        conda.channels
    );
    host.close();
    daemon.shutdown().await;
}
