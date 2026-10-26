//! Environment host registry: an embedding application builds conda
//! environments for the daemon.
//!
//! While a host holds the registration (see
//! `runtimed_client::environment_host` for the wire contract), every conda
//! environment the daemon would create or change with rattler is sent to the
//! host instead, and the daemon never falls back to rattler for that work.
//! Without a registration nothing changes.
//!
//! The registration is memory-only and owned by one connection: one active
//! host per daemon, a lease renewed by the host, and release on disconnect.
//!
//! An optional startup grace period (`runtimed run
//! --environment-host-grace-secs`) holds conda pool warming and conda builds
//! until a host registers or the period ends, so a daemon spawned by a host
//! does nothing with rattler before the host had a chance to register.
//!
//! Locking: only `std::sync::Mutex`, never held across `.await`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kernel_env::progress::{EnvProgressPhase, ProgressHandler};
use notebook_protocol::connection::{self, EnvironmentHostBuilder};
use runtime_doc::{EnvError, EnvErrorItem, KernelErrorReason};
use runtimed_client::environment_host::{
    error_kind, valid_slug, CondaHostError, CondaHostRequest, DaemonToHost, EnvironmentHostInfo,
    HostToDaemon, ENVIRONMENT_HOST_PROTOCOL, LEASE,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;
use tracing::{info, warn};

/// How long the daemon waits for one create/install.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// A stalled host must not hold up connection cleanup or lease checks.
const WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// How often the connection loop checks the lease.
const LEASE_CHECK: Duration = Duration::from_secs(5);

/// `env.error.kind` for failures where no host answered.
pub const HOST_UNAVAILABLE_KIND: &str = "host_unavailable";

struct Pending {
    reply: oneshot::Sender<Result<Option<Vec<String>>, CondaHostError>>,
    progress: Arc<dyn ProgressHandler>,
}

type PendingMap = Arc<Mutex<HashMap<String, Pending>>>;

struct Active {
    owner: uuid::Uuid,
    host_id: String,
    builder: EnvironmentHostBuilder,
    outgoing: mpsc::UnboundedSender<DaemonToHost>,
    pending: PendingMap,
    expires: Instant,
}

impl Active {
    fn is_live(&self) -> bool {
        !self.outgoing.is_closed() && self.expires > Instant::now()
    }
}

/// Startup grace state. The grace ends at `deadline` or as soon as any host
/// registers, and is never re-armed afterwards.
#[derive(Default)]
struct Grace {
    deadline: Option<Instant>,
}

/// The daemon's single environment host slot.
pub struct EnvironmentHostRegistry {
    active: Mutex<Option<Active>>,
    grace: Mutex<Grace>,
    /// Bumped whenever the registration changes, so waiters can re-check.
    changed: watch::Sender<u64>,
    /// Whether this registry is the process's daemon registry and mirrors
    /// the active host into [`active_host_display_name`].
    publishes_process_name: bool,
}

/// Display name of the host registered with this process's daemon, for UI
/// copy produced where no daemon handle is available (the project trust
/// summary). `None` when no host is registered.
static ACTIVE_HOST_DISPLAY_NAME: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// See [`ACTIVE_HOST_DISPLAY_NAME`].
pub fn active_host_display_name() -> Option<String> {
    ACTIVE_HOST_DISPLAY_NAME
        .read()
        .ok()
        .and_then(|name| name.clone())
}

impl Default for EnvironmentHostRegistry {
    fn default() -> Self {
        Self::with_grace(None)
    }
}

impl EnvironmentHostRegistry {
    /// A registry whose startup grace runs for `grace` from now.
    pub fn with_grace(grace: Option<Duration>) -> Self {
        let (changed, _) = watch::channel(0);
        Self {
            active: Mutex::new(None),
            grace: Mutex::new(Grace {
                deadline: grace
                    .filter(|grace| !grace.is_zero())
                    .map(|grace| Instant::now() + grace),
            }),
            changed,
            publishes_process_name: false,
        }
    }

    /// The daemon's registry: also mirrors the active host's display name
    /// for [`active_host_display_name`].
    pub fn for_daemon(grace: Option<Duration>) -> Self {
        Self {
            publishes_process_name: true,
            ..Self::with_grace(grace)
        }
    }

    /// The registered host, if its connection is alive and its lease current.
    pub fn current(&self) -> Option<EnvironmentHostHandle> {
        let guard = self.active.lock().ok()?;
        let active = guard.as_ref().filter(|active| active.is_live())?;
        Some(EnvironmentHostHandle {
            host_id: active.host_id.clone(),
            builder: active.builder.clone(),
            outgoing: active.outgoing.clone(),
            pending: active.pending.clone(),
            notebook_id: None,
        })
    }

    /// Capability and active registration for `Response::DaemonInfo`.
    pub fn info(&self) -> EnvironmentHostInfo {
        let current = self.current();
        EnvironmentHostInfo {
            protocol: ENVIRONMENT_HOST_PROTOCOL,
            active_host_id: current.as_ref().map(|host| host.host_id.clone()),
            active_builder: current.map(|host| host.builder),
        }
    }

    /// The startup grace period is still running: no host has registered
    /// yet and the deadline has not passed.
    pub fn grace_open(&self) -> bool {
        self.grace_deadline().is_some()
    }

    fn grace_deadline(&self) -> Option<Instant> {
        let mut grace = self.grace.lock().ok()?;
        match grace.deadline {
            Some(deadline) if deadline > Instant::now() => Some(deadline),
            Some(_) => {
                grace.deadline = None;
                None
            }
            None => None,
        }
    }

    fn close_grace(&self) {
        if let Ok(mut grace) = self.grace.lock() {
            grace.deadline = None;
        }
    }

    /// The host that must build conda environments right now.
    ///
    /// Returns immediately when a host is registered or the grace period is
    /// over. During the grace period, reports
    /// [`EnvProgressPhase::AwaitingEnvironmentHost`] and waits until a host
    /// registers or the period ends.
    pub async fn wait_for_host(
        &self,
        progress: Option<&dyn ProgressHandler>,
    ) -> Option<EnvironmentHostHandle> {
        let mut changes = self.changed.subscribe();
        let mut reported = false;
        loop {
            if let Some(host) = self.current() {
                return Some(host);
            }
            let deadline = self.grace_deadline()?;
            if !reported {
                reported = true;
                info!("[env-host] conda build waiting for an environment host to register");
                if let Some(progress) = progress {
                    progress.on_progress("conda", EnvProgressPhase::AwaitingEnvironmentHost);
                }
            }
            tokio::select! {
                changed = changes.changed() => {
                    if changed.is_err() {
                        return self.current();
                    }
                }
                _ = tokio::time::sleep_until(deadline) => {}
            }
        }
    }

    /// Resolves once the conda pool may warm: the grace period is over and
    /// no host is registered. Used by the conda warming loop.
    pub fn conda_pool_blocked(&self) -> bool {
        self.grace_open() || self.current().is_some()
    }

    fn try_register(
        &self,
        host_id: &str,
        builder: &EnvironmentHostBuilder,
        outgoing: mpsc::UnboundedSender<DaemonToHost>,
        pending: PendingMap,
    ) -> Result<uuid::Uuid, String> {
        let owner = {
            let mut guard = self
                .active
                .lock()
                .map_err(|_| "environment host registry poisoned".to_string())?;
            if let Some(active) = guard.as_ref().filter(|active| active.is_live()) {
                return Err(active.host_id.clone());
            }
            let owner = uuid::Uuid::new_v4();
            *guard = Some(Active {
                owner,
                host_id: host_id.to_string(),
                builder: builder.clone(),
                outgoing,
                pending,
                expires: Instant::now() + LEASE,
            });
            owner
        };
        self.close_grace();
        self.notify();
        Ok(owner)
    }

    fn renew(&self, owner: uuid::Uuid) {
        if let Ok(mut guard) = self.active.lock() {
            if let Some(active) = guard.as_mut().filter(|active| active.owner == owner) {
                active.expires = Instant::now() + LEASE;
            }
        }
    }

    fn is_current_owner(&self, owner: uuid::Uuid) -> bool {
        self.active
            .lock()
            .ok()
            .and_then(|guard| {
                guard
                    .as_ref()
                    .map(|active| active.owner == owner && active.expires > Instant::now())
            })
            .unwrap_or(false)
    }

    fn unregister(&self, owner: uuid::Uuid) {
        let removed = match self.active.lock() {
            Ok(mut guard) if guard.as_ref().is_some_and(|active| active.owner == owner) => {
                *guard = None;
                true
            }
            _ => false,
        };
        if removed {
            self.notify();
        }
    }

    fn notify(&self) {
        if self.publishes_process_name {
            let name = self
                .active
                .lock()
                .ok()
                .and_then(|guard| guard.as_ref().map(|active| display_name(&active.host_id)));
            if let Ok(mut slot) = ACTIVE_HOST_DISPLAY_NAME.write() {
                *slot = name;
            }
        }
        self.changed.send_modify(|generation| {
            *generation = generation.wrapping_add(1);
        });
    }
}

/// Serve one `Handshake::EnvironmentHost` connection until it closes or its
/// lease lapses.
pub async fn serve_connection<S>(
    registry: Arc<EnvironmentHostRegistry>,
    host_id: String,
    builder: EnvironmentHostBuilder,
    stream: S,
) -> anyhow::Result<()>
where
    S: AsyncRead + AsyncWrite + Send + 'static,
{
    let (mut reader, mut writer) = tokio::io::split(stream);
    let invalid = if !valid_slug(&host_id) {
        Some("invalid host_id")
    } else if !valid_slug(&builder.id) {
        Some("invalid builder id")
    } else {
        None
    };
    if let Some(reason) = invalid {
        send_host_frame(
            &mut writer,
            &DaemonToHost::Rejected {
                reason: reason.into(),
                holder: None,
            },
        )
        .await?;
        return Ok(());
    }

    let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<DaemonToHost>();
    let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
    let owner = match registry.try_register(&host_id, &builder, outgoing_tx, pending.clone()) {
        Ok(owner) => owner,
        Err(holder) => {
            info!("[env-host] rejected {host_id}: {holder} already registered");
            send_host_frame(
                &mut writer,
                &DaemonToHost::Rejected {
                    reason: "another environment host is registered".into(),
                    holder: Some(holder),
                },
            )
            .await?;
            return Ok(());
        }
    };
    info!(
        "[env-host] {host_id} registered (builder {} {})",
        builder.id,
        builder.version.as_deref().unwrap_or("-")
    );
    if let Err(error) = send_host_frame(
        &mut writer,
        &DaemonToHost::Registered {
            protocol: ENVIRONMENT_HOST_PROTOCOL,
        },
    )
    .await
    {
        outgoing_rx.close();
        registry.unregister(owner);
        if let Ok(mut map) = pending.lock() {
            map.clear();
        }
        return Err(error);
    }

    // A dedicated reader keeps frame reads out of `select!`, so a frame is
    // never half-read when another branch wins.
    let (incoming_tx, mut incoming_rx) = mpsc::unbounded_channel::<HostToDaemon>();
    let reader_task = tokio::spawn(async move {
        loop {
            match connection::recv_json_frame::<_, HostToDaemon>(&mut reader).await {
                Ok(Some(message)) => {
                    if incoming_tx.send(message).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    warn!("[env-host] read failed: {error}");
                    break;
                }
            }
        }
    });

    let mut lease_check = tokio::time::interval(LEASE_CHECK);
    lease_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let result: anyhow::Result<()> = loop {
        tokio::select! {
            message = outgoing_rx.recv() => {
                let Some(message) = message else { break Ok(()); };
                if let Err(error) = send_host_frame(&mut writer, &message).await {
                    break Err(error);
                }
            }
            message = incoming_rx.recv() => {
                match message {
                    None | Some(HostToDaemon::Close) => break Ok(()),
                    Some(HostToDaemon::Renew) => registry.renew(owner),
                    Some(HostToDaemon::Response { id, ok, error, channels_used }) => {
                        let entry = pending.lock().ok().and_then(|mut map| map.remove(&id));
                        match entry {
                            Some(entry) => {
                                let outcome = if ok {
                                    Ok(channels_used)
                                } else {
                                    Err(error.unwrap_or_else(|| CondaHostError::new(
                                        error_kind::INTERNAL,
                                        "the environment host reported a failure without details",
                                    )))
                                };
                                let _ = entry.reply.send(outcome);
                            }
                            None => warn!("[env-host] response for unknown or cancelled request {id}"),
                        }
                    }
                    Some(HostToDaemon::Progress { id, phase }) => {
                        let handler = pending
                            .lock()
                            .ok()
                            .and_then(|map| map.get(&id).map(|p| p.progress.clone()));
                        match (handler, serde_json::from_value::<EnvProgressPhase>(phase)) {
                            (Some(handler), Ok(phase)) => handler.on_progress("conda", phase),
                            (_, Err(error)) => warn!("[env-host] dropped progress for {id}: {error}"),
                            (None, Ok(_)) => {}
                        }
                    }
                }
            }
            _ = lease_check.tick() => {
                if !registry.is_current_owner(owner) {
                    info!("[env-host] {host_id} lease lapsed");
                    break Ok(());
                }
            }
        }
    };

    outgoing_rx.close();
    registry.unregister(owner);
    // Dropping the reply senders fails every waiting request as disconnected.
    if let Ok(mut map) = pending.lock() {
        map.clear();
    }
    reader_task.abort();
    let _ = reader_task.await;
    info!("[env-host] {host_id} unregistered");
    result
}

/// An error is terminal: a timed-out write may have sent only part of a frame.
async fn send_host_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    message: &DaemonToHost,
) -> anyhow::Result<()> {
    tokio::time::timeout(WRITE_TIMEOUT, connection::send_json_frame(writer, message))
        .await
        .map_err(|_| anyhow::anyhow!("environment host write timed out"))?
}

/// Why a host-backed environment operation failed.
#[derive(Debug, Clone)]
pub enum EnvironmentHostErrorKind {
    /// The host answered with an error.
    Host(CondaHostError),
    /// The host disconnected or its lease lapsed while the request waited.
    Disconnected,
    /// The host did not answer within the request timeout.
    Timeout,
    /// The host reported success but the prefix has no Python.
    MissingPython(PathBuf),
    /// The environment was built by a host that is no longer registered.
    NotRegistered,
}

/// A failed host-backed environment operation.
#[derive(Debug, Clone)]
pub struct EnvironmentHostError {
    pub host_id: String,
    pub kind: EnvironmentHostErrorKind,
}

impl EnvironmentHostError {
    /// The environment was built by `builder_tag`'s host, which is gone.
    pub fn not_registered(builder_tag: &str) -> Self {
        Self {
            host_id: host_id_from_tag(builder_tag).to_string(),
            kind: EnvironmentHostErrorKind::NotRegistered,
        }
    }

    /// The `KernelErrorReason` to publish for this failure.
    pub fn reason(&self) -> KernelErrorReason {
        match self.kind {
            EnvironmentHostErrorKind::Host(_) => KernelErrorReason::CondaEnvHostFailed,
            _ => KernelErrorReason::CondaEnvHostUnavailable,
        }
    }

    /// Structured error for RuntimeStateDoc `env.error`. Host `details`
    /// stay out of the document.
    pub fn to_env_error(&self) -> EnvError {
        match &self.kind {
            EnvironmentHostErrorKind::Host(error) => EnvError {
                kind: error.kind.clone(),
                message: error.message.clone(),
                items: error
                    .items
                    .iter()
                    .map(|item| EnvErrorItem {
                        label: item.label.clone(),
                        detail: item.detail.clone(),
                    })
                    .collect(),
                host_id: Some(self.host_id.clone()),
            },
            _ => EnvError {
                kind: HOST_UNAVAILABLE_KIND.to_string(),
                message: self.unavailable_message(),
                items: Vec::new(),
                host_id: Some(self.host_id.clone()),
            },
        }
    }

    fn unavailable_message(&self) -> String {
        let host = display_name(&self.host_id);
        match &self.kind {
            EnvironmentHostErrorKind::Host(error) => error.message.clone(),
            EnvironmentHostErrorKind::Disconnected => {
                format!("{host} disconnected before the environment was ready.")
            }
            EnvironmentHostErrorKind::Timeout => {
                format!("{host} did not finish the environment in time.")
            }
            EnvironmentHostErrorKind::MissingPython(path) => format!(
                "{host} reported success, but no Python was found at {}.",
                path.display()
            ),
            EnvironmentHostErrorKind::NotRegistered => format!(
                "This environment is managed by {host}, which is not connected. \
                 Open the notebook in {host} or restart it there."
            ),
        }
    }
}

impl std::fmt::Display for EnvironmentHostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let host = display_name(&self.host_id);
        match &self.kind {
            EnvironmentHostErrorKind::Host(error) => write!(f, "{host}: {}", error.message),
            _ => f.write_str(&self.unavailable_message()),
        }
    }
}

impl std::error::Error for EnvironmentHostError {}

/// A cheap handle to the registered host.
#[derive(Clone)]
pub struct EnvironmentHostHandle {
    host_id: String,
    builder: EnvironmentHostBuilder,
    outgoing: mpsc::UnboundedSender<DaemonToHost>,
    pending: PendingMap,
    notebook_id: Option<String>,
}

impl std::fmt::Debug for EnvironmentHostHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvironmentHostHandle")
            .field("host_id", &self.host_id)
            .field("builder", &self.builder)
            .field("notebook_id", &self.notebook_id)
            .finish()
    }
}

impl EnvironmentHostHandle {
    /// The same host, tagging every request with the notebook it serves.
    pub fn for_notebook(&self, notebook_id: uuid::Uuid) -> Self {
        Self {
            notebook_id: Some(notebook_id.to_string()),
            ..self.clone()
        }
    }

    pub fn host_id(&self) -> &str {
        &self.host_id
    }

    pub fn builder(&self) -> &EnvironmentHostBuilder {
        &self.builder
    }

    /// Cache-key tag for environments this host builds:
    /// `<host_id>/<builder_id>`. The builder version is deliberately absent.
    pub fn builder_tag(&self) -> String {
        builder_tag(&self.host_id, &self.builder.id)
    }

    /// Human-readable host name: `kilo-desktop` → `Kilo Desktop`.
    pub fn display_name(&self) -> String {
        display_name(&self.host_id)
    }

    fn error(&self, kind: EnvironmentHostErrorKind) -> EnvironmentHostError {
        EnvironmentHostError {
            host_id: self.host_id.clone(),
            kind,
        }
    }

    /// Send one request and wait for the host's answer. Returns the
    /// channels the host reported using, if any.
    pub async fn run(
        &self,
        mut request: CondaHostRequest,
        progress: Arc<dyn ProgressHandler>,
    ) -> Result<Option<Vec<String>>, EnvironmentHostError> {
        if request.notebook_id.is_none() {
            request.notebook_id = self.notebook_id.clone();
        }
        let id = uuid::Uuid::new_v4().to_string();
        let (reply, answer) = oneshot::channel();
        if let Ok(mut map) = self.pending.lock() {
            map.insert(id.clone(), Pending { reply, progress });
        }
        info!(
            "[env-host] {} {:?} {:?} prefix={} file={} specs={:?} channels={:?}",
            self.host_id,
            request.op,
            request.purpose,
            request.prefix,
            request.environment_file.as_deref().unwrap_or("-"),
            request.specs,
            request.channels
        );
        let started = std::time::Instant::now();
        // Armed until an answer arrives: a timeout or a dropped caller
        // (cancelled launch) removes the entry and tells the host to stop.
        let mut guard = CancelOnDrop {
            id: id.clone(),
            outgoing: self.outgoing.clone(),
            pending: self.pending.clone(),
            armed: true,
        };
        if self
            .outgoing
            .send(DaemonToHost::Request {
                id: id.clone(),
                request,
            })
            .is_err()
        {
            guard.armed = false;
            if let Ok(mut map) = self.pending.lock() {
                map.remove(&id);
            }
            return Err(self.error(EnvironmentHostErrorKind::Disconnected));
        }
        let result = match tokio::time::timeout(REQUEST_TIMEOUT, answer).await {
            Ok(Ok(Ok(channels_used))) => {
                guard.armed = false;
                if let Some(channels) = channels_used.as_ref() {
                    info!(
                        "[env-host] {} request {id} used channels {channels:?}",
                        self.host_id
                    );
                }
                Ok(channels_used)
            }
            Ok(Ok(Err(error))) => {
                guard.armed = false;
                Err(self.error(EnvironmentHostErrorKind::Host(error)))
            }
            Ok(Err(_)) => {
                guard.armed = false;
                Err(self.error(EnvironmentHostErrorKind::Disconnected))
            }
            Err(_) => Err(self.error(EnvironmentHostErrorKind::Timeout)),
        };
        info!(
            "[env-host] {} request {id} finished in {:?}: {}",
            self.host_id,
            started.elapsed(),
            if result.is_ok() { "ok" } else { "failed" }
        );
        result
    }

    /// Run a request and check that the prefix ends up with a Python, then
    /// report `Ready`.
    pub async fn ensure_conda_env(
        &self,
        request: CondaHostRequest,
        progress: Arc<dyn ProgressHandler>,
    ) -> Result<kernel_env::CondaEnvironment, EnvironmentHostError> {
        let env_path = PathBuf::from(&request.prefix);
        self.run(request, progress.clone()).await?;
        let python_path = crate::project_file::conda_python_path(&env_path);
        if !python_path.exists() {
            return Err(self.error(EnvironmentHostErrorKind::MissingPython(python_path)));
        }
        progress.on_progress(
            "conda",
            EnvProgressPhase::Ready {
                env_path: env_path.to_string_lossy().to_string(),
                python_path: python_path.to_string_lossy().to_string(),
            },
        );
        Ok(kernel_env::CondaEnvironment {
            env_path,
            python_path,
        })
    }
}

/// Removes the pending entry and tells the host to stop when a request is
/// abandoned (timeout or the caller's future was dropped).
struct CancelOnDrop {
    id: String,
    outgoing: mpsc::UnboundedSender<DaemonToHost>,
    pending: PendingMap,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut map) = self.pending.lock() {
            map.remove(&self.id);
        }
        let _ = self.outgoing.send(DaemonToHost::Cancel {
            id: self.id.clone(),
        });
    }
}

/// `<host_id>/<builder_id>`.
pub fn builder_tag(host_id: &str, builder_id: &str) -> String {
    format!("{host_id}/{builder_id}")
}

/// The `host_id` part of a builder tag.
pub fn host_id_from_tag(tag: &str) -> &str {
    tag.split('/').next().unwrap_or(tag)
}

/// Human-readable host name from a slug: `kilo-desktop` → `Kilo Desktop`.
pub fn display_name(host_id: &str) -> String {
    host_id
        .split('-')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().chain(chars).collect::<String>(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtimed_client::environment_host::{CondaHostOp, CondaHostPurpose};

    struct NoProgress;
    impl ProgressHandler for NoProgress {
        fn on_progress(&self, _env_type: &str, _phase: EnvProgressPhase) {}
    }

    #[derive(Default)]
    struct RecordingProgress(Mutex<Vec<EnvProgressPhase>>);
    impl ProgressHandler for RecordingProgress {
        fn on_progress(&self, _env_type: &str, phase: EnvProgressPhase) {
            self.0.lock().unwrap().push(phase);
        }
    }

    fn builder(id: &str) -> EnvironmentHostBuilder {
        EnvironmentHostBuilder {
            id: id.into(),
            version: Some("1.0.0".into()),
        }
    }

    fn request(prefix: &std::path::Path) -> CondaHostRequest {
        CondaHostRequest {
            op: CondaHostOp::Create,
            purpose: CondaHostPurpose::Inline,
            prefix: prefix.to_string_lossy().to_string(),
            specs: vec!["ipykernel".into()],
            channels: vec![],
            python: None,
            default_python: None,
            free_threaded: false,
            environment_file: None,
            additional_specs: None,
            notebook_id: None,
            notebook_path: None,
        }
    }

    fn connect(
        registry: &Arc<EnvironmentHostRegistry>,
        host_id: &str,
    ) -> (
        tokio::io::DuplexStream,
        tokio::task::JoinHandle<anyhow::Result<()>>,
    ) {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let task = tokio::spawn(serve_connection(
            registry.clone(),
            host_id.into(),
            builder("fake-builder"),
            server,
        ));
        (client, task)
    }

    async fn recv(client: &mut tokio::io::DuplexStream) -> DaemonToHost {
        connection::recv_json_frame(client).await.unwrap().unwrap()
    }

    #[test]
    fn display_names_and_tags() {
        assert_eq!(display_name("kilo-desktop"), "Kilo Desktop");
        assert_eq!(display_name("editor"), "Editor");
        assert_eq!(builder_tag("a-host", "b-builder"), "a-host/b-builder");
        assert_eq!(host_id_from_tag("a-host/b-builder"), "a-host");
    }

    #[tokio::test]
    async fn invalid_builder_is_rejected() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, server) = tokio::io::duplex(64 * 1024);
        let task = tokio::spawn(serve_connection(
            registry.clone(),
            "good-host".into(),
            builder("Bad Builder"),
            server,
        ));
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Rejected { .. }
        ));
        task.await.unwrap().unwrap();
        assert!(registry.current().is_none());
    }

    #[tokio::test]
    async fn second_host_is_rejected_and_first_serves_requests() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut first, _first_task) = connect(&registry, "first-host");
        assert!(matches!(
            recv(&mut first).await,
            DaemonToHost::Registered { .. }
        ));
        let info = registry.info();
        assert_eq!(info.active_host_id.as_deref(), Some("first-host"));
        assert_eq!(info.active_builder.unwrap().id, "fake-builder");

        let (mut second, second_task) = connect(&registry, "other-host");
        assert!(matches!(
            recv(&mut second).await,
            DaemonToHost::Rejected { holder: Some(ref h), .. } if h == "first-host"
        ));
        second_task.await.unwrap().unwrap();

        let notebook = uuid::Uuid::new_v4();
        let handle = registry
            .current()
            .expect("registered host")
            .for_notebook(notebook);
        assert_eq!(handle.builder_tag(), "first-host/fake-builder");
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("env");
        let run = {
            let handle = handle.clone();
            let request = request(&prefix);
            tokio::spawn(async move { handle.run(request, Arc::new(NoProgress)).await })
        };
        let DaemonToHost::Request { id, request } = recv(&mut first).await else {
            panic!("expected a request");
        };
        assert_eq!(request.op, CondaHostOp::Create);
        assert_eq!(request.notebook_id, Some(notebook.to_string()));
        connection::send_json_frame(
            &mut first,
            &HostToDaemon::Response {
                id,
                ok: false,
                error: Some(CondaHostError::new(
                    error_kind::SOLVE_FAILED,
                    "nothing provides foo",
                )),
                channels_used: None,
            },
        )
        .await
        .unwrap();
        let error = run.await.unwrap().unwrap_err();
        assert_eq!(error.to_string(), "First Host: nothing provides foo");
        assert_eq!(error.reason(), KernelErrorReason::CondaEnvHostFailed);
        let env_error = error.to_env_error();
        assert_eq!(env_error.kind, "solve_failed");
        assert_eq!(env_error.host_id.as_deref(), Some("first-host"));
    }

    #[tokio::test]
    async fn disconnect_fails_pending_requests_and_frees_the_slot() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, task) = connect(&registry, "a-host");
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let handle = registry.current().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let run = {
            let request = request(&dir.path().join("env"));
            tokio::spawn(async move { handle.run(request, Arc::new(NoProgress)).await })
        };
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Request { .. }
        ));
        drop(client);
        task.await.unwrap().unwrap();
        let error = run.await.unwrap().unwrap_err();
        assert!(matches!(error.kind, EnvironmentHostErrorKind::Disconnected));
        assert_eq!(error.reason(), KernelErrorReason::CondaEnvHostUnavailable);
        assert_eq!(error.to_env_error().kind, HOST_UNAVAILABLE_KIND);
        assert!(registry.current().is_none());
        assert!(registry.info().active_host_id.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn write_timeout_closes_partial_frame_and_fails_all_pending_requests() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, server) = tokio::io::duplex(64);
        let task = tokio::spawn(serve_connection(
            registry.clone(),
            "stalled-host".into(),
            builder("fake-builder"),
            server,
        ));
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let handle = registry.current().unwrap();
        let mut request = request(std::path::Path::new("/cache/env"));
        request.specs = vec!["x".repeat(8192)];
        let requests: Vec<_> = (0..2)
            .map(|_| {
                let handle = handle.clone();
                let request = request.clone();
                tokio::spawn(async move { handle.run(request, Arc::new(NoProgress)).await })
            })
            .collect();

        // Read only the length: the body cannot fit, so the write stays pending
        // even though Close can arrive on the independently drained read side.
        assert!(client.read_u32().await.unwrap() > 64);
        connection::send_json_frame(&mut client, &HostToDaemon::Close)
            .await
            .unwrap();
        let error = tokio::time::timeout(WRITE_TIMEOUT * 2, task)
            .await
            .expect("stalled writes must not outlive the write deadline")
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("write timed out"));
        for request in requests {
            assert!(matches!(
                request.await.unwrap().unwrap_err().kind,
                EnvironmentHostErrorKind::Disconnected
            ));
        }
        assert!(registry.current().is_none());
        assert!(handle.pending.lock().unwrap().is_empty());
        assert!(handle.outgoing.is_closed());
        let mut partial_body = Vec::new();
        tokio::time::timeout(WRITE_TIMEOUT, client.read_to_end(&mut partial_body))
            .await
            .expect("both server halves must close, including the reader task")
            .unwrap();
        assert!(client.write_all(b"late frame").await.is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn registration_write_timeout_releases_the_slot_and_pending_requests() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (_client, server) = tokio::io::duplex(1);
        let task = tokio::spawn(serve_connection(
            registry.clone(),
            "stalled-host".into(),
            builder("fake-builder"),
            server,
        ));
        tokio::task::yield_now().await;
        let handle = registry.current().unwrap();
        let run = {
            let handle = handle.clone();
            tokio::spawn(async move {
                handle
                    .run(
                        request(std::path::Path::new("/cache/env")),
                        Arc::new(NoProgress),
                    )
                    .await
            })
        };
        assert!(tokio::time::timeout(WRITE_TIMEOUT * 2, task)
            .await
            .unwrap()
            .unwrap()
            .is_err());
        assert!(matches!(
            run.await.unwrap().unwrap_err().kind,
            EnvironmentHostErrorKind::Disconnected
        ));
        assert!(registry.current().is_none());
        assert!(handle.pending.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ok_without_python_is_an_error_and_ok_with_python_returns_env() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, _task) = connect(&registry, "a-host");
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let handle = registry.current().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("env");

        let run = {
            let handle = handle.clone();
            let request = request(&prefix);
            tokio::spawn(
                async move { handle.ensure_conda_env(request, Arc::new(NoProgress)).await },
            )
        };
        let DaemonToHost::Request { id, .. } = recv(&mut client).await else {
            panic!("expected a request");
        };
        connection::send_json_frame(
            &mut client,
            &HostToDaemon::Response {
                id,
                ok: true,
                error: None,
                channels_used: None,
            },
        )
        .await
        .unwrap();
        let error = run.await.unwrap().unwrap_err();
        assert!(matches!(
            error.kind,
            EnvironmentHostErrorKind::MissingPython(_)
        ));
        assert_eq!(error.reason(), KernelErrorReason::CondaEnvHostUnavailable);

        let python = crate::project_file::conda_python_path(&prefix);
        std::fs::create_dir_all(python.parent().unwrap()).unwrap();
        std::fs::write(&python, b"").unwrap();
        let run = {
            let request = request(&prefix);
            tokio::spawn(
                async move { handle.ensure_conda_env(request, Arc::new(NoProgress)).await },
            )
        };
        let DaemonToHost::Request { id, .. } = recv(&mut client).await else {
            panic!("expected a request");
        };
        connection::send_json_frame(
            &mut client,
            &HostToDaemon::Response {
                id,
                ok: true,
                error: None,
                channels_used: Some(vec!["defaults".into()]),
            },
        )
        .await
        .unwrap();
        let env = run.await.unwrap().unwrap();
        assert_eq!(env.python_path, python);
    }

    #[tokio::test]
    async fn dropped_request_sends_cancel() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, _task) = connect(&registry, "a-host");
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let handle = registry.current().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let run = {
            let request = request(&dir.path().join("env"));
            tokio::spawn(async move { handle.run(request, Arc::new(NoProgress)).await })
        };
        let DaemonToHost::Request { id, .. } = recv(&mut client).await else {
            panic!("expected a request");
        };
        run.abort();
        assert_eq!(recv(&mut client).await, DaemonToHost::Cancel { id });
    }

    #[tokio::test]
    async fn host_progress_reaches_the_request_handler() {
        let registry = Arc::new(EnvironmentHostRegistry::default());
        let (mut client, _task) = connect(&registry, "a-host");
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let handle = registry.current().unwrap();
        let progress = Arc::new(RecordingProgress::default());
        let dir = tempfile::tempdir().unwrap();
        let run = {
            let request = request(&dir.path().join("env"));
            let progress = progress.clone();
            tokio::spawn(async move { handle.run(request, progress).await })
        };
        let DaemonToHost::Request { id, .. } = recv(&mut client).await else {
            panic!("expected a request");
        };
        for phase in [
            serde_json::json!({"phase": "solving", "spec_count": 3}),
            serde_json::json!({"phase": "not_a_phase"}),
        ] {
            connection::send_json_frame(
                &mut client,
                &HostToDaemon::Progress {
                    id: id.clone(),
                    phase,
                },
            )
            .await
            .unwrap();
        }
        connection::send_json_frame(
            &mut client,
            &HostToDaemon::Response {
                id,
                ok: true,
                error: None,
                channels_used: None,
            },
        )
        .await
        .unwrap();
        run.await.unwrap().unwrap();
        let phases = progress.0.lock().unwrap();
        assert_eq!(phases.len(), 1, "unknown phases are dropped");
        assert!(matches!(
            phases[0],
            EnvProgressPhase::Solving { spec_count: 3 }
        ));
    }

    #[tokio::test]
    async fn grace_waits_for_registration_and_reports_progress() {
        let registry = Arc::new(EnvironmentHostRegistry::with_grace(Some(
            Duration::from_secs(30),
        )));
        assert!(registry.grace_open());
        assert!(registry.conda_pool_blocked());

        let progress = RecordingProgress::default();
        let waiter = {
            let registry = registry.clone();
            tokio::spawn(async move {
                let progress = progress;
                let host = registry.wait_for_host(Some(&progress)).await;
                let phases = progress.0.lock().unwrap().clone();
                (host.map(|h| h.host_id().to_string()), phases)
            })
        };
        tokio::task::yield_now().await;
        let (mut client, _task) = connect(&registry, "late-host");
        assert!(matches!(
            recv(&mut client).await,
            DaemonToHost::Registered { .. }
        ));
        let (host, phases) = waiter.await.unwrap();
        assert_eq!(host.as_deref(), Some("late-host"));
        assert!(phases
            .iter()
            .all(|p| matches!(p, EnvProgressPhase::AwaitingEnvironmentHost)));
        assert!(!registry.grace_open(), "registration ends the grace period");

        drop(client);
        // The pool stays blocked while the host is still marked live; after
        // the slot clears it must not re-arm the grace.
        for _ in 0..50 {
            if registry.current().is_none() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(registry.current().is_none());
        assert!(!registry.grace_open());
        assert!(!registry.conda_pool_blocked());
        assert!(registry.wait_for_host(None).await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn grace_timeout_falls_back_to_no_host() {
        let registry = EnvironmentHostRegistry::with_grace(Some(Duration::from_secs(5)));
        assert!(registry.grace_open());
        let host = registry.wait_for_host(None).await;
        assert!(host.is_none());
        assert!(!registry.grace_open());
        assert!(!registry.conda_pool_blocked());
    }

    #[tokio::test]
    async fn no_grace_returns_immediately() {
        let registry = EnvironmentHostRegistry::default();
        assert!(!registry.grace_open());
        assert!(registry.wait_for_host(None).await.is_none());
    }
}
