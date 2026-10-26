//! Who builds conda environments: the built-in rattler solver or a
//! registered environment host.
//!
//! Every daemon path that creates or changes a conda environment goes
//! through [`CondaEnvBuilder`]. With [`CondaEnvBuilder::Builtin`] the daemon
//! behaves exactly as before. With [`CondaEnvBuilder::Host`] the daemon
//! still chooses which environment a notebook needs and where it lives, but
//! the solve and install are delegated to the host, and there is no rattler
//! fallback.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context;
use kernel_env::progress::{EnvProgressPhase, ProgressHandler};
use rattler_conda_types::{
    Channel, MatchSpec, Matches, ParseMatchSpecOptions, PrefixRecord, StringMatcher, VersionSpec,
};
use runtime_doc::{EnvError, KernelErrorReason};
use runtimed_client::environment_host::{CondaHostOp, CondaHostPurpose, CondaHostRequest};
use tracing::{error, info, warn};

use crate::environment_host::{EnvironmentHostError, EnvironmentHostHandle};

/// Builder for the next conda operation.
#[derive(Debug, Clone)]
pub(crate) enum CondaEnvBuilder {
    /// The daemon's own rattler-based builder.
    Builtin,
    /// A registered environment host, tagged with the notebook it serves.
    Host(EnvironmentHostHandle),
}

impl CondaEnvBuilder {
    pub(crate) fn host(&self) -> Option<&EnvironmentHostHandle> {
        match self {
            Self::Builtin => None,
            Self::Host(host) => Some(host),
        }
    }

    /// Cache-key tag for environments this builder creates; `None` for the
    /// built-in builder, which keeps existing hashes unchanged.
    pub(crate) fn builder_tag(&self) -> Option<String> {
        self.host().map(EnvironmentHostHandle::builder_tag)
    }
}

/// Why preparing an environment failed, in the shape both launch paths
/// publish: a typed reason, a one-line message for `error_details`, and an
/// optional structured `env.error`.
#[derive(Debug, Clone)]
pub(crate) struct EnvPrepareFailure {
    pub reason: Option<KernelErrorReason>,
    pub details: String,
    pub env_error: Option<EnvError>,
}

impl EnvPrepareFailure {
    fn builtin(reason: Option<KernelErrorReason>, details: impl Into<String>) -> Self {
        Self {
            reason,
            details: details.into(),
            env_error: None,
        }
    }
}

impl From<EnvironmentHostError> for EnvPrepareFailure {
    fn from(error: EnvironmentHostError) -> Self {
        Self {
            reason: Some(error.reason()),
            details: error.to_string(),
            env_error: Some(error.to_env_error()),
        }
    }
}

// ── Request building ────────────────────────────────────────────────

fn spec_name(spec: &str) -> Option<String> {
    crate::inline_env::extract_conda_package_name(spec)
        .map(crate::inline_env::normalize_package_name)
}

fn has_spec_named(specs: &[String], name: &str) -> bool {
    specs
        .iter()
        .any(|spec| spec_name(spec).is_some_and(|bare| bare == name))
}

/// A declared Python constraint, normalized for a conda host.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct HostPython {
    /// MatchSpec for Python, e.g. `python=3.12` or `python>=3.11`.
    pub spec: Option<String>,
    /// The constraint as declared, for the request's `python` field.
    pub declared: Option<String>,
    /// The notebook asked for a free-threaded build.
    pub free_threaded: bool,
}

/// Normalize a declared Python constraint (notebook metadata or
/// `environment.yml`). Accepts bare versions (`3.12`), operator expressions
/// (`>=3.11`), and the free-threaded shorthand (`3.14t`).
pub(crate) fn host_python(declared: Option<&str>, deps: &[String]) -> anyhow::Result<HostPython> {
    let mut python = HostPython {
        free_threaded: has_spec_named(deps, "python-freethreading"),
        ..HostPython::default()
    };
    if let Some(declared) = declared.map(str::trim).filter(|p| !p.is_empty()) {
        let spec = kernel_env::python::python_constraint_spec(declared)?;
        python.free_threaded |= spec
            .build
            .as_ref()
            .is_some_and(|build| build.to_string().ends_with('t'));
        python.declared = Some(declared.to_string());
        python.spec = Some(spec.to_string());
    }
    for dep in deps {
        if let Ok(mut spec) = MatchSpec::from_str(dep, ParseMatchSpecOptions::strict()) {
            if spec
                .name
                .as_exact()
                .is_some_and(|name| name.as_normalized() == "python")
            {
                kernel_env::python::normalize_python_spec(&mut spec)?;
                python.free_threaded |= spec
                    .build
                    .as_ref()
                    .is_some_and(|build| build.to_string().ends_with('t'));
            }
        }
    }
    Ok(python)
}

/// Full spec set for a host-built notebook environment: the user's
/// dependencies, nteract's base packages (user versions win by name), and a
/// Python spec only when one was declared.
pub(crate) fn conda_specs(
    user_deps: &[String],
    python: &HostPython,
) -> anyhow::Result<Vec<String>> {
    let mut specs: Vec<String> = user_deps
        .iter()
        .map(|dep| dep.trim().to_string())
        .filter(|dep| !dep.is_empty())
        .collect();
    normalize_python_dependencies(&mut specs)?;
    for base in kernel_env::conda::conda_base_packages() {
        let name = spec_name(&base).unwrap_or_else(|| base.clone());
        if !has_spec_named(&specs, &name) {
            specs.push(base);
        }
    }
    if let Some(spec) = python.spec.as_ref() {
        if !has_spec_named(&specs, "python") {
            specs.push(spec.clone());
        }
    }
    Ok(specs)
}

fn normalize_python_dependencies(specs: &mut [String]) -> anyhow::Result<()> {
    for dep in specs {
        if let Ok(mut spec) = MatchSpec::from_str(dep, ParseMatchSpecOptions::strict()) {
            let original = spec.clone();
            kernel_env::python::normalize_python_spec(&mut spec)?;
            if spec != original {
                *dep = spec.to_string();
            }
        }
    }
    Ok(())
}

fn host_prepare_error(
    host: &EnvironmentHostHandle,
    error: impl std::fmt::Display,
) -> EnvironmentHostError {
    EnvironmentHostError {
        host_id: host.host_id().to_string(),
        kind: crate::environment_host::EnvironmentHostErrorKind::Host(
            runtimed_client::environment_host::CondaHostError::new(
                runtimed_client::environment_host::error_kind::INTERNAL,
                error.to_string(),
            ),
        ),
    }
}

/// Build a request for a notebook environment (no `environment.yml`).
pub(crate) fn host_request(
    op: CondaHostOp,
    purpose: CondaHostPurpose,
    prefix: &Path,
    specs: Vec<String>,
    channels: Vec<String>,
    python: &HostPython,
    notebook_path: Option<&Path>,
) -> CondaHostRequest {
    let names_python = has_spec_named(&specs, "python");
    CondaHostRequest {
        op,
        purpose,
        prefix: prefix.to_string_lossy().to_string(),
        specs,
        channels,
        python: python.declared.clone(),
        default_python: (!names_python)
            .then(|| kernel_env::python::DEFAULT_PYTHON_SPEC.to_string()),
        free_threaded: python.free_threaded,
        environment_file: None,
        additional_specs: None,
        notebook_id: None,
        notebook_path: notebook_path.map(|p| p.to_string_lossy().to_string()),
    }
}

/// Build the request for an `environment.yml` environment.
///
/// `all_deps` is the merged list the built-in path would install: the file's
/// dependencies, notebook-level dependencies, `ipykernel`, and `pip`.
/// `additional_specs` holds only what is not already in the file, and
/// `specs` holds the full set plus the file's Python constraint.
pub(crate) fn env_yml_host_request(
    op: CondaHostOp,
    prefix: &Path,
    yml_path: &Path,
    config: &crate::project_file::EnvironmentYmlConfig,
    all_deps: &[String],
    notebook_path: Option<&Path>,
) -> anyhow::Result<CondaHostRequest> {
    let in_file: std::collections::HashSet<String> = config
        .dependencies
        .iter()
        .filter_map(|dep| spec_name(dep))
        .collect();
    let mut additional: Vec<String> = all_deps
        .iter()
        .filter(|dep| spec_name(dep).is_none_or(|name| !in_file.contains(&name)))
        .cloned()
        .collect();
    let python = host_python(config.python.as_deref(), all_deps)?;
    let mut specs = all_deps.to_vec();
    normalize_python_dependencies(&mut specs)?;
    normalize_python_dependencies(&mut additional)?;
    if let Some(spec) = python.spec.as_ref() {
        if !has_spec_named(&specs, "python") {
            specs.push(spec.clone());
        }
    }
    let mut request = host_request(
        op,
        CondaHostPurpose::EnvYml,
        prefix,
        specs,
        config.declared_channels.clone(),
        &python,
        notebook_path,
    );
    request.environment_file = Some(yml_path.to_string_lossy().to_string());
    request.additional_specs = Some(additional);
    Ok(request)
}

// ── environment.yml ─────────────────────────────────────────────────

/// Merge the file's dependencies with notebook-level conda dependencies and
/// the packages every kernel needs.
fn merged_env_yml_deps(
    config: &crate::project_file::EnvironmentYmlConfig,
    inline_conda_deps: Option<&[String]>,
) -> Vec<String> {
    let mut all_deps = config.dependencies.clone();
    if let Some(crdt_deps) = inline_conda_deps {
        let base_names: std::collections::HashSet<String> = all_deps
            .iter()
            .map(|d| notebook_doc::metadata::extract_package_name(d).to_lowercase())
            .collect();
        for dep in crdt_deps {
            let name = notebook_doc::metadata::extract_package_name(dep).to_lowercase();
            if !base_names.contains(&name) {
                all_deps.push(dep.clone());
            }
        }
    }

    // Always include ipykernel and pip. pip is explicit so `%pip` installs
    // into this prepared Conda environment.
    let base_names: std::collections::HashSet<String> = all_deps
        .iter()
        .map(|d| notebook_doc::metadata::extract_package_name(d).to_lowercase())
        .collect();
    if !base_names.contains("ipykernel") {
        all_deps.push("ipykernel".to_string());
    }
    if !base_names.contains("pip") {
        all_deps.push("pip".to_string());
    }
    all_deps
}

/// Resolve the prefix for an `environment.yml` env and whether the daemon
/// owns it (safe to delete and rebuild) or the user does (`prefix:` or a
/// pre-existing named env).
fn env_yml_prefix(
    config: &crate::project_file::EnvironmentYmlConfig,
    builder_tag: Option<&str>,
) -> (PathBuf, bool) {
    if let Some(ref prefix) = config.prefix {
        (prefix.clone(), false)
    } else if let Some(ref name) = config.name {
        match crate::project_file::find_named_conda_env(name) {
            Some(found) => (found, false),
            // A named prefix belongs to the user, even if it has no Python.
            None => (
                crate::project_file::default_conda_envs_dir().join(name),
                false,
            ),
        }
    } else {
        // No name or prefix: a hash-based env in the daemon cache. Envs
        // built by a host get their own hash so the two never share a dir.
        let cache_dir = crate::paths::default_cache_dir().join("conda-envs");
        let conda_deps_tmp = kernel_env::CondaDependencies {
            dependencies: config.dependencies.clone(),
            channels: config.channels.clone(),
            python: config.python.clone(),
            env_id: None,
        };
        (
            cache_dir.join(kernel_env::conda::compute_env_hash_for_builder(
                &conda_deps_tmp,
                builder_tag,
            )),
            true,
        )
    }
}

/// Find, create, or update the conda environment for an `environment.yml`
/// project. Shared by auto-launch and `LaunchKernel`.
///
/// The caller has already passed the project trust gate for `yml_path`.
pub(crate) async fn prepare_env_yml_environment(
    builder: &CondaEnvBuilder,
    yml_path: &Path,
    inline_conda_deps: Option<&[String]>,
    notebook_path: Option<&Path>,
    progress: Arc<dyn ProgressHandler>,
) -> Result<crate::PooledEnv, EnvPrepareFailure> {
    let env_config = crate::project_file::parse_environment_yml(yml_path).map_err(|e| {
        EnvPrepareFailure::builtin(
            Some(KernelErrorReason::EnvironmentPrepareFailed),
            format!("Failed to parse environment.yml: {}", e),
        )
    })?;

    let builder_tag = builder.builder_tag();
    let (conda_prefix, is_daemon_owned_env) = env_yml_prefix(&env_config, builder_tag.as_deref());
    let all_deps = merged_env_yml_deps(&env_config, inline_conda_deps);
    let env_name_display = env_config.name.as_deref().unwrap_or("<unnamed>");
    info!(
        "[notebook-sync] conda:env_yml: env '{}' at {:?} with {} deps{}",
        env_name_display,
        conda_prefix,
        all_deps.len(),
        builder
            .host()
            .map(|host| format!(" (built by {})", host.host_id()))
            .unwrap_or_default()
    );
    if !crate::project_file::conda_python_path(&conda_prefix).exists() {
        // The directory is trusted, so a missing env is built here like uv
        // and pixi build theirs. Trust is the consent for the build.
        info!(
            "[notebook-sync] Building conda env '{}' from trusted {:?}",
            env_name_display, yml_path
        );
    }

    // A Python version mismatch rebuilds daemon-owned envs (cache/hash
    // paths). A user-managed env is never deleted: the built-in builder
    // reports an error, a host is asked to bring it up to date.
    let python_path = crate::project_file::conda_python_path(&conda_prefix);
    let mut needs_create = !python_path.exists();
    if python_path.exists() {
        if let Some(ref requested) = env_config.python {
            if !kernel_env::conda::installed_python_matches_constraint(&conda_prefix, requested) {
                let installed = kernel_env::conda::detect_installed_python_version(&conda_prefix)
                    .unwrap_or_else(|| "unknown".to_string());
                if is_daemon_owned_env {
                    warn!(
                        "[notebook-sync] conda:env_yml Python mismatch: \
                         environment.yml requests python={} but env has {}; \
                         rebuilding daemon-owned env",
                        requested, installed
                    );
                    if let Err(e) = tokio::fs::remove_dir_all(&conda_prefix).await {
                        warn!(
                            "[notebook-sync] Failed to remove mismatched env {:?}: {}",
                            conda_prefix, e
                        );
                    }
                    needs_create = true;
                } else if builder.host().is_none() {
                    return Err(EnvPrepareFailure::builtin(
                        None,
                        format!(
                            "Conda env {:?} has Python {} but environment.yml requests \
                             python={}. This is a user-managed env — rebuild it manually \
                             with: conda env remove -n {} && conda env create -f environment.yml",
                            conda_prefix,
                            installed,
                            requested,
                            env_config.name.as_deref().unwrap_or("<env>"),
                        ),
                    ));
                } else {
                    info!(
                        "[notebook-sync] conda:env_yml Python mismatch in user-managed env \
                         {:?} (has {}, file requests {}); asking the environment host to update it",
                        conda_prefix, installed, requested
                    );
                }
            }
        }
    }

    if let Some(host) = builder.host() {
        if needs_create && !is_daemon_owned_env && conda_prefix.exists() {
            if conda_prefix.join("conda-meta").is_dir() {
                // A user environment may be valid without Python. Update it rather than
                // asking the host to replace its prefix with a newly created environment.
                needs_create = false;
            } else {
                return Err(host_prepare_error(
                    host,
                    format!(
                        "Refusing to replace existing directory {}: it is not a conda environment",
                        conda_prefix.display(),
                    ),
                )
                .into());
            }
        }
        let op = if needs_create {
            if let Some(parent) = conda_prefix.parent() {
                if let Err(e) = tokio::fs::create_dir_all(parent).await {
                    return Err(EnvPrepareFailure::builtin(
                        Some(KernelErrorReason::CondaEnvBuildFailed),
                        format!("Failed to create conda envs directory {:?}: {}", parent, e),
                    ));
                }
            }
            if is_daemon_owned_env && conda_prefix.exists() {
                // A partial env from an interrupted build; start over.
                let _ = tokio::fs::remove_dir_all(&conda_prefix).await;
            }
            CondaHostOp::Create
        } else {
            CondaHostOp::Install
        };
        let request = env_yml_host_request(
            op,
            &conda_prefix,
            yml_path,
            &env_config,
            &all_deps,
            notebook_path,
        )
        .map_err(|error| host_prepare_error(host, error))?;
        let prepared = host.ensure_conda_env(request, progress).await?;
        return Ok(crate::PooledEnv {
            env_type: crate::EnvType::Conda,
            venv_path: prepared.env_path,
            python_path: prepared.python_path,
            prewarmed_packages: vec![],
        });
    }

    let channels = if env_config.channels.is_empty() {
        vec!["conda-forge".to_string()]
    } else {
        env_config.channels.clone()
    };
    let conda_deps = kernel_env::CondaDependencies {
        dependencies: all_deps,
        channels,
        python: env_config.python.clone(),
        env_id: None,
    };

    let python_path = crate::project_file::conda_python_path(&conda_prefix);
    if python_path.exists() && !needs_create {
        // Existing env with correct Python — sync deps into it.
        let conda_env = kernel_env::CondaEnvironment {
            env_path: conda_prefix.clone(),
            python_path: python_path.clone(),
        };
        if let Err(e) =
            kernel_env::conda::sync_dependencies(&conda_env, &conda_deps, progress.clone()).await
        {
            return Err(EnvPrepareFailure::builtin(
                Some(KernelErrorReason::CondaEnvBuildFailed),
                format!("conda:env_yml sync into existing env failed: {}", e),
            ));
        }
        // The banner stays lit until a terminal phase is written. Emit Ready
        // so it clears whether the sync installed anything or not.
        progress.on_progress(
            "conda",
            EnvProgressPhase::Ready {
                env_path: conda_prefix.to_string_lossy().into_owned(),
                python_path: python_path.to_string_lossy().into_owned(),
            },
        );
        return Ok(crate::PooledEnv {
            env_type: crate::EnvType::Conda,
            venv_path: conda_prefix,
            python_path,
            prewarmed_packages: vec![],
        });
    }

    // No existing env — create it via rattler at the target path.
    // prepare_environment_in creates {cache_dir}/{hash}/, so pass the parent
    // and then rename to the target name.
    let parent = conda_prefix
        .parent()
        .unwrap_or_else(|| Path::new("/tmp"))
        .to_path_buf();
    if let Err(e) = tokio::fs::create_dir_all(&parent).await {
        return Err(EnvPrepareFailure::builtin(
            Some(KernelErrorReason::CondaEnvBuildFailed),
            format!("Failed to create conda envs directory {:?}: {}", parent, e),
        ));
    }
    match kernel_env::conda::prepare_environment_in(&conda_deps, &parent, progress).await {
        Ok(prepared) => {
            let final_prefix = if prepared.env_path != conda_prefix {
                match tokio::fs::rename(&prepared.env_path, &conda_prefix).await {
                    Ok(()) => conda_prefix.clone(),
                    Err(e) => {
                        warn!(
                            "[notebook-sync] Failed to rename {:?} -> {:?}: {}, using hash path",
                            prepared.env_path, conda_prefix, e
                        );
                        prepared.env_path
                    }
                }
            } else {
                prepared.env_path
            };
            let python = crate::project_file::conda_python_path(&final_prefix);
            Ok(crate::PooledEnv {
                env_type: crate::EnvType::Conda,
                venv_path: final_prefix,
                python_path: python,
                prewarmed_packages: vec![],
            })
        }
        Err(e) => Err(EnvPrepareFailure::builtin(
            Some(KernelErrorReason::CondaEnvBuildFailed),
            format!(
                "Failed to create conda env '{}' from environment.yml: {}",
                env_name_display, e
            ),
        )),
    }
}

// ── Inline and captured notebook environments ───────────────────────

/// Prefix for a host-built `conda:inline` environment: the inline cache
/// directory with a builder-tagged hash, so `env_gc_loop` collects it like
/// any other inline env and rattler never reuses it.
pub(crate) fn host_inline_prefix(
    builder_tag: &str,
    specs: &[String],
    channels: &[String],
    python: Option<&str>,
) -> PathBuf {
    let deps = kernel_env::CondaDependencies {
        dependencies: specs.to_vec(),
        channels: channels.to_vec(),
        python: python.map(str::to_string),
        env_id: None,
    };
    crate::inline_env::inline_cache_dir().join(kernel_env::conda::compute_env_hash_for_builder(
        &deps,
        Some(builder_tag),
    ))
}

/// Every spec's package name has a `conda-meta` record.
fn conda_meta_has_all(prefix: &Path, specs: &[String]) -> bool {
    let installed = crate::inline_env::conda_meta_package_names(prefix);
    specs.iter().all(|spec| {
        crate::inline_env::extract_conda_package_name(spec)
            .map(crate::inline_env::normalize_package_name)
            .is_none_or(|name| installed.contains(&name))
    })
}

/// Build (on a cache miss) a host-owned `conda:inline` environment.
///
/// `channels` are the notebook's declared channels, unexpanded; empty means
/// the host's default channels.
pub(crate) async fn prepare_inline_via_host(
    host: &EnvironmentHostHandle,
    deps: &[String],
    channels: &[String],
    python: Option<&str>,
    notebook_path: Option<&Path>,
    progress: Arc<dyn ProgressHandler>,
) -> Result<crate::PooledEnv, EnvironmentHostError> {
    let python = host_python(python, deps).map_err(|error| host_prepare_error(host, error))?;
    let specs = conda_specs(deps, &python).map_err(|error| host_prepare_error(host, error))?;
    let prefix = host_inline_prefix(
        &host.builder_tag(),
        &specs,
        channels,
        python.declared.as_deref(),
    );
    let python_path = crate::project_file::conda_python_path(&prefix);
    if python_path.exists() && host_env_is_complete(&prefix) && conda_meta_has_all(&prefix, &specs)
    {
        info!("[env-host] inline cache hit {}", prefix.display());
        progress.on_progress(
            "conda",
            EnvProgressPhase::CacheHit {
                env_path: prefix.to_string_lossy().to_string(),
            },
        );
        kernel_env::gc::touch_last_used(&prefix).await;
        return Ok(crate::PooledEnv {
            env_type: crate::EnvType::Conda,
            venv_path: prefix,
            python_path,
            prewarmed_packages: vec![],
        });
    }
    let request = host_request(
        CondaHostOp::Create,
        CondaHostPurpose::Inline,
        &prefix,
        specs,
        channels.to_vec(),
        &python,
        notebook_path,
    );
    let env = create_fresh(host, &prefix, request, progress).await?;
    Ok(crate::PooledEnv {
        env_type: crate::EnvType::Conda,
        venv_path: env.env_path,
        python_path: env.python_path,
        prewarmed_packages: vec![],
    })
}

/// Create a notebook's own (captured) environment through the host at the
/// derived unified-hash `prefix`. Any partial directory there is replaced.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn create_captured_via_host(
    host: &EnvironmentHostHandle,
    purpose: CondaHostPurpose,
    prefix: &Path,
    user_deps: &[String],
    declared_channels: &[String],
    python: Option<&str>,
    notebook_path: Option<&Path>,
    progress: Arc<dyn ProgressHandler>,
) -> Result<kernel_env::CondaEnvironment, EnvironmentHostError> {
    let python = host_python(python, user_deps).map_err(|error| host_prepare_error(host, error))?;
    let specs = conda_specs(user_deps, &python).map_err(|error| host_prepare_error(host, error))?;
    let request = host_request(
        CondaHostOp::Create,
        purpose,
        prefix,
        specs,
        declared_channels.to_vec(),
        &python,
        notebook_path,
    );
    create_fresh(host, prefix, request, progress).await
}

pub(crate) const HOST_ENV_COMPLETE_MARKER: &str = ".nteract-host-complete";

/// Python may exist before a host transaction succeeds; only its completed prefix is reusable.
pub(crate) fn host_env_is_complete(prefix: &Path) -> bool {
    prefix.join(HOST_ENV_COMPLETE_MARKER).is_file()
}

async fn create_fresh(
    host: &EnvironmentHostHandle,
    prefix: &Path,
    request: CondaHostRequest,
    progress: Arc<dyn ProgressHandler>,
) -> Result<kernel_env::CondaEnvironment, EnvironmentHostError> {
    if prefix.exists() {
        // A partial env from an interrupted or failed build; start over.
        tokio::fs::remove_dir_all(prefix)
            .await
            .map_err(|error| host_prepare_error(host, error))?;
    }
    if let Some(parent) = prefix.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| host_prepare_error(host, error))?;
    }
    let env = host.ensure_conda_env(request, progress).await?;
    tokio::fs::write(prefix.join(HOST_ENV_COMPLETE_MARKER), b"")
        .await
        .map_err(|error| host_prepare_error(host, error))?;
    kernel_env::gc::touch_last_used(&env.env_path).await;
    Ok(env)
}

// ── Package changes on a running environment ────────────────────────

/// Bring a running host-built (or, while a host is registered, any) conda
/// environment to `desired_deps` plus nteract's base packages.
pub(crate) async fn install_via_host(
    host: &EnvironmentHostHandle,
    prefix: &Path,
    desired_deps: &[String],
    channels: &[String],
    python: Option<&str>,
    progress: Arc<dyn ProgressHandler>,
) -> Result<(), EnvironmentHostError> {
    let python =
        host_python(python, desired_deps).map_err(|error| host_prepare_error(host, error))?;
    let mut specs =
        conda_specs(desired_deps, &python).map_err(|error| host_prepare_error(host, error))?;
    pin_installed_python(prefix, &mut specs).map_err(|error| host_prepare_error(host, error))?;
    let request = host_request(
        CondaHostOp::Install,
        CondaHostPurpose::Sync,
        prefix,
        specs,
        channels.to_vec(),
        &python,
        None,
    );
    match host.run(request, progress).await {
        Ok(_) => {
            tokio::fs::write(prefix.join(HOST_ENV_COMPLETE_MARKER), b"")
                .await
                .map_err(|error| host_prepare_error(host, error))?;
            Ok(())
        }
        Err(e) => {
            error!("[env-host] install into {:?} failed: {}", prefix, e);
            Err(e)
        }
    }
}

fn pin_installed_python(prefix: &Path, specs: &mut Vec<String>) -> anyhow::Result<()> {
    let installed = PrefixRecord::collect_from_prefix::<PrefixRecord>(prefix)?;
    let python = installed
        .iter()
        .find(|record| record.repodata_record.package_record.name.as_normalized() == "python")
        .context(
            "Cannot sync conda environment without its installed Python record; restart the kernel",
        )?;
    let record = &python.repodata_record;
    // Derive the absolute channel from the artifact URL, not a name whose alias can change.
    let channel_url = record.url.join("../")?;
    let channel = Channel {
        name: Some(channel_url.as_str().trim_end_matches('/').to_string()),
        ..Channel::from_url(channel_url)
    };
    let pin = MatchSpec {
        name: "python".parse()?,
        version: Some(VersionSpec::Exact(
            rattler_conda_types::version_spec::EqualityOperator::Equals,
            record.package_record.version.version().clone(),
        )),
        build: Some(StringMatcher::Exact(record.package_record.build.clone())),
        channel: Some(Arc::new(channel)),
        subdir: Some(record.package_record.subdir.clone()),
        ..Default::default()
    };
    for spec in specs.iter() {
        let spec = MatchSpec::from_str(spec, ParseMatchSpecOptions::strict())?;
        if spec
            .name
            .as_exact()
            .is_some_and(|name| name.as_normalized() == "python")
            && !spec.matches(record)
        {
            anyhow::bail!("The requested Python differs from the running interpreter; restart the kernel to apply it");
        }
    }
    // Keep source constraints for the host to resolve: its aliases (including
    // `defaults`) need not match rattler's channel configuration.
    specs.push(pin.to_string());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebook_protocol::connection::{self, EnvironmentHostBuilder};
    use runtimed_client::environment_host::{CondaHostError, DaemonToHost, HostToDaemon};

    struct NoProgress;
    impl ProgressHandler for NoProgress {
        fn on_progress(&self, _: &str, _: EnvProgressPhase) {}
    }

    async fn test_host() -> (
        EnvironmentHostHandle,
        tokio::io::DuplexStream,
        tokio::task::JoinHandle<anyhow::Result<()>>,
    ) {
        let registry = Arc::new(crate::environment_host::EnvironmentHostRegistry::default());
        let (mut client, server) = tokio::io::duplex(64 * 1024);
        let task = tokio::spawn(crate::environment_host::serve_connection(
            registry.clone(),
            "test-host".into(),
            EnvironmentHostBuilder {
                id: "test-builder".into(),
                version: None,
            },
            server,
        ));
        assert!(matches!(
            connection::recv_json_frame::<_, DaemonToHost>(&mut client)
                .await
                .unwrap(),
            Some(DaemonToHost::Registered { .. })
        ));
        (registry.current().unwrap(), client, task)
    }

    fn write_python(prefix: &Path) {
        let path = crate::project_file::conda_python_path(prefix);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "test interpreter, never executed").unwrap();
    }

    fn write_python_record(prefix: &Path, version: &str, build: &str) {
        let meta = prefix.join("conda-meta");
        std::fs::create_dir_all(&meta).unwrap();
        std::fs::write(meta.join(format!("python-{version}-{build}.json")), serde_json::to_vec(&serde_json::json!({
            "name": "python", "version": version, "build": build, "build_number": 0,
            "subdir": "linux-64", "depends": [], "fn": format!("python-{version}-{build}.conda"),
            "url": format!("https://example.invalid/private/linux-64/python-{version}-{build}.conda"),
            "channel": "https://example.invalid/private", "files": []
        })).unwrap()).unwrap();
    }

    #[tokio::test]
    async fn unapproved_python_package_injection_never_reaches_host() {
        let (host, mut client, task) = test_host().await;
        let result = prepare_inline_via_host(
            &host,
            &["numpy".into()],
            &["conda-forge".into()],
            Some("-lsp-server"),
            None,
            Arc::new(NoProgress),
        )
        .await;
        assert!(result.is_err());
        assert!(tokio::time::timeout(
            std::time::Duration::from_millis(10),
            connection::recv_json_frame::<_, DaemonToHost>(&mut client)
        )
        .await
        .is_err());
        task.abort();
    }

    #[test]
    fn dependency_python_shorthand_is_normalized_for_hosts() {
        let deps = vec!["python=3.14t".into()];
        let python = host_python(None, &deps).unwrap();
        assert!(python.free_threaded);
        assert!(python.declared.is_none());
        let specs = conda_specs(&deps, &python).unwrap();
        assert!(specs.contains(&"python 3.14.* *_cp314t".into()));
        assert!(!specs.contains(&"python=3.14t".into()));
        assert!(host_python(None, &["python>=3.14t".into()]).is_err());
    }

    #[tokio::test]
    async fn named_prefix_without_python_is_never_deleted() {
        let tmp = tempfile::tempdir().unwrap();
        let prefix = tmp.path().join("existing-non-python-env");
        std::fs::create_dir_all(prefix.join("conda-meta")).unwrap();
        let sentinel = prefix.join("keep-user-data");
        std::fs::write(&sentinel, "keep").unwrap();
        let yml = tmp.path().join("environment.yml");
        // Absolute names exercise the same name-derived target without changing global env dirs.
        std::fs::write(
            &yml,
            format!(
                "name: {}\ndependencies:\n  - numpy\n",
                serde_json::to_string(&prefix.to_string_lossy()).unwrap()
            ),
        )
        .unwrap();
        let (host, mut client, task) = test_host().await;
        let build = tokio::spawn(async move {
            prepare_env_yml_environment(
                &CondaEnvBuilder::Host(host),
                &yml,
                None,
                None,
                Arc::new(NoProgress),
            )
            .await
        });
        let Some(DaemonToHost::Request { id, request }) =
            connection::recv_json_frame(&mut client).await.unwrap()
        else {
            panic!("expected request")
        };
        assert_eq!(Path::new(&request.prefix), prefix);
        assert_eq!(request.op, CondaHostOp::Install);
        assert_eq!(std::fs::read_to_string(&sentinel).unwrap(), "keep");
        connection::send_json_frame(
            &mut client,
            &HostToDaemon::Response {
                id,
                ok: false,
                error: Some(CondaHostError::new("internal", "stop")),
                channels_used: None,
            },
        )
        .await
        .unwrap();
        assert!(build.await.unwrap().is_err());
        assert!(sentinel.exists());
        task.abort();
    }

    #[test]
    fn hot_sync_pins_version_build_and_absolute_channel() {
        let tmp = tempfile::tempdir().unwrap();
        write_python_record(tmp.path(), "3.12.9", "h123_0_cpython");
        let mut specs = vec!["numpy".into(), "python>=3.11".into()];
        pin_installed_python(tmp.path(), &mut specs).unwrap();
        assert_eq!(specs.len(), 3);
        let pin = MatchSpec::from_str(&specs[2], ParseMatchSpecOptions::strict()).unwrap();
        assert_eq!(pin.version.unwrap().to_string(), "==3.12.9");
        assert_eq!(
            pin.build.unwrap(),
            StringMatcher::Exact("h123_0_cpython".into())
        );
        assert_eq!(
            pin.channel.unwrap().base_url.as_str(),
            "https://example.invalid/private/"
        );
        assert_eq!(pin.subdir.as_deref(), Some("linux-64"));
        for incompatible in ["python>=3.13", "python 3.12.* *_cp312t"] {
            assert!(pin_installed_python(tmp.path(), &mut vec![incompatible.into()]).is_err());
        }
        for alias in ["defaults::python=3.12", "host-alias::python=3.12"] {
            let mut specs = vec![alias.into()];
            pin_installed_python(tmp.path(), &mut specs).unwrap();
            assert_eq!(specs[0], alias);
            let pin = MatchSpec::from_str(&specs[1], ParseMatchSpecOptions::strict()).unwrap();
            assert_eq!(
                pin.channel.unwrap().base_url.as_str(),
                "https://example.invalid/private/"
            );
        }
        assert!(pin_installed_python(&tmp.path().join("missing"), &mut specs).is_err());
    }

    #[tokio::test]
    async fn successful_sync_marks_adopted_prefix_complete() {
        let tmp = tempfile::tempdir().unwrap();
        let prefix = tmp.path().to_path_buf();
        write_python_record(&prefix, "3.12.9", "h123_0_cpython");
        let (host, mut client, task) = test_host().await;
        let sync_prefix = prefix.clone();
        let sync = tokio::spawn(async move {
            install_via_host(
                &host,
                &sync_prefix,
                &["numpy".into(), "defaults::python=3.12".into()],
                &[],
                None,
                Arc::new(NoProgress),
            )
            .await
        });
        let Some(DaemonToHost::Request { id, request }) =
            connection::recv_json_frame(&mut client).await.unwrap()
        else {
            panic!("expected request")
        };
        assert!(request.default_python.is_none());
        assert!(request.specs.contains(&"defaults::python=3.12".into()));
        assert!(request
            .specs
            .iter()
            .any(|spec| spec.contains("python ==3.12.9 h123_0_cpython")));
        assert!(!host_env_is_complete(&prefix));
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
        sync.await.unwrap().unwrap();
        assert!(host_env_is_complete(&prefix));
        task.abort();
    }

    #[tokio::test]
    async fn captured_create_requires_success_before_reuse() {
        let tmp = tempfile::tempdir().unwrap();
        let prefix = tmp.path().join("captured");
        let (host, mut client, task) = test_host().await;
        for outcome in ["error", "cancel", "success"] {
            let build_host = host.clone();
            let build_prefix = prefix.clone();
            let build = tokio::spawn(async move {
                create_captured_via_host(
                    &build_host,
                    CondaHostPurpose::Captured,
                    &build_prefix,
                    &["numpy".into()],
                    &[],
                    None,
                    None,
                    Arc::new(NoProgress),
                )
                .await
            });
            let Some(DaemonToHost::Request { id, .. }) =
                connection::recv_json_frame(&mut client).await.unwrap()
            else {
                panic!("expected request")
            };
            assert!(
                !crate::project_file::conda_python_path(&prefix).exists(),
                "retry must replace the incomplete prefix"
            );
            write_python(&prefix);
            assert!(!host_env_is_complete(&prefix));
            if outcome == "cancel" {
                build.abort();
                assert!(build.await.unwrap_err().is_cancelled());
                assert!(matches!(
                    connection::recv_json_frame::<_, DaemonToHost>(&mut client)
                        .await
                        .unwrap(),
                    Some(DaemonToHost::Cancel { .. })
                ));
            } else {
                let ok = outcome == "success";
                connection::send_json_frame(
                    &mut client,
                    &HostToDaemon::Response {
                        id,
                        ok,
                        error: (!ok).then(|| {
                            CondaHostError::new("internal", "failed after linking Python")
                        }),
                        channels_used: None,
                    },
                )
                .await
                .unwrap();
                assert_eq!(build.await.unwrap().is_ok(), ok);
            }
            assert_eq!(host_env_is_complete(&prefix), outcome == "success");
        }
        task.abort();
    }

    #[test]
    fn host_python_normalizes_declared_constraints() {
        let none = host_python(None, &[]).unwrap();
        assert_eq!(none, HostPython::default());

        let bare = host_python(Some("3.12"), &[]).unwrap();
        assert_eq!(bare.spec.as_deref(), Some("python 3.12.*"));
        assert_eq!(bare.declared.as_deref(), Some("3.12"));
        assert!(!bare.free_threaded);

        let range = host_python(Some(">=3.11,<3.13"), &[]).unwrap();
        assert_eq!(range.spec.as_deref(), Some("python >=3.11,<3.13"));

        let free = host_python(Some("3.14t"), &[]).unwrap();
        assert_eq!(free.spec.as_deref(), Some("python 3.14.* *_cp314t"));
        assert!(free.free_threaded);

        let selector = host_python(None, &["python-freethreading".into()]).unwrap();
        assert!(selector.free_threaded);
        assert!(selector.spec.is_none());
    }

    #[test]
    fn specs_add_base_packages_and_declared_python_only() {
        let specs = conda_specs(
            &["pandas".into(), "ipykernel>=6".into()],
            &HostPython::default(),
        )
        .unwrap();
        assert!(specs.contains(&"pandas".to_string()));
        assert!(specs.contains(&"ipykernel>=6".to_string()));
        assert!(!specs.contains(&"ipykernel".to_string()));
        assert!(specs.contains(&"pip".to_string()));
        assert!(!specs.iter().any(|s| s.starts_with("python")));

        let specs = conda_specs(&[], &host_python(Some("3.12"), &[]).unwrap()).unwrap();
        assert!(specs.contains(&"python 3.12.*".to_string()));

        let specs = conda_specs(
            &["python>=3.11".into()],
            &host_python(Some("3.12"), &[]).unwrap(),
        )
        .unwrap();
        assert!(!specs.contains(&"python 3.12.*".to_string()));
    }

    #[test]
    fn notebook_request_carries_declared_python_and_default_hint() {
        let python = HostPython::default();
        let request = host_request(
            CondaHostOp::Create,
            CondaHostPurpose::Inline,
            Path::new("/cache/env"),
            conda_specs(&["numpy".into()], &python).unwrap(),
            vec![],
            &python,
            None,
        );
        assert!(request.python.is_none());
        assert_eq!(
            request.default_python.as_deref(),
            Some(kernel_env::python::DEFAULT_PYTHON_SPEC)
        );
        assert!(request.environment_file.is_none());
        assert!(request.additional_specs.is_none());

        let python = host_python(Some("3.10"), &[]).unwrap();
        let request = host_request(
            CondaHostOp::Create,
            CondaHostPurpose::Inline,
            Path::new("/cache/env"),
            conda_specs(&["pillow=8.4.0".into()], &python).unwrap(),
            vec![],
            &python,
            None,
        );
        assert_eq!(request.python.as_deref(), Some("3.10"));
        assert!(request.default_python.is_none());
        assert!(request.specs.contains(&"python 3.10.*".to_string()));
    }

    #[test]
    fn env_yml_requests_carry_file_additional_and_full_specs() {
        let config = crate::project_file::parse_environment_yml_content(
            "dependencies:\n  - numpy\n  - ipykernel\n  - python=3.12\n",
        )
        .unwrap();
        assert_eq!(config.channels, vec!["defaults".to_string()]);
        assert!(config.declared_channels.is_empty());
        let all_deps = merged_env_yml_deps(&config, Some(&["pandas".to_string()]));

        for op in [CondaHostOp::Create, CondaHostOp::Install] {
            let request = env_yml_host_request(
                op,
                Path::new("/ws/.conda"),
                Path::new("/ws/environment.yml"),
                &config,
                &all_deps,
                None,
            )
            .unwrap();
            assert_eq!(
                request.environment_file.as_deref(),
                Some("/ws/environment.yml")
            );
            assert!(
                request.channels.is_empty(),
                "no channels in the file: the host's configuration applies"
            );
            let additional = request.additional_specs.as_ref().unwrap();
            assert!(additional.contains(&"pandas".to_string()));
            assert!(additional.contains(&"pip".to_string()));
            assert!(!additional.iter().any(|s| s.starts_with("numpy")));
            assert!(!additional.iter().any(|s| s.starts_with("ipykernel")));
            assert!(!additional.iter().any(|s| s.starts_with("python")));

            assert!(request.specs.iter().any(|s| s.starts_with("numpy")));
            assert!(request.specs.contains(&"pandas".to_string()));
            // The parser normalizes `python=3.12` to the version spec `3.12.*`.
            assert!(request.specs.iter().any(|s| s.starts_with("python 3.12")));
            assert!(request.python.as_deref().unwrap().starts_with("3.12"));
            assert!(request.default_python.is_none());
        }

        let declared = crate::project_file::parse_environment_yml_content(
            "channels:\n  - conda-forge\ndependencies:\n  - six\n",
        )
        .unwrap();
        let request = env_yml_host_request(
            CondaHostOp::Create,
            Path::new("/ws/.conda"),
            Path::new("/ws/environment.yml"),
            &declared,
            &merged_env_yml_deps(&declared, None),
            None,
        )
        .unwrap();
        assert_eq!(request.channels, vec!["conda-forge".to_string()]);

        let deps = merged_env_yml_deps(&declared, Some(&["python=3.14t".into()]));
        let request = env_yml_host_request(
            CondaHostOp::Create,
            Path::new("/ws/.conda"),
            Path::new("/ws/environment.yml"),
            &declared,
            &deps,
            None,
        )
        .unwrap();
        assert!(request.free_threaded);
        assert!(request.specs.contains(&"python 3.14.* *_cp314t".into()));
        assert!(request
            .additional_specs
            .unwrap()
            .contains(&"python 3.14.* *_cp314t".into()));
    }

    #[test]
    fn env_yml_hash_prefix_is_builder_specific() {
        let config =
            crate::project_file::parse_environment_yml_content("dependencies:\n  - numpy\n")
                .unwrap();
        let (builtin, owned) = env_yml_prefix(&config, None);
        let (hosted, hosted_owned) = env_yml_prefix(&config, Some("a-host/a-builder"));
        let (other, _) = env_yml_prefix(&config, Some("a-host/b-builder"));
        assert!(owned && hosted_owned);
        assert_ne!(builtin, hosted);
        assert_ne!(hosted, other);
        assert_eq!(builtin.parent(), hosted.parent());
    }

    #[test]
    fn inline_prefixes_are_builder_specific_and_in_the_inline_cache() {
        let specs = vec!["numpy".to_string()];
        let a = host_inline_prefix("a-host/a-builder", &specs, &[], None);
        let b = host_inline_prefix("a-host/b-builder", &specs, &[], None);
        assert_ne!(a, b);
        assert_eq!(
            a.parent().unwrap(),
            crate::inline_env::inline_cache_dir().as_path()
        );
    }
}
