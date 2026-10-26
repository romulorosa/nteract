//! Environment host bindings: a Node host builds conda environments for the
//! daemon. The Rust client owns the socket and the lease renewal.
//!
//! Pull model: call `nextEvent()` in a loop and answer each request with
//! `respondOk()` or `respondError()`. Events are JSON strings shaped like the
//! daemon's frames (see `runtimed_client::environment_host`).

use std::path::PathBuf;
use std::sync::Arc;

use napi_derive::napi;
use runtimed_client::environment_host::{
    CondaHostError, DaemonToHost, EnvironmentHostBuilder,
    EnvironmentHostRegistration as ClientRegistration, HostEvent,
};

use crate::error::to_napi_err;

#[napi(object)]
pub struct OpenEnvironmentHostRegistrationOptions {
    /// Explicit daemon endpoint. Opening a registration never starts a daemon.
    pub socket_path: String,
    /// Stable product slug (lowercase letters, digits, `-`), e.g. "kilo-desktop".
    pub host_id: String,
    /// Stable slug of the backend that builds the environments. Part of the
    /// cache key of every environment this host builds.
    pub builder_id: String,
    /// Builder version, for logs and diagnostics only.
    pub builder_version: Option<String>,
}

/// A live environment host registration. Keep it alive while the host should
/// build conda environments; closing or collecting it ends the registration.
#[napi]
pub struct EnvironmentHostRegistration {
    inner: Arc<ClientRegistration>,
}

#[napi]
impl EnvironmentHostRegistration {
    /// Wait for the next daemon event (JSON). Resolves `null` once the
    /// connection is closed. Only one caller may wait at a time.
    #[napi]
    pub async fn next_event(&self) -> napi::Result<Option<String>> {
        let Some(event) = self.inner.next_event().await else {
            return Ok(None);
        };
        let frame = match event {
            HostEvent::Request { id, request } => DaemonToHost::Request { id, request },
            HostEvent::Cancel { id } => DaemonToHost::Cancel { id },
        };
        serde_json::to_string(&frame)
            .map(Some)
            .map_err(|e| napi::Error::from_reason(e.to_string()))
    }

    /// Report that a request succeeded. `channels_used` is optional and only
    /// logged by the daemon.
    #[napi]
    pub fn respond_ok(&self, id: String, channels_used: Option<Vec<String>>) -> napi::Result<()> {
        self.inner
            .respond_ok(&id, channels_used)
            .map_err(to_napi_err)
    }

    /// Report that a request failed. `error_json` is a JSON object
    /// `{kind, message, items?: [{label, detail?}], details?}`.
    #[napi]
    pub fn respond_error(&self, id: String, error_json: String) -> napi::Result<()> {
        let error: CondaHostError = serde_json::from_str(&error_json)
            .map_err(|e| napi::Error::from_reason(format!("invalid error JSON: {e}")))?;
        self.inner.respond_error(&id, error).map_err(to_napi_err)
    }

    /// Report progress (JSON shaped like `EnvProgressPhase`).
    #[napi]
    pub fn progress(&self, id: String, phase_json: String) -> napi::Result<()> {
        let phase: serde_json::Value = serde_json::from_str(&phase_json)
            .map_err(|e| napi::Error::from_reason(e.to_string()))?;
        self.inner.progress(&id, phase).map_err(to_napi_err)
    }

    /// End the registration.
    #[napi]
    pub fn close(&self) {
        self.inner.close();
    }
}

/// Register as the daemon's environment host. Resolves `null` when the daemon
/// does not support it; rejects when another host holds the registration.
#[napi]
pub async fn open_environment_host_registration(
    options: OpenEnvironmentHostRegistrationOptions,
) -> napi::Result<Option<EnvironmentHostRegistration>> {
    ClientRegistration::open(
        &PathBuf::from(options.socket_path),
        &options.host_id,
        EnvironmentHostBuilder {
            id: options.builder_id,
            version: options.builder_version,
        },
    )
    .await
    .map(|registration| {
        registration.map(|inner| EnvironmentHostRegistration {
            inner: Arc::new(inner),
        })
    })
    .map_err(to_napi_err)
}
