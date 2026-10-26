//! Environment host protocol: an embedding application builds conda
//! environments for the daemon.
//!
//! A host opens a long-lived connection with [`Handshake::EnvironmentHost`].
//! While that connection is registered, the daemon sends
//! [`DaemonToHost::Request`] frames whenever it would otherwise create or
//! change a conda environment with its built-in solver, and waits for one
//! [`HostToDaemon::Response`] per request. The host renews its lease every
//! [`RENEW_INTERVAL`]; the registration ends when the connection closes, the
//! host sends [`HostToDaemon::Close`], or [`LEASE`] passes without a renewal.
//!
//! The daemon never knows what backend the host uses. The contract is conda
//! semantics: MatchSpec strings, channel names passed through unexpanded, the
//! `environment.yml` format, and a conda prefix layout (`conda-meta/` plus a
//! Python interpreter) after every successful request. See
//! `docs/adr/conda-environment-host.md` for the wire specification.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use notebook_protocol::connection::EnvironmentHostBuilder;
use notebook_protocol::connection::{self, Handshake};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;

use crate::client::ClientError;
use crate::protocol::{Request, Response};

/// Version of the environment host message protocol.
pub const ENVIRONMENT_HOST_PROTOCOL: u32 = 1;

/// The daemon drops a registration that has not renewed for this long.
pub const LEASE: Duration = Duration::from_secs(120);

/// How often [`EnvironmentHostRegistration`] renews its lease.
pub const RENEW_INTERVAL: Duration = Duration::from_secs(30);

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Environment host capability reported in `Response::DaemonInfo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvironmentHostInfo {
    /// Highest environment host protocol version the daemon speaks.
    pub protocol: u32,
    /// `host_id` of the registered host, if one is registered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_host_id: Option<String>,
    /// Builder of the registered host, if one is registered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_builder: Option<EnvironmentHostBuilder>,
}

/// What the daemon asks the host to do with a prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CondaHostOp {
    /// Create a new environment at `prefix`. The daemon has already removed
    /// any leftover directory it decided to replace.
    Create,
    /// Bring the existing environment at `prefix` to the requested state.
    Install,
}

/// Why the daemon needs the environment. Informational only (logs, UI copy,
/// telemetry); hosts must not change behavior based on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CondaHostPurpose {
    /// An `environment.yml` project environment.
    EnvYml,
    /// A notebook with conda dependencies in its metadata.
    Inline,
    /// A notebook's own environment created on first launch.
    Prewarmed,
    /// Re-creating a notebook's captured environment.
    Captured,
    /// Adding packages to a running kernel's environment.
    Sync,
}

/// A create or install the daemon wants the host to perform.
///
/// - `specs` is always the **full desired set** of MatchSpecs, never a diff.
/// - `channels` are the declared channels, unexpanded (`defaults`,
///   `nodefaults`, names, or URLs). An empty list means "the host's default
///   channels".
/// - `python` is the Python constraint the notebook or file declared, if
///   any. It is also present in `specs` when declared. `default_python` is the
///   daemon's own default, informational only: the host may apply it.
///
/// With `environment_file` (an `environment.yml` project), the file is the
/// source of truth and the host should apply it with its own semantics (for
/// conda: like `conda env create -f` / `conda env update -f`, including the
/// file's channels, `nodefaults`, and `pip:` section). `additional_specs`
/// then lists only what the daemon adds on top of the file. A host that
/// cannot build from the file may use `specs` instead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CondaHostRequest {
    pub op: CondaHostOp,
    pub purpose: CondaHostPurpose,
    /// Absolute environment prefix chosen by the daemon.
    pub prefix: String,
    /// Full desired MatchSpec set.
    pub specs: Vec<String>,
    #[serde(default)]
    pub channels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_python: Option<String>,
    /// The environment must use a free-threaded (no-GIL) Python build.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub free_threaded: bool,
    /// Absolute path of the `environment.yml` behind this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_file: Option<String>,
    /// With `environment_file`: only the specs the daemon adds on top of
    /// the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_specs: Option<Vec<String>>,
    /// The notebook (room id) this request is for. Absent for work the
    /// daemon does on its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notebook_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notebook_path: Option<String>,
}

/// Well-known values for [`CondaHostError::kind`]. Hosts may send others;
/// the daemon treats unknown kinds like [`error_kind::INTERNAL`].
pub mod error_kind {
    /// An organization or repository policy removed something the
    /// environment needs.
    pub const POLICY_BLOCKED: &str = "policy_blocked";
    /// The requested specs cannot be satisfied.
    pub const SOLVE_FAILED: &str = "solve_failed";
    /// A package, channel, or file was not found.
    pub const NOT_FOUND: &str = "not_found";
    /// The host could not reach a channel.
    pub const NETWORK: &str = "network";
    /// The host stopped because the daemon or the user cancelled.
    pub const CANCELLED: &str = "cancelled";
    /// Anything else.
    pub const INTERNAL: &str = "internal";
}

/// One line in a host error, for example a blocked package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CondaHostErrorItem {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A failure reported by the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CondaHostError {
    /// Machine-readable kind; see [`error_kind`].
    pub kind: String,
    /// Human-readable message shown to the user.
    pub message: String,
    /// Optional itemized details shown under the message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<CondaHostErrorItem>,
    /// Host-specific data. The daemon never interprets it.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub details: serde_json::Value,
}

impl CondaHostError {
    pub fn new(kind: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            message: message.into(),
            items: Vec::new(),
            details: serde_json::Value::Null,
        }
    }
}

/// Frames sent by the daemon on an environment host connection.
// Frames are short-lived and rare (one per environment build), so the size
// of the `Request` variant does not matter; boxing would only complicate
// the public type.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonToHost {
    /// The registration was accepted. Always the first frame on success.
    Registered { protocol: u32 },
    /// The registration was refused; the daemon closes the connection.
    Rejected {
        reason: String,
        /// `host_id` of the host that holds the registration.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        holder: Option<String>,
    },
    /// Work for the host. Exactly one `response` with the same `id` must
    /// follow.
    Request {
        id: String,
        #[serde(flatten)]
        request: CondaHostRequest,
    },
    /// The daemon no longer waits for `id`. The host should stop the work;
    /// a late `response` is ignored.
    Cancel { id: String },
}

/// Frames sent by the host on an environment host connection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HostToDaemon {
    Response {
        id: String,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<CondaHostError>,
        /// Channels the host actually used. Logged only.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        channels_used: Option<Vec<String>>,
    },
    /// Optional progress, shaped like `kernel_env::EnvProgressPhase` JSON.
    /// Unknown shapes are dropped.
    Progress {
        id: String,
        phase: serde_json::Value,
    },
    /// Extend the lease.
    Renew,
    /// End the registration.
    Close,
}

/// Work the daemon sent to a registered host.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum HostEvent {
    Request {
        id: String,
        request: CondaHostRequest,
    },
    Cancel {
        id: String,
    },
}

/// A live environment host registration held by a client.
///
/// Dropping it closes the connection, which ends the registration.
pub struct EnvironmentHostRegistration {
    events: Arc<Mutex<Option<mpsc::UnboundedReceiver<HostEvent>>>>,
    outgoing: mpsc::UnboundedSender<HostToDaemon>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl EnvironmentHostRegistration {
    /// Register as the daemon's environment host.
    ///
    /// Returns `Ok(None)` when the daemon does not advertise the capability.
    /// Returns `Err(ClientError::DaemonError)` when the daemon refuses the
    /// registration, for example because another host holds it.
    pub async fn open(
        socket_path: &Path,
        host_id: &str,
        builder: EnvironmentHostBuilder,
    ) -> Result<Option<Self>, ClientError> {
        if !valid_slug(host_id) {
            return Err(ClientError::ProtocolError("invalid host_id".into()));
        }
        if !valid_slug(&builder.id) {
            return Err(ClientError::ProtocolError("invalid builder id".into()));
        }
        if !daemon_supports_environment_host(socket_path).await? {
            return Ok(None);
        }
        let mut stream = connect(socket_path).await?;
        tokio::time::timeout(CONNECT_TIMEOUT, async {
            connection::send_preamble(&mut stream).await?;
            connection::send_json_frame(
                &mut stream,
                &Handshake::EnvironmentHost {
                    host_id: host_id.to_string(),
                    builder,
                },
            )
            .await
            .map_err(std::io::Error::other)
        })
        .await
        .map_err(|_| ClientError::Timeout)?
        .map_err(ClientError::ConnectionFailed)?;

        let first: Option<DaemonToHost> =
            tokio::time::timeout(CONNECT_TIMEOUT, connection::recv_json_frame(&mut stream))
                .await
                .map_err(|_| ClientError::Timeout)?
                .map_err(protocol_error)?;
        match first {
            Some(DaemonToHost::Registered { .. }) => {}
            Some(DaemonToHost::Rejected { reason, holder }) => {
                return Err(ClientError::DaemonError(match holder {
                    Some(holder) => format!("{reason} (held by {holder})"),
                    None => reason,
                }));
            }
            Some(other) => {
                return Err(protocol_error(format!(
                    "unexpected first environment host frame: {other:?}"
                )))
            }
            None => {
                return Err(protocol_error(
                    "daemon closed the environment host connection",
                ))
            }
        }
        Ok(Some(Self::spawn(stream)))
    }

    /// Drive an already-registered stream. Public for tests and for hosts
    /// that open the connection themselves.
    pub fn spawn<S>(stream: S) -> Self
    where
        S: AsyncRead + AsyncWrite + Send + 'static,
    {
        let (mut reader, mut writer) = tokio::io::split(stream);
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<HostToDaemon>();

        let read_task = tokio::spawn(async move {
            loop {
                match connection::recv_json_frame::<_, DaemonToHost>(&mut reader).await {
                    Ok(Some(DaemonToHost::Request { id, request })) => {
                        if events_tx.send(HostEvent::Request { id, request }).is_err() {
                            break;
                        }
                    }
                    Ok(Some(DaemonToHost::Cancel { id })) => {
                        if events_tx.send(HostEvent::Cancel { id }).is_err() {
                            break;
                        }
                    }
                    Ok(Some(other)) => {
                        log::warn!("[env-host] ignoring unexpected daemon frame: {other:?}");
                    }
                    Ok(None) => break,
                    Err(error) => {
                        log::warn!("[env-host] read failed: {error}");
                        break;
                    }
                }
            }
            // Dropping `events_tx` makes `next_event` return `None`.
        });

        let write_task = tokio::spawn(async move {
            let mut renew = tokio::time::interval(RENEW_INTERVAL);
            renew.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            renew.tick().await;
            loop {
                let message = tokio::select! {
                    message = outgoing_rx.recv() => match message {
                        Some(message) => message,
                        None => HostToDaemon::Close,
                    },
                    _ = renew.tick() => HostToDaemon::Renew,
                };
                let closing = matches!(message, HostToDaemon::Close);
                if let Err(error) = connection::send_json_frame(&mut writer, &message).await {
                    log::warn!("[env-host] write failed: {error}");
                    break;
                }
                if closing {
                    break;
                }
            }
        });

        Self {
            events: Arc::new(Mutex::new(Some(events_rx))),
            outgoing: outgoing_tx,
            tasks: vec![read_task, write_task],
        }
    }

    /// Wait for the next request or cancellation from the daemon.
    ///
    /// Returns `None` once the connection is closed. Only one caller may wait
    /// at a time; a concurrent second caller gets `None`.
    pub async fn next_event(&self) -> Option<HostEvent> {
        let receiver = self.events.lock().ok()?.take()?;
        let mut slot = ReceiverSlot {
            home: self.events.clone(),
            receiver: Some(receiver),
        };
        let receiver = slot.receiver.as_mut()?;
        receiver.recv().await
    }

    /// Report that a request succeeded. `channels_used` is optional and only
    /// logged by the daemon.
    pub fn respond_ok(
        &self,
        id: &str,
        channels_used: Option<Vec<String>>,
    ) -> Result<(), ClientError> {
        self.send(HostToDaemon::Response {
            id: id.to_string(),
            ok: true,
            error: None,
            channels_used,
        })
    }

    /// Report that a request failed.
    pub fn respond_error(&self, id: &str, error: CondaHostError) -> Result<(), ClientError> {
        self.send(HostToDaemon::Response {
            id: id.to_string(),
            ok: false,
            error: Some(error),
            channels_used: None,
        })
    }

    /// Report progress for a request. `phase` should match
    /// `kernel_env::EnvProgressPhase`'s JSON shape; unknown shapes are dropped.
    pub fn progress(&self, id: &str, phase: serde_json::Value) -> Result<(), ClientError> {
        self.send(HostToDaemon::Progress {
            id: id.to_string(),
            phase,
        })
    }

    /// End the registration.
    pub fn close(&self) {
        let _ = self.outgoing.send(HostToDaemon::Close);
    }

    fn send(&self, message: HostToDaemon) -> Result<(), ClientError> {
        self.outgoing.send(message).map_err(|_| disconnected())
    }
}

impl Drop for EnvironmentHostRegistration {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

/// Puts the receiver back when `next_event` finishes or is cancelled.
struct ReceiverSlot {
    home: Arc<Mutex<Option<mpsc::UnboundedReceiver<HostEvent>>>>,
    receiver: Option<mpsc::UnboundedReceiver<HostEvent>>,
}

impl Drop for ReceiverSlot {
    fn drop(&mut self) {
        if let (Some(receiver), Ok(mut home)) = (self.receiver.take(), self.home.lock()) {
            *home = Some(receiver);
        }
    }
}

/// Slug rule shared by `host_id` and `builder.id`: 1–64 lowercase ASCII
/// letters, digits, or `-`, starting with a letter, and not `unknown`.
pub fn valid_slug(value: &str) -> bool {
    crate::telemetry::valid_host_id(value)
}

#[cfg(unix)]
async fn connect(socket_path: &Path) -> Result<tokio::net::UnixStream, ClientError> {
    tokio::time::timeout(
        CONNECT_TIMEOUT,
        tokio::net::UnixStream::connect(socket_path),
    )
    .await
    .map_err(|_| ClientError::Timeout)?
    .map_err(ClientError::ConnectionFailed)
}

#[cfg(windows)]
async fn connect(
    socket_path: &Path,
) -> Result<tokio::net::windows::named_pipe::NamedPipeClient, ClientError> {
    connection::connect_named_pipe_client(socket_path, CONNECT_TIMEOUT)
        .await
        .map_err(ClientError::ConnectionFailed)
}

async fn daemon_supports_environment_host(socket_path: &Path) -> Result<bool, ClientError> {
    let mut stream = connect(socket_path).await?;
    let response = tokio::time::timeout(CONNECT_TIMEOUT, async {
        connection::send_preamble(&mut stream)
            .await
            .map_err(protocol_error)?;
        connection::send_json_frame(&mut stream, &Handshake::Pool)
            .await
            .map_err(protocol_error)?;
        connection::send_json_frame(&mut stream, &Request::GetDaemonInfo)
            .await
            .map_err(protocol_error)?;
        connection::recv_json_frame::<_, Response>(&mut stream)
            .await
            .map_err(protocol_error)?
            .ok_or_else(disconnected)
    })
    .await
    .map_err(|_| ClientError::Timeout)??;
    Ok(matches!(
        response,
        Response::DaemonInfo {
            environment_host: Some(EnvironmentHostInfo { protocol, .. }),
            ..
        } if protocol >= ENVIRONMENT_HOST_PROTOCOL
    ))
}

fn disconnected() -> ClientError {
    ClientError::ProtocolError("environment host connection closed".into())
}

fn protocol_error(error: impl std::fmt::Display) -> ClientError {
    ClientError::ProtocolError(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request() -> CondaHostRequest {
        CondaHostRequest {
            op: CondaHostOp::Create,
            purpose: CondaHostPurpose::Inline,
            prefix: "/tmp/env".into(),
            specs: vec!["ipykernel".into(), "pandas".into()],
            channels: vec![],
            python: None,
            default_python: Some(">=3.13".into()),
            free_threaded: false,
            environment_file: None,
            additional_specs: None,
            notebook_id: Some("669d39ec-39d6-4160-815c-b46e170cde8d".into()),
            notebook_path: None,
        }
    }

    #[test]
    fn request_frame_flattens_the_request() {
        let frame = DaemonToHost::Request {
            id: "r1".into(),
            request: sample_request(),
        };
        let value = serde_json::to_value(&frame).unwrap();
        assert_eq!(value["type"], "request");
        assert_eq!(value["op"], "create");
        assert_eq!(value["prefix"], "/tmp/env");
        assert_eq!(value["purpose"], "inline");
        assert_eq!(value["default_python"], ">=3.13");
        assert!(value.get("python").is_none());
        assert!(value.get("free_threaded").is_none());
        assert!(value.get("environment_file").is_none());
        let back: DaemonToHost = serde_json::from_value(value).unwrap();
        assert_eq!(back, frame);
    }

    #[test]
    fn minimal_request_parses_with_defaults() {
        let parsed: DaemonToHost = serde_json::from_str(
            r#"{"type":"request","id":"r1","op":"install","purpose":"sync","prefix":"/p","specs":["numpy"]}"#,
        )
        .unwrap();
        let DaemonToHost::Request { request, .. } = parsed else {
            panic!("expected a request");
        };
        assert!(request.channels.is_empty());
        assert!(!request.free_threaded);
        assert!(request.additional_specs.is_none());
    }

    #[test]
    fn host_frames_round_trip() {
        let ok: HostToDaemon =
            serde_json::from_str(r#"{"type":"response","id":"r1","ok":true}"#).unwrap();
        assert_eq!(
            ok,
            HostToDaemon::Response {
                id: "r1".into(),
                ok: true,
                error: None,
                channels_used: None,
            }
        );
        let failed: HostToDaemon = serde_json::from_str(
            r#"{"type":"response","id":"r1","ok":false,"error":{"kind":"policy_blocked","message":"blocked","items":[{"label":"pillow 8.4.0","detail":"CVE"}],"details":{"policy":"p"}}}"#,
        )
        .unwrap();
        let HostToDaemon::Response {
            error: Some(error), ..
        } = failed
        else {
            panic!("expected an error response");
        };
        assert_eq!(error.kind, error_kind::POLICY_BLOCKED);
        assert_eq!(error.items[0].label, "pillow 8.4.0");
        assert_eq!(error.details["policy"], "p");
        let renew: HostToDaemon = serde_json::from_str(r#"{"type":"renew"}"#).unwrap();
        assert_eq!(renew, HostToDaemon::Renew);
    }

    #[test]
    fn daemon_info_capability_round_trips() {
        let info = EnvironmentHostInfo {
            protocol: 1,
            active_host_id: Some("kilo-desktop".into()),
            active_builder: Some(EnvironmentHostBuilder {
                id: "anaconda-desktop-bridge".into(),
                version: Some("0.2.0".into()),
            }),
        };
        let value = serde_json::to_value(&info).unwrap();
        let back: EnvironmentHostInfo = serde_json::from_value(value).unwrap();
        assert_eq!(back, info);
        let idle: EnvironmentHostInfo = serde_json::from_str(r#"{"protocol":1}"#).unwrap();
        assert!(idle.active_host_id.is_none());
    }

    #[tokio::test]
    async fn registration_forwards_requests_and_responses() {
        let (client, mut server) = tokio::io::duplex(64 * 1024);
        let registration = EnvironmentHostRegistration::spawn(client);
        let mut request = sample_request();
        request.op = CondaHostOp::Install;
        request.purpose = CondaHostPurpose::Sync;
        connection::send_json_frame(
            &mut server,
            &DaemonToHost::Request {
                id: "r1".into(),
                request,
            },
        )
        .await
        .unwrap();
        let event = registration.next_event().await.unwrap();
        assert!(matches!(event, HostEvent::Request { ref id, .. } if id == "r1"));
        registration
            .respond_error("r1", CondaHostError::new(error_kind::INTERNAL, "boom"))
            .unwrap();
        let frame: HostToDaemon = connection::recv_json_frame(&mut server)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(frame, HostToDaemon::Response { ok: false, .. }));
        registration.close();
        let frame: HostToDaemon = connection::recv_json_frame(&mut server)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(frame, HostToDaemon::Close);
        drop(server);
        assert!(registration.next_event().await.is_none());
    }
}
