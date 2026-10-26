# Conda Environment Host

**Status:** Proposed, 2026-10-25. Implemented behind an opt-in registration;
needs maintainer agreement on the transport and the host-mode semantics below
before it is marked Accepted.

## Related ADRs

- `docs/adr/captured-environment-lifecycle.md` - captured identity (intent plus
  `env_id`) and the `Missing` / `Partial` / `Usable` disk states. Host-built
  envs follow the same rules with a builder tag in the hash.
- `docs/adr/kernel-env-trust.md` and the project-directory trust gate - trust
  decides whether an environment may be built at all. Host builds start only
  after those gates.
- `docs/adr/document-split.md` - RuntimeStateDoc carries launch, progress, and
  error state, including the new `env.error`.

## Context

The daemon builds conda environments with rattler: it solves against
`conda-forge` (or the declared channels), downloads packages, and links the
prefix itself. That is the right default, but an application that embeds
nteract may need conda environments to be built by its own tooling instead,
for example to apply an organization's channel configuration, credentials,
mirrors, or package policies that rattler knows nothing about.

Principle 6 in `crates/runtimed/AGENTS.md` says the daemon manages runtime
resources: clients request kernels and never spawn them. This ADR keeps that
principle. The daemon still decides which environment a notebook needs, where
it lives, when it is created, reused, captured, or collected, and how the
kernel is launched. Only the build step - "make this prefix contain these
packages" - is delegated.

## Decision 1: A registered host builds conda environments over a callback

An embedding application opens a long-lived connection with
`Handshake::EnvironmentHost { host_id, builder }`. While that registration is
live, every conda create or install the daemon would perform with rattler is
sent to the host as a request frame on that connection, and the daemon waits
for exactly one response.

The callback transport was chosen over a per-operation command (`exec` a
configured binary with NDJSON on stdio) because:

- the registration is tied to the host's lifetime either way, so "no provider
  when the host is not connected" applies to both transports;
- a callback keeps the host's backend warm (no cold start per build) and lets
  the host show its own UI and progress;
- no host-supplied argv is ever executed by the daemon.

Inside the daemon every conda build site goes through one seam,
`CondaEnvBuilder::{Builtin, Host}` (`crates/runtimed/src/conda_env_builder.rs`),
so a command transport can be added later without touching call sites.

## Decision 2: Registration rules

- Memory-only, owned by one connection. One active host per daemon; a second
  registration is rejected and the rejection names the holder.
- Lease: 120 s; the client renews every 30 s. Closing, disconnecting, or a
  lapsed lease ends the registration and the daemon returns to rattler.
- Daemon-wide: on a shared daemon, rooms opened by any client build through
  the host while it is registered. `DaemonInfo.environment_host` names the
  active host and builder, and `env.progress` / `env.error` name the host.
- Trust: any same-UID client can register, consistent with the daemon's
  security model (same-UID clients are trusted). No extra authentication.
- `host_id` and `builder.id` are slugs: 1-64 lowercase ASCII letters, digits,
  or `-`, starting with a letter, not `unknown`.

## Decision 3: No rattler fallback for host work

While a host is registered, host errors fail the operation. Requests waiting
when the registration ends fail as "host unavailable". New requests after the
registration ends use rattler. Package changes to an environment the host
built always go through a host; with none registered they fail instead of
letting rattler modify a host-built prefix.

## Decision 4: Startup grace period

`runtimed run --environment-host-grace-secs N` (or
`RUNTIMED_ENVIRONMENT_HOST_GRACE_SECS`) holds conda pool warming and conda
builds from daemon start until a host registers or N seconds pass. Waiting
builds report the `awaiting_environment_host` progress phase. After the grace,
builds use rattler. The grace is never re-armed. uv, pixi, and deno are never
held. A host that wants fail-closed behavior registers even when its backend
is unhealthy and answers with errors.

## Decision 5: Environment identity and placement

The daemon keeps choosing prefixes. Host-built envs live in the same cache
directories as rattler-built ones, so `env_gc_loop` collects them, but their
hashes include a builder tag `<host_id>/<builder_id>`
(`compute_env_hash_for_builder`). The builder version is never hashed.
Consequences:

- host-built and rattler-built envs never share a prefix;
- switching backends under the same `host_id` never reuses envs resolved
  under different channels or policies;
- a backend upgrade keeps existing envs.

Per environment kind:

- **`conda:prewarmed`** - no conda pool while a host is registered. On first
  launch the host creates the notebook's own env at the unified captured path
  (tagged hash); the daemon then captures intent and `env_id` exactly like the
  pool path, recording the declared channels (empty means the host's
  default). Reopen is a cache hit; a partial dir is re-created through the
  host. Rattler's captured repair and lock rebuild never touch host-tagged
  envs.
- **`conda:inline`** - a cache hit (Python present and every spec name in
  `conda-meta`) stays local; otherwise the host creates the env from the
  declared channels, unexpanded.
- **`conda:env_yml`** - prefix resolution is unchanged (`prefix:`, `name:`,
  or a tagged hash in `conda-envs/`). On a Python mismatch the daemon deletes
  and re-creates daemon-owned prefixes and never deletes user prefixes; for a
  user prefix it asks the host to install.
- **Existing environments** selected with the local Python environment picker
  are launched as-is and never sent to the host.

New conda notebooks created while a host is registered record `channels: []`
instead of `["conda-forge"]`. Channel drift for host-built envs compares the
declared channels; for rattler-built envs `[]` and `["conda-forge"]` are
equal.

## Decision 6: Structured errors

RuntimeStateDoc gains daemon-owned `env.error {kind, message, items[],
host_id}`, cleared when an environment is next prepared or changed
successfully. Two `KernelErrorReason`s:

- `conda_env_host_failed` - the host answered with an error;
- `conda_env_host_unavailable` - disconnect, timeout, a protocol break, or a
  success response without a usable prefix.

`error_details` keeps a one-line message for older clients. nteract renders
`message` and `items` generically, and runt-mcp includes `env_error` in
runtime and sync results. Host `details` never enter RuntimeStateDoc.

## Wire specification (protocol 1)

Framing is the daemon's standard connection framing: the 5-byte preamble,
then 4-byte big-endian length-prefixed JSON frames. Capability discovery is a
Pool `GetDaemonInfo`; the daemon supports the host protocol when the response
has `environment_host.protocol >= 1`.

### Handshake

```json
{"channel":"environment_host","host_id":"example-host","builder":{"id":"example-builder","version":"1.2.3"}}
```

The daemon answers with exactly one of:

```json
{"type":"registered","protocol":1}
{"type":"rejected","reason":"another environment host is registered","holder":"other-host"}
```

After `rejected` the daemon closes the connection.

### Daemon to host

```json
{"type":"request","id":"<uuid>","op":"create","purpose":"inline",
 "prefix":"/abs/prefix","specs":["ipykernel","pandas"],"channels":[],
 "python":"3.12","default_python":">=3.13","free_threaded":false,
 "environment_file":"/abs/environment.yml","additional_specs":["pip"],
 "notebook_id":"<room uuid>","notebook_path":"/abs/notebook.ipynb"}
{"type":"cancel","id":"<uuid>"}
```

- `op`: `create` (the daemon removed any leftover dir it decided to replace)
  or `install` (bring the existing prefix to the requested state).
- `purpose`: `env_yml`, `inline`, `prewarmed`, `captured`, `sync`.
  Informational only.
- `specs`: the full desired MatchSpec set, never a diff.
- `channels`: declared channels, unexpanded; empty means the host's default.
- `python`: the declared constraint, omitted when none was declared.
  `default_python` is the daemon's default, informational.
- `environment_file` / `additional_specs`: present for `environment.yml`
  projects. The host should apply the file with its own semantics
  (`conda env create -f` / `conda env update -f`, including `nodefaults` and
  `pip:`), then add `additional_specs`. A host that cannot build from the file
  may use `specs`.
- `cancel`: the daemon stopped waiting (caller dropped or the 30 minute
  timeout passed). A late response is ignored.

### Host to daemon

```json
{"type":"response","id":"<uuid>","ok":true,"channels_used":["defaults"]}
{"type":"response","id":"<uuid>","ok":false,
 "error":{"kind":"policy_blocked","message":"...","items":[{"label":"pillow 8.4.0","detail":"..."}],"details":{}}}
{"type":"progress","id":"<uuid>","phase":{"phase":"solving","spec_count":3}}
{"type":"renew"}
{"type":"close"}
```

- One `response` per request. `channels_used` is logged only.
- `error.kind`: `policy_blocked`, `solve_failed`, `not_found`, `network`,
  `cancelled`, `internal`, or any other string (treated like `internal`).
- `progress.phase` uses the `EnvProgressPhase` JSON shape; unknown shapes are
  dropped.
- After `ok`, the prefix must contain `conda-meta/` and a Python interpreter
  (`bin/python` on Unix, `python.exe` at the prefix root on Windows);
  otherwise the daemon reports `conda_env_host_unavailable`.

Clients: `runtimed_client::environment_host::EnvironmentHostRegistration`
(Rust) and `openEnvironmentHostRegistration` in `@runtimed/node`. The fake
host in `crates/runtimed/tests/environment_host.rs` is the conformance
reference.

## Alternatives considered

- **Command transport (exec a configured binary per operation).** Simpler to
  test in isolation and usable by CLI-only embedders, but pays a cold start
  per build and needs static configuration. Kept as a future option behind
  `CondaEnvBuilder`.
- **Launch-only (the host builds, the daemon only launches existing
  prefixes).** The local environment picker already covers "launch an
  existing env"; it cannot serve inline dependencies, captured envs, or
  hot-sync without moving environment selection out of the daemon.
- **Per-notebook delegation.** Rejected: policy is a property of the machine
  and the embedding application, not of one notebook.

## Deferred

- The confirm-then-continue notice flow (host warnings that need a user
  response) and its interaction with the project trust prompt.
- A host-built conda pool (instant start for new notebooks in host mode).
- A command/stdio transport and static configuration for other embedders.
- A Python binding for registration.
