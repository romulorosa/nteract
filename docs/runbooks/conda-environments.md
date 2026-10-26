# Conda notebook environments

Notebooks can use Python 3.12 from Anaconda or conda-forge. The Python 3.13
floor is a default for managed environments without a Python specification,
not a minimum for an explicitly pinned environment. Package availability and
the dependencies you request still determine which versions can solve.

Place an `environment.yml` beside your notebook, for example:

```yaml
name: notebook-python312
channels:
  - main
dependencies:
  - python=3.12
  - numpy
```

The daemon adds the notebook runtime packages, including `ipykernel`, widgets,
and PyArrow. It defaults to regular CPython using an optional `python_abi`
constraint; it does not require the `python-gil` selector package.
Dependency synchronization preserves the installed Python package, including
its version and build, so it cannot silently switch interpreter ABIs.
For free-threaded Python, use a bare pin such as `python=3.14t`, an explicit
build, or a regular version constraint plus `python-freethreading`. Operator
expressions such as `python>=3.14t` are rejected rather than selecting a GIL
build.

## Channels

Managed Conda and Pixi environments, including prewarmed pools, resolve:

| Channel | Repository |
|---------|------------|
| `main` | `https://repo.anaconda.com/pkgs/main` |
| `main-x` | `https://repo.anaconda.cloud/repo/main-x` |
| `defaults` | Anaconda `pkgs/main`, `pkgs/r`, plus `pkgs/msys2` on Windows |
| `conda-forge` | `https://conda.anaconda.org/conda-forge` |

Full repository URLs and other channel names also work. Declared order sets
priority. Adding `main-x` does not implicitly add `main`; list both when using
Anaconda's extended package collection. User-owned Pixi projects continue to
use Pixi's own configuration and channel resolution.
Package-specific channels also accept these aliases, for example `main::numpy`
or `main-x::a2wsgi` alongside the corresponding channel in the channel list.

## Authentication for main-x

The daemon uses the rattler/Pixi credential store for repository metadata,
package downloads, and lock-based reinstalls. With Pixi installed, Anaconda's
CLI can configure those credentials:

```sh
ana login
ana feature enable main-x --pixi
```

Then add `main-x` after `main` in your environment's channels. An existing
conda-only login may not populate the rattler/Pixi store. `RATTLER_AUTH_FILE`
can select a credential file for the daemon process; keep tokens out of
notebooks and channel URLs.
If the credential store cannot be loaded, the daemon logs a warning and
continues without authentication so public channels remain usable. Repair the
store before downloading packages that require authentication.

See [Anaconda CLI's main-x setup](https://github.com/anaconda/anaconda-cli#configuring-conda-and-pixi-for-anaconda-channels)
for authentication setup. Credentials must grant access to the requested
channel; configuring the URL alone does not grant access.

## Environments built by an embedding application

An application that embeds nteract can register as the daemon's environment
host (see [the ADR](../adr/conda-environment-host.md)). While it is
registered, the daemon sends every conda create or install to that
application instead of solving with rattler; uv, pixi, and existing
environments picked with the local Python environment picker are unaffected.

- The daemon's `GetDaemonInfo` response includes `environment_host` with
  `active_host_id` and `active_builder` when a host is registered.
- The daemon log prefix is `[env-host]`: registration, every request with its
  op, prefix, specs, and channels, and the result.
- Host-built envs live in the usual cache directories under different hashes
  than rattler-built ones, and are collected the same way.
- New conda notebooks record `channels: []`, which means the host's default
  channels. A notebook that declares channels passes them to the host as
  written.
- A failure appears as `env.error` in the runtime state (shown in the
  notebook banner and in runt-mcp results) with reason
  `conda_env_host_failed` or `conda_env_host_unavailable`. The daemon never
  retries host work with rattler.
- A daemon started with `--environment-host-grace-secs N` waits up to N
  seconds after start for the host before building conda envs itself; the
  progress banner shows "Waiting for the environment host...".
