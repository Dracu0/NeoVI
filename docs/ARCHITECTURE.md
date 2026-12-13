# NeoVI Architecture & Repository Layout

NeoVI is an NVIDIA-focused downstream fork of [VODKA](https://github.com/skuza-oss/vodka) maintained at [`Dracu0/NeoVI`](https://github.com/Dracu0/NeoVI).

## Directory Map

```text
neovi/
├── VERSION                     # Single source of truth for NeoVI SemVer (synced via scripts/set-version.ps1)
├── Cargo.toml / Cargo.lock     # Rust workspace manifest (builds neovi.exe + core runtime crates)
├── apps/
│   └── larp/                   # Main runtime entrypoint binary (produces neovi.exe)
├── crates/                     # Core runtime workspace crates (kept at upstream paths for patch compatibility)
│   ├── larp-core/              # Config, environment switches, portable path policy, gamepad definitions
│   ├── larp-deflate/           # Native libdeflate bindings
│   ├── larp-formats/           # Title container, texture tiling/addrlib, BCpack, ActionScript/SWF formats
│   ├── larp-game/              # Title hooks, settings.ini schema, UI prompt injection
│   ├── larp-gpu/               # D3D12 backend, D3D12MA allocator, residency/VRAM manager, DLSS/FSR/XeSS/FG, overlay
│   ├── larp-hle/               # High-level Xbox OS, Win32/GameInput, mouselook, PlayStation controller support
│   ├── larp-loader/            # PE/XVD executable loading
│   ├── larp-opus/              # Bundled libopus audio decoding
│   ├── larp-pe/                # PE inspection helpers
│   ├── larp-pipeline/          # Offline & runtime pipeline compilation
│   ├── larp-shader/            # GCN/RDNA -> DXIL shader translator and optimizer
│   ├── larp-tracy/             # Optional Tracy profiling instrumentation
│   └── larp-ultrawide/         # Aspect-ratio and ultrawide HUD patches
├── launcher/                   # Tauri v2 desktop launcher (produces neovi-launcher.exe)
│   ├── src/
│   │   ├── main.ts             # Launcher UI shell, state management, settings/mods/runtimes/console views
│   │   ├── controls.ts         # Settings definitions, SVG icons, render scale math
│   │   ├── palette.ts          # Theme presets & Palette Studio token engine
│   │   ├── styles/             # Stylesheets (theme.css, style.css, shell.css, mods.css)
│   │   ├── fonts/              # Bundled Archivo webfont
│   │   └── locales/            # 12 localized UI catalogs (ar, de, es, fr, it, ko, pl, pt-BR, ru, tr, zh-CN, zh-TW)
│   ├── src-tauri/              # Rust desktop backend (config, process runner, runtimes, pcsetup, Dracu0/NeoVI updater)
│   └── tests/                  # Node unit & localization tests (52 tests)
├── shaders/
│   ├── replace/                # Active HLSL replacement shaders compiled by apps/larp/build.rs via DXC
│   └── disabled/               # Retired or experimental shader sources (not packaged)
├── scripts/                    # Unified Windows versioning, verification, build, and release scripts
│   ├── set-version.ps1         # Verify (-Check), set (-Version), or bump (-Bump) NeoVI version everywhere
│   ├── check.ps1               # Full preflight verification (version check, Rust libs, launcher UI + Rust tests)
│   ├── build-release.ps1       # ThinLTO Windows build, package verification and optional local install
│   ├── release.ps1             # End-to-end release orchestrator (verify -> build -> tag -> push -> GitHub Release)
│   ├── get-runtimes.ps1        # Runtime DLL installer helper
│   ├── workspace.ps1           # Build history, checksums, local installs, rollback and archiving
│   ├── lib/                    # Shared toolchain, path, package and install functions
│   └── tests/                  # Automated tests for release packaging and GitHub issue-log automation
├── packaging/windows/          # NSIS installer source (neovi-setup.nsi)
├── linux/                      # Proton / Wine setup, run, and build helpers + tests
├── third-party/                # Vendored C libraries (libdeflate-1.27, opus-1.5.2)
├── docs/                       # Repository architecture & developer guides
└── .github/                    # CI workflows (check.yml, release.yml, linux.yml, issue-logs-check.yml) & templates
```

## Why `apps/larp/` and `crates/larp-*` Keep Their Upstream Directory Names

NeoVI selectively integrates verified fixes from upstream [LarpCity](https://github.com/larpcity/larp), [Clancy-Larp](https://github.com/ka1qux/clancy-larp), and [VODKA](https://github.com/skuza-oss/vodka). Preserving the internal crate layout (`apps/larp/`, `crates/larp-*`) allows cross-repo diffs and patches to apply cleanly without rewriting hundreds of import paths, while all shipped binaries (`neovi.exe`, `neovi-launcher.exe`), build stamps (`NEOVI-BUILD-ID`), launcher identity (`app.neovi.launcher`), GitHub updates (`Dracu0/NeoVI`), and release packages (`neovi-win64.zip`, `NeoVI-Setup.exe`) are branded consistently as **NeoVI**.

## Build outputs

The [Windows workspace guide](WORKSPACE.md) covers the iteration and release commands. The main clone and linked worktrees use one sibling workspace. A checkout-specific cache isolates Cargo outputs and compiled replacement shaders. Each successful package gets its own directory in `builds`. A saved release contains only verified artifacts and metadata. The launcher's stable install and local runtimes live in `run/current`.

Direct Cargo builds still use their conventional target directory. Tauri embeds the web files generated in `launcher/dist`. Neither directory is a Windows distribution.
