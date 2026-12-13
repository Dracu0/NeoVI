# Windows build and release workspace

Run these commands from a NeoVI checkout. The default workspace is a sibling of the main clone. For a clone named `NeoVI`, this is `..\NeoVI-workspace`.

## Everyday iteration

```powershell
.\scripts\workspace.ps1 paths
.\scripts\build-release.ps1 -AllowDirty -SkipInstaller
.\scripts\workspace.ps1 list | Format-Table Kind,Version,Built,Id
.\scripts\workspace.ps1 verify -From latest
.\scripts\workspace.ps1 install -From latest
```

Use `.\scripts\build-release.ps1 -AllowDirty -SkipInstaller -Install` to build and switch in one step. Close the local launcher and runtime before switching. Packaging alone can run while you use the previous install. The scripts never launch the game.

Launch `run\current\neovi-launcher.exe`. Use the launcher to install optional runtimes there. Keep game data and saves in their configured locations. New installs extract a verified ZIP into staging, check both program hashes and carry over extra files such as DLLs. A file you edited locally that conflicts with a new package stops the switch. Move that file aside before retrying. Leave `.neovi-install.json` in place so the installer can distinguish shipped files from local additions.

```powershell
.\scripts\workspace.ps1 rollback              # Swap back to the last complete install
.\scripts\workspace.ps1 install -From v0.3.6  # Select a saved release by version
```

Rollback restores the entire prior directory, including its local files. Repeating rollback switches between the last two installs. Installing an older release instead preserves the current local additions. Each switch saves the outgoing directory under `run\backups`. These backups can include large runtimes.

## Storage

| Workspace path | Contents |
| --- | --- |
| `builds\vX.Y.Z\<iteration>\` | One complete build with the unpacked portable folder, ZIP, optional NSIS installer, SHA-256 sums, notes, build information and manifest |
| `releases\vX.Y.Z\<build-id>\` | Saved package files and metadata, without the unpacked folder or user runtimes |
| `run\current\` | Stable local installation for the launcher and runtime |
| `run\backups\` | Previous local installations |
| `cache\cargo\<checkout-id>\` | Cargo intermediates, compiled shaders and separate launcher target |
| `archive\builds\vX.Y.Z\` | Older iterations moved by `tidy` |

Each iteration name contains a UTC timestamp, the first 12 commit digits, a dirty marker when applicable and a unique suffix. Repackaging the same binaries produces a separate iteration with the same embedded build ID. Only a completed staging directory becomes visible in history. Read `release-manifest.json` for the full commit, binary hashes and package sizes.

`latest` selects the newest completed build for this checkout and its current `VERSION`. Linked Git worktrees share the workspace and local install, with distinct caches and latest selections. Switching branches in the same folder retains that checkout's history. Pass the exact `Id` from `list` or a full package directory to select a specific iteration. A version like `v0.3.6` selects its most recently built release snapshot.

```powershell
.\scripts\workspace.ps1 tidy -Keep 5 -WhatIf
.\scripts\workspace.ps1 tidy -Keep 5
```

Tidy keeps five builds per version from this checkout by default. It moves the others into `archive\builds`. It leaves releases, backups and other checkouts alone. Archived builds remain usable by full directory path. No automatic deletion runs. Review old backups and archived folders separately when reclaiming disk space.

## Release a tested build

1. Update `VERSION` with `.\scripts\set-version.ps1 -Bump patch -ChangelogTitle "Short summary"`. Review the changelog and commit the source.
2. Run `.\scripts\release.ps1` for the checks, portable build and installer. Use `-AllowMissingNsis` for a portable build when NSIS is unavailable.
3. Inspect the result with `.\scripts\workspace.ps1 list`. Use `install -From <iteration>` to run the candidate locally.
4. To publish those exact files, run `.\scripts\release.ps1 -From <iteration> -Publish`. This runs checks again and verifies the saved artifacts against their manifest. It requires a clean original package with the current version and commit. `-SkipBuild` creates a new package from cached binaries and is unsuitable for this step.

Use `.\scripts\workspace.ps1 archive -From <iteration>` to save a local snapshot without publishing. Publication also saves a snapshot. A different package with an existing build ID cannot overwrite that snapshot. Saving a snapshot does not imply a GitHub release exists. The normal tag workflow keeps an existing local publication's assets intact.

## Overrides

- Set `$env:NEOVI_WORKSPACE` to an absolute directory to relocate managed storage. This selects a location for future operations. It does not migrate files.
- `-TargetDir` overrides `CARGO_TARGET_DIR`, which overrides the per-checkout cache. Use a separate target for each checkout. Windows scripts keep shaders under this target. Plain Cargo and Linux builds retain their original paths.
- `-Dist` explicitly selects reusable automation output, for example `release-dist` in CI. It bypasses managed history. Keep it separate from `builds`, `releases` and `run`.
- `launcher\dist` is temporary Vite output for Tauri. The workspace holds the finished Windows packages.
- On a linked worktree, set `LARP_SHADER_REPLACE` to the selected package's `neovi-win64\shader-replace` for the ignored packaged shader test, or set `NEOVI_WORKSPACE` to use the stable install.
