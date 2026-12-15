//! Validate the whole package before moving any installed files. Keep backups
//! until the new launcher starts successfully, including a separate running exe.
use super::*;

#[derive(Clone, Copy)]
struct FileStamp {
    len: u64,
    sha256: [u8; 32],
}

pub(super) struct StagedFile {
    file: NamedTempFile,
    stamp: FileStamp,
}

pub(super) struct Package {
    entries: Vec<(PathBuf, StagedFile)>,
    launcher: Option<StagedFile>,
    neovi: bool,
    staging_root: Option<PathBuf>,
    // Declared last so every staged file handle closes before removing the directory.
    _staging: tempfile::TempDir,
}

#[cfg(test)]
impl Package {
    pub(super) fn launcher_bytes(&self) -> Result<Option<Vec<u8>>> {
        self.launcher
            .as_ref()
            .map(|launcher| fs::read(launcher.file.path()).map_err(Into::into))
            .transpose()
    }
}

#[cfg(test)]
pub(super) fn unpack(archive_file: File, rollback: Option<&str>) -> Result<Package> {
    unpack_in(archive_file, rollback, None)
}

pub(super) fn unpack_in(
    archive_file: File,
    rollback: Option<&str>,
    staging_root: Option<&Path>,
) -> Result<Package> {
    let (staging, recorded_root) = match staging_root {
        Some(root) => match tempfile::Builder::new()
            .prefix(".neovi-unpack-")
            .tempdir_in(root)
        {
            Ok(dir) => (dir, Some(root.to_owned())),
            Err(_) => (
                tempfile::Builder::new()
                    .prefix(".neovi-unpack-")
                    .tempdir()
                    .context("Creating update staging directory")?,
                None,
            ),
        },
        None => (
            tempfile::Builder::new()
                .prefix(".neovi-unpack-")
                .tempdir()
                .context("Creating update staging directory")?,
            None,
        ),
    };
    let mut archive = ZipArchive::new(archive_file).context("Opening downloaded ZIP archive")?;
    let mut entries: Vec<(PathBuf, StagedFile)> = Vec::new();
    let mut launcher_file: Option<StagedFile> = None;
    let mut installed_neovi_exe = false;

    let mut paths = std::collections::HashSet::new();
    let mut remaining = MAX_RELEASE_ZIP;
    let mut buf = vec![0u8; 64 * 1024];
    for i in 0..archive.len() {
        let mut member = archive.by_index(i).context("Reading ZIP entry")?;
        if member.is_dir() {
            continue;
        }
        let Some(rel) = allowed_release_entry(member.name()) else {
            continue;
        };
        ensure!(
            paths.insert(rel.to_string_lossy().to_ascii_lowercase()),
            "Duplicate release entry {}",
            rel.display()
        );
        let member_limit = MAX_RELEASE_MEMBER.min(remaining);
        let declared_size = member.size();
        ensure!(
            declared_size <= member_limit,
            "Archive member {} exceeds size limit",
            rel.display()
        );
        let mut file = NamedTempFile::new_in(staging.path())
            .with_context(|| format!("Staging {}", rel.display()))?;
        let mut hasher = Sha256::new();
        let mut written = 0u64;
        let mut limited = member.by_ref().take(member_limit + 1);
        loop {
            let n = limited
                .read(&mut buf)
                .with_context(|| format!("Extracting {}", rel.display()))?;
            if n == 0 {
                break;
            }
            written += n as u64;
            ensure!(
                written <= member_limit,
                "Archive member {} exceeded size limit",
                rel.display()
            );
            hasher.update(&buf[..n]);
            file.write_all(&buf[..n])
                .with_context(|| format!("Writing {}", rel.display()))?;
        }
        ensure!(
            written == declared_size,
            "Archive member {} exceeded size limit",
            rel.display()
        );
        let is_critical_exe = rel == Path::new("neovi.exe")
            || rel == Path::new("larp.exe")
            || rel == Path::new("neovi-launcher.exe");
        let sync_res = if is_critical_exe {
            file.flush().and_then(|()| file.as_file().sync_all())
        } else {
            file.flush()
        };
        sync_res.with_context(|| format!("Syncing {}", rel.display()))?;
        let sha256: [u8; 32] = hasher.finalize().into();
        let staged = StagedFile {
            file,
            stamp: FileStamp {
                len: written,
                sha256,
            },
        };
        remaining -= written;
        if rel == Path::new("neovi.exe")
            || rel == Path::new("larp.exe")
            || rel == Path::new("neovi-launcher.exe")
        {
            ensure!(
                written > 0,
                "Empty executable in update: {}",
                rel.display()
            );
        }
        if rel == Path::new("neovi-launcher.exe") {
            launcher_file = Some(staged);
        } else {
            if rel == Path::new("neovi.exe") {
                installed_neovi_exe = true;
            }
            entries.push((rel, staged));
        }
    }

    ensure!(
        installed_neovi_exe || entries.iter().any(|(path, _)| path == Path::new("larp.exe")),
        "Downloaded release archive is missing the core executable"
    );
    ensure!(
        !installed_neovi_exe || launcher_file.is_some(),
        "Downloaded NeoVI release is missing neovi-launcher.exe"
    );

    // Replace neovi.exe first so if an external game process holds a lock we abort cleanly
    // before touching shader-replace/ or the launcher executable.
    let core = if installed_neovi_exe {
        "neovi.exe"
    } else {
        "larp.exe"
    };
    entries.sort_by_key(|(rel, _)| rel != Path::new(core));

    if let Some(tag) = rollback {
        ensure!(
            installed_neovi_exe && !paths.contains("larp.exe") && !paths.contains("vodka.exe"),
            "This release predates paired NeoVI builds"
        );
        let launcher = launcher_file
            .as_ref()
            .context("Rollback requires a launcher")?;
        let core_reader = entries[0]
            .1
            .file
            .reopen()
            .context("Reopening staged core executable")?;
        let launcher_reader = launcher
            .file
            .reopen()
            .context("Reopening staged launcher executable")?;
        history::verify_pair_readers(tag, core_reader, launcher_reader)?;
    }
    Ok(Package {
        entries,
        launcher: launcher_file,
        neovi: installed_neovi_exe,
        staging_root: recorded_root,
        _staging: staging,
    })
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../crates/larp-gpu/src/retired_shaders.rs"
));

fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.is_symlink()
}

fn metadata(path: &Path) -> Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(m) => {
            ensure!(
                !linked(&m),
                "Refusing to replace a linked path: {}",
                path.display()
            );
            Ok(Some(m))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

struct Change {
    dest: PathBuf,
    original: Option<PathBuf>,
    // Expected size and SHA-256 of the bytes we installed. None until persist_noclobber succeeds.
    published: Option<FileStamp>,
}

impl Change {
    fn undo(&self) -> Result<()> {
        let restore = || -> Result<()> {
            if let Some(original) = &self.original {
                move_to_vacant(original, &self.dest)?;
            }
            Ok(())
        };
        let Some(expected) = self.published else {
            return restore();
        };
        let Some(meta) = metadata(&self.dest)? else {
            return restore();
        };
        ensure!(
            meta.is_file(),
            "Installed file was replaced with a directory"
        );

        // Move first so a replacement arriving after the comparison cannot be
        // overwritten or removed. Only discard bytes this update installed.
        let parent = self.dest.parent().context("Missing update directory")?;
        let holding = tempfile::Builder::new()
            .prefix(".neovi-undo-")
            .tempdir_in(parent)?;
        let path = holding.path().join("installed");
        move_to_vacant(&self.dest, &path)?;
        let result = (|| -> Result<()> {
            ensure!(
                metadata(&path)?.is_some_and(|m| m.is_file() && m.len() == expected.len),
                "Installed file changed during update"
            );
            let mut file = File::open(&path)?;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 64 * 1024];
            let mut seen = 0u64;
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                seen += n as u64;
                ensure!(seen <= expected.len, "Installed file grew during update");
                hasher.update(&buf[..n]);
            }
            let digest: [u8; 32] = hasher.finalize().into();
            ensure!(
                seen == expected.len && digest == expected.sha256,
                "Installed file changed during update"
            );
            restore()
        })();
        if let Err(error) = result {
            if let Err(back) = move_to_vacant(&path, &self.dest) {
                let _ = holding.keep();
                bail!(
                    "{error:#}. Could not put back {} ({back:#})",
                    path.display()
                );
            }
            return Err(error);
        }
        Ok(())
    }
}

// A failed install or retired shader leaves a vacant path. Never overwrite
// a file another process has put there in the meantime.
#[cfg(windows)]
fn move_to_vacant(from: &Path, to: &Path) -> Result<()> {
    use windows::{Win32::Storage::FileSystem::MoveFileW, core::HSTRING};
    // SAFETY: both paths are owned, nul-terminated strings for the entire call.
    unsafe {
        MoveFileW(
            &HSTRING::from(from.as_os_str()),
            &HSTRING::from(to.as_os_str()),
        )
    }?;
    Ok(())
}

#[cfg(not(windows))]
fn move_to_vacant(from: &Path, to: &Path) -> Result<()> {
    fs::hard_link(from, to)?;
    fs::remove_file(from)?;
    Ok(())
}

struct Journal {
    backups: tempfile::TempDir,
    changed: Vec<Change>,
    created: Vec<PathBuf>,
}

fn stage_copy(dest: &Path, src: &StagedFile) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(dest.parent().context("Missing update directory")?)
        .with_context(|| format!("Staging {}", dest.display()))?;
    let mut input = src
        .file
        .reopen()
        .with_context(|| format!("Reopening staged {}", dest.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut written = 0u64;
    loop {
        let n = input
            .read(&mut buf)
            .with_context(|| format!("Reading staged {}", dest.display()))?;
        if n == 0 {
            break;
        }
        written += n as u64;
        ensure!(
            written <= src.stamp.len,
            "Staged file grew while copying {}",
            dest.display()
        );
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])
            .with_context(|| format!("Writing {}", dest.display()))?;
    }
    let digest: [u8; 32] = hasher.finalize().into();
    ensure!(
        written == src.stamp.len && digest == src.stamp.sha256,
        "Staged file changed while copying {}",
        dest.display()
    );
    file.flush()
        .and_then(|()| file.as_file().sync_all())
        .with_context(|| format!("Writing {}", dest.display()))?;
    Ok(file)
}

#[cfg(test)]
fn stage(dest: &Path, bytes: &[u8]) -> Result<(NamedTempFile, FileStamp)> {
    let mut file = NamedTempFile::new_in(dest.parent().context("Missing update directory")?)
        .with_context(|| format!("Staging {}", dest.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .and_then(|()| file.as_file().sync_all())
        .with_context(|| format!("Writing {}", dest.display()))?;
    let sha256: [u8; 32] = Sha256::digest(bytes).into();
    Ok((
        file,
        FileStamp {
            len: bytes.len() as u64,
            sha256,
        },
    ))
}

// A failed self-restore must survive the next launcher's .old cleanup.
// Keep the image on its own volume, even for a separate portable launcher.
fn retain_launcher(original: &Path, backups: &Path) -> Result<PathBuf> {
    let parent = original.parent().context("Missing launcher directory")?;
    let separate = if Some(parent) == backups.parent() {
        None
    } else {
        Some(
            tempfile::Builder::new()
                .prefix(".neovi-restore-")
                .tempdir_in(parent)?,
        )
    };
    let folder = separate.as_ref().map_or(backups, |dir| dir.path());
    let recovery = folder.join("launcher.old");
    if move_to_vacant(original, &recovery).is_err() {
        // A scanner can hold the .old image open without sharing deletes.
        // Keep a complete copy outside the launcher's normal cleanup path.
        let mut copy = NamedTempFile::new_in(folder)?;
        std::io::copy(&mut File::open(original)?, &mut copy)?;
        copy.as_file().sync_all()?;
        copy.persist_noclobber(&recovery)?;
    }
    if let Some(dir) = separate {
        let _ = dir.keep();
    }
    Ok(recovery)
}

impl Journal {
    fn ensure_parent(&mut self, root: &Path, rel: &Path) -> Result<()> {
        let mut dir = root.to_owned();
        for part in rel.parent().context("Missing update path")?.components() {
            dir.push(part);
            if let Some(meta) = metadata(&dir)? {
                ensure!(meta.is_dir(), "Not a directory: {}", dir.display());
            } else {
                fs::create_dir(&dir)?;
                self.created.push(dir.clone());
            }
        }
        Ok(())
    }

    fn save(&mut self, dest: &Path, running: bool) -> Result<Option<PathBuf>> {
        let Some(meta) = metadata(dest)? else {
            ensure!(!running, "Running launcher has been moved");
            return Ok(None);
        };
        ensure!(meta.is_file(), "Not a regular file: {}", dest.display());
        // Windows can rename the running image on its own volume. The new
        // process cleans up this one backup after the old launcher exits.
        let backup = if running {
            let path = append_suffix(dest, ".old");
            ensure!(
                metadata(&path)?.is_none(),
                "A launcher backup already exists at {}. Close all NeoVI windows, wait for the old launcher to exit, then reopen NeoVI and retry.",
                path.display()
            );
            path
        } else {
            self.backups.path().join(self.changed.len().to_string())
        };
        move_to_vacant(dest, &backup).with_context(|| format!("Backing up {}", dest.display()))?;
        Ok(Some(backup))
    }

    fn replace(
        &mut self,
        dest: &Path,
        staging: NamedTempFile,
        stamp: FileStamp,
        running: bool,
    ) -> Result<()> {
        let original = self.save(dest, running)?;
        let installed = staging.persist_noclobber(dest);
        self.changed.push(Change {
            dest: dest.to_owned(),
            original,
            published: installed.is_ok().then_some(stamp),
        });
        installed.map_err(|e| anyhow!("Installing {}: {}", dest.display(), e.error))?;
        Ok(())
    }

    fn retire(&mut self, dest: &Path) -> Result<()> {
        if let Some(original) = self.save(dest, false)? {
            self.changed.push(Change {
                dest: dest.to_owned(),
                original: Some(original),
                published: None,
            });
        }
        Ok(())
    }

    fn restore(self, cause: anyhow::Error) -> anyhow::Error {
        let mut failures = Vec::new();
        for change in self.changed.into_iter().rev() {
            if let Err(error) = change.undo() {
                let dest = &change.dest;
                let original = match &change.original {
                    Some(path) if *path == append_suffix(dest, ".old") => {
                        match retain_launcher(path, self.backups.path()) {
                            Ok(retained) => retained.display().to_string(),
                            Err(err) => format!(
                                "Could not protect {} from startup cleanup ({err:#}). Copy it before reopening {}",
                                path.display(),
                                dest.display()
                            ),
                        }
                    }
                    Some(path) => path.display().to_string(),
                    None => "new file".to_owned(),
                };
                failures.push(format!("{original} -> {}: {error:#}", dest.display()));
            }
        }
        for dir in self.created.into_iter().rev() {
            let _ = fs::remove_dir(dir); // never remove user content
        }
        if failures.is_empty() {
            return cause;
        }
        anyhow!(
            "{cause:#}. Could not restore all files: {}. Backups retained in {}",
            failures.join(", "),
            self.backups.keep().display()
        )
    }

    fn retire_shaders(
        &mut self,
        root: &Path,
        incoming: &std::collections::HashSet<String>,
    ) -> Result<()> {
        let existing = root.join("shader-replace");
        if incoming.is_empty() || metadata(&existing)?.is_none() {
            return Ok(());
        }
        let mut obsolete = Vec::new();
        for file in fs::read_dir(&existing)? {
            let file = file?;
            let name = file.file_name().to_string_lossy().to_ascii_lowercase();
            if !incoming.contains(&name)
                && crate::pcsetup::release_shader_name(&name)
                && (crate::pcsetup::SHIPPED_SHADERS
                    .binary_search(&name.as_str())
                    .is_ok()
                    || name
                        .rsplit_once('.')
                        .is_some_and(|(stem, _)| RETIRED.contains(&stem)))
            {
                obsolete.push(file.path());
            }
        }
        for path in obsolete {
            self.retire(&path)?;
        }
        Ok(())
    }
}

// Older packages may install vodka.exe or neovi.exe. With a custom runner name they
// would leave the configured runtime unchanged and downgrade only the launcher.
// Read the saved path without Config::load, which may migrate and rewrite it.
pub(super) fn rollback_root(base: &Path, current: &Path, selected: &Path) -> Result<PathBuf> {
    let core = if selected.as_os_str().is_empty() {
        current.with_file_name("neovi.exe")
    } else {
        selected.to_owned()
    };
    ensure!(
        core.file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("neovi.exe")),
        "Select the NeoVI executable (neovi.exe)"
    );
    crate::config::validate_path("larpExe", &core)?;
    let file = base.join("launcher-config.json");
    let saved = if file.try_exists()? {
        let bytes = fs::read(&file)?;
        // Earlier launchers read the raw JSON. A BOM makes them fall back
        // to first-run paths, potentially selecting the wrong game saves.
        ensure!(
            !bytes.starts_with(b"\xef\xbb\xbf"),
            "Older launchers cannot read this configuration. Change and save a launcher setting, reopen NeoVI, then retry the rollback."
        );
        let cfg: Config = serde_json::from_slice(&bytes)
            .with_context(|| format!("Reading {}", file.display()))?;
        cfg.paths.larp_exe
    } else {
        PathBuf::new()
    };
    // With no saved path only the adjacent runner is implied. In particular,
    // losing a previously verified external selection must cancel the install.
    let expected = if saved.as_os_str().is_empty() {
        current.with_file_name("neovi.exe")
    } else {
        saved
    };
    ensure!(
        expected.is_absolute() && expected.canonicalize().ok() == Some(core.canonicalize()?),
        "The NeoVI path changed. Reopen the launcher before rolling back."
    );
    Ok(core.parent().context("Missing NeoVI directory")?.to_owned())
}

pub(super) fn apply(
    package: Package,
    root: &Path,
    current: Option<&Path>,
    launch: impl FnOnce(&Path) -> Result<()>,
) -> Result<bool> {
    let Package {
        entries,
        launcher,
        neovi,
        staging_root,
        _staging,
    } = package;
    let same_root = staging_root.as_deref() == Some(root);
    let mut journal = Journal {
        backups: tempfile::Builder::new()
            .prefix(".neovi-restore-")
            .tempdir_in(root)?,
        changed: Vec::new(),
        created: Vec::new(),
    };
    let result = (|| -> Result<()> {
        let incoming_shaders: std::collections::HashSet<String> = entries
            .iter()
            .filter(|(path, _)| path.parent() == Some(Path::new("shader-replace")))
            .filter_map(|(path, _)| path.file_name()?.to_str().map(str::to_ascii_lowercase))
            .collect();
        // Finish every fallible write (including a separate launcher volume)
        // before moving any original. Only the renames need rolling back.
        let mut staged = Vec::with_capacity(entries.len());
        for (rel, entry) in entries {
            journal.ensure_parent(root, &rel)?;
            let dest = root.join(rel);
            let file = if same_root {
                entry.file
            } else {
                stage_copy(&dest, &entry)?
            };
            staged.push((file, dest, entry.stamp));
        }
        let canonical = root.join("neovi-launcher.exe");
        let mut launchers = Vec::new();
        let mut target = current;
        if let (Some(current), Some(launcher)) = (current, launcher) {
            let stamp = launcher.stamp;
            if canonical != current
                && fs::canonicalize(&canonical).ok() != Some(fs::canonicalize(current)?)
            {
                let curr_file = stage_copy(current, &launcher)?;
                let canon_file = if same_root {
                    launcher.file
                } else {
                    stage_copy(&canonical, &launcher)?
                };
                launchers.push((canon_file, canonical.as_path(), stamp, false));
                launchers.push((curr_file, current, stamp, true));
            } else {
                let curr_file = if same_root && canonical == current {
                    launcher.file
                } else {
                    stage_copy(current, &launcher)?
                };
                launchers.push((curr_file, current, stamp, true));
            }
            target = Some(&canonical);
        }

        for (file, dest, stamp) in staged {
            journal.replace(&dest, file, stamp, false)?;
        }
        journal.retire_shaders(root, &incoming_shaders)?;
        for (file, dest, stamp, running) in launchers {
            journal.replace(dest, file, stamp, running)?;
        }
        if let Some(target) = target {
            launch(target)?;
        }
        Ok(())
    })();
    if let Err(error) = result {
        return Err(journal.restore(error));
    }
    Ok(neovi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn staged_from_bytes(dir: &Path, bytes: &[u8]) -> StagedFile {
        let mut file = NamedTempFile::new_in(dir).unwrap();
        file.write_all(bytes).unwrap();
        file.flush().unwrap();
        let sha256: [u8; 32] = Sha256::digest(bytes).into();
        StagedFile {
            file,
            stamp: FileStamp {
                len: bytes.len() as u64,
                sha256,
            },
        }
    }

    fn package() -> Package {
        let staging = tempfile::tempdir().unwrap();
        let dir = staging.path();
        Package {
            entries: vec![
                ("neovi.exe".into(), staged_from_bytes(dir, b"new core")),
                (
                    "scripts/get-runtimes.ps1".into(),
                    staged_from_bytes(dir, b"new script"),
                ),
                (
                    "shader-replace/0123456789abcdef.pixel.dxil".into(),
                    staged_from_bytes(dir, b"new shader"),
                ),
            ],
            launcher: Some(staged_from_bytes(dir, b"new launcher")),
            neovi: true,
            staging_root: None,
            _staging: staging,
        }
    }

    #[test]
    fn rollback_targets_the_configured_core_without_migrating_settings() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        let current = base.join("neovi-launcher.exe");
        let sibling = base.join("neovi.exe");
        let chosen = base.join("separate/neovi.exe");
        let other = base.join("game.exe");
        fs::create_dir(base.join("separate")).unwrap();
        for path in [&sibling, &chosen, &other] {
            fs::write(path, b"fixture").unwrap();
        }
        assert_eq!(rollback_root(base, &current, Path::new("")).unwrap(), base);
        assert!(rollback_root(base, &current, &other).is_err());
        assert!(rollback_root(base, &current, Path::new("neovi.exe")).is_err());
        let file = base.join("launcher-config.json");
        let mut before = b"\xef\xbb\xbf".to_vec();
        serde_json::to_writer(
            &mut before,
            &serde_json::json!({
                "paths":{"larpExe": chosen}, "futureSetting": true
            }),
        )
        .unwrap();
        fs::write(&file, &before).unwrap();
        let err = rollback_root(base, &current, &chosen).unwrap_err();
        assert!(err.to_string().contains("reopen NeoVI"));
        assert_eq!(fs::read(&file).unwrap(), before);
        let before = &before[3..];
        fs::write(&file, before).unwrap();
        assert_eq!(
            rollback_root(base, &current, &chosen).unwrap(),
            base.join("separate")
        );
        assert!(rollback_root(base, &current, &sibling).is_err());
        assert!(rollback_root(base, &current, Path::new("")).is_err());
        assert_eq!(fs::read(&file).unwrap(), before);
        // A second validation runs after download. A deleted config or an
        // empty selection cannot authorize writes beside the previous path.
        fs::remove_file(&file).unwrap();
        for blank in [None, Some(r#"{"paths":{"larpExe":""}}"#), Some("{}")] {
            if let Some(json) = blank {
                fs::write(&file, json).unwrap();
            }
            assert!(rollback_root(base, &current, &chosen).is_err());
            assert_eq!(rollback_root(base, &current, &sibling).unwrap(), base);
            assert_eq!(rollback_root(base, &current, Path::new("")).unwrap(), base);
        }
    }

    #[test]
    fn legacy_runner_cannot_be_a_rollback() {
        let mut writer = zip::ZipWriter::new(tempfile::tempfile().unwrap());
        writer
            .start_file("larp.exe", zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"legacy").unwrap();
        assert!(unpack(writer.finish().unwrap(), Some("v0.5.0")).is_err());
    }

    #[test]
    fn paired_neovi_archive_is_accepted_as_rollback_and_rejects_vodka() {
        let core: &[u8] = b"MZ...NEOVI-BUILD-ID:123456789abc-20261212000000;";
        let mut launcher = core.to_vec();
        for c in "VS_VERSION_INFO\0\0".encode_utf16() {
            launcher.extend(c.to_le_bytes());
        }
        for word in [0xfeef04bdu32, 0x10000, 1, 0, 1, 0] {
            launcher.extend(word.to_le_bytes());
        }
        let write_zip = |include_vodka: bool| -> File {
            let mut writer = zip::ZipWriter::new(tempfile::tempfile().unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            writer.start_file("README.md", opts).unwrap();
            writer.write_all(b"notes").unwrap();
            writer.start_file("neovi-launcher.exe", opts).unwrap();
            writer.write_all(&launcher).unwrap();
            writer.start_file("neovi.exe", opts).unwrap();
            writer.write_all(core).unwrap();
            if include_vodka {
                writer.start_file("vodka.exe", opts).unwrap();
                writer.write_all(b"legacy").unwrap();
            }
            writer.finish().unwrap()
        };

        let pkg = unpack(write_zip(false), Some("v0.1.0")).unwrap();
        assert!(pkg.neovi);
        assert_eq!(pkg.launcher_bytes().unwrap().as_deref(), Some(launcher.as_slice()));
        assert_eq!(pkg.entries[0].0, Path::new("neovi.exe"));
        assert_eq!(fs::read(pkg.entries[0].1.file.path()).unwrap(), core);

        let err = unpack(write_zip(true), Some("v0.1.0")).err().unwrap();
        assert!(err.to_string().contains("predates paired NeoVI builds"));
    }

    #[cfg(windows)]
    fn deny_rename(path: &Path) -> File {
        use std::os::windows::fs::OpenOptionsExt;
        File::options().read(true).share_mode(1).open(path).unwrap()
    }

    #[cfg(windows)]
    #[test]
    fn stage_before_replacing_and_retry_after_real_windows_sharing_violations() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let current = root.join("portable.exe");
        let canonical = root.join("neovi-launcher.exe");
        let core = root.join("neovi.exe");
        let shaders = root.join("shader-replace");
        fs::write(&current, b"portable").unwrap();
        fs::write(&canonical, b"installed").unwrap();
        fs::write(&core, b"original").unwrap();
        let locked = deny_rename(&core);
        let attempt = || apply(package(), root, Some(&current), |_| panic!("stale launch"));

        // A late staging error must be reported before even attempting to move the core.
        fs::write(&shaders, b"obstruction").unwrap();
        let error = attempt().unwrap_err();
        assert!(error.to_string().contains("Not a directory"));
        assert_eq!(fs::read(&shaders).unwrap(), b"obstruction");
        fs::remove_file(&shaders).unwrap();
        assert!(attempt().unwrap_err().to_string().contains("neovi.exe"));
        assert_eq!(fs::read(&core).unwrap(), b"original");
        drop(locked);

        let locked = deny_rename(&canonical);
        for _ in 0..2 {
            let err = attempt().unwrap_err();
            assert!(err.to_string().contains("neovi-launcher.exe"));
            assert_eq!(fs::read(&core).unwrap(), b"original");
            assert_eq!(fs::read(&canonical).unwrap(), b"installed");
            assert_eq!(fs::read(&current).unwrap(), b"portable");
            assert_eq!(fs::read_dir(root).unwrap().count(), 3);
        }
        drop(locked);
        apply(package(), root, Some(&current), |target| {
            assert_eq!(target, canonical);
            assert_eq!(fs::read(target)?, b"new launcher");
            assert_eq!(fs::read(&current)?, b"new launcher");
            Ok(())
        })
        .unwrap();
        assert_eq!(fs::read(core).unwrap(), b"new core");
    }

    #[test]
    fn missing_staged_file_after_backup_restores_the_original() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("neovi.exe");
        fs::write(&dest, b"original").unwrap();
        let mut journal = Journal {
            backups: tempfile::tempdir_in(dir.path()).unwrap(),
            changed: Vec::new(),
            created: Vec::new(),
        };
        let (staged, stamp) = stage(&dest, b"new").unwrap();
        fs::rename(staged.path(), dir.path().join("moved")).unwrap();
        let err = journal.replace(&dest, staged, stamp, false).unwrap_err();
        assert!(!dest.exists());
        assert!(journal.restore(err).to_string().contains("Installing"));
        assert_eq!(fs::read(dest).unwrap(), b"original");
    }

    #[test]
    fn rollback_keeps_a_recreated_retired_file_and_the_original() {
        let root = tempfile::tempdir().unwrap();
        let dest = root.path().join("shader.dxil");
        fs::write(&dest, b"original").unwrap();
        let mut journal = Journal {
            backups: tempfile::tempdir_in(root.path()).unwrap(),
            changed: Vec::new(),
            created: Vec::new(),
        };
        let backup = journal.backups.path().join("0");
        journal.retire(&dest).unwrap();
        fs::write(&dest, b"another process").unwrap();
        let error = journal.restore(anyhow!("failed update")).to_string();
        assert_eq!(fs::read(dest).unwrap(), b"another process");
        assert_eq!(fs::read(&backup).unwrap(), b"original");
        assert!(error.contains(&backup.display().to_string()));
    }

    #[test]
    fn failed_launch_preserves_files_replaced_by_another_process() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let current = root.join("neovi-launcher.exe");
        let script = root.join("scripts/get-runtimes.ps1");
        let shader = root.join("shader-replace/0123456789abcdef.pixel.dxil");
        fs::write(&current, b"original launcher").unwrap();
        fs::create_dir_all(script.parent().unwrap()).unwrap();
        fs::write(&script, b"original script").unwrap();
        let error = apply(package(), root, Some(&current), |_| {
            fs::remove_file(&script)?;
            fs::write(&script, b"another script")?;
            fs::write(&shader, b"another shader")?;
            bail!("launch failed")
        })
        .unwrap_err();
        assert_eq!(fs::read(&script).unwrap(), b"another script");
        assert_eq!(fs::read(&shader).unwrap(), b"another shader");
        assert_eq!(fs::read(&current).unwrap(), b"original launcher");
        let recovery = fs::read_dir(root)
            .unwrap()
            .flatten()
            .find(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".neovi-restore-")
            })
            .unwrap();
        assert!(
            error
                .to_string()
                .contains(&recovery.path().display().to_string())
        );
        assert!(
            fs::read_dir(recovery.path())
                .unwrap()
                .flatten()
                .any(|entry| fs::read(entry.path()).unwrap() == b"original script")
        );
    }

    #[test]
    fn rollback_accepts_an_already_removed_new_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let current = root.join("neovi-launcher.exe");
        fs::write(&current, b"old").unwrap();
        let err = apply(package(), root, Some(&current), |_| {
            fs::remove_file(root.join("neovi.exe"))?;
            bail!("launch failed")
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "launch failed");
        assert_eq!(fs::read(current).unwrap(), b"old");
        assert_eq!(fs::read_dir(root).unwrap().count(), 1);
    }

    #[cfg(windows)]
    #[test]
    fn blocked_restore_keeps_originals_even_after_launcher_cleanup() {
        for separate in [false, true] {
            check_blocked_restore(separate, false);
            check_blocked_restore(separate, true);
        }
    }

    #[cfg(windows)]
    fn check_blocked_restore(separate: bool, lock_original: bool) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let core = root.join("neovi.exe");
        let portable = tempfile::tempdir().unwrap();
        let launcher_dir = if separate { portable.path() } else { root };
        let current = launcher_dir.join("neovi-launcher.exe");
        let previous = b"MZ...NEOVI-BUILD-ID:123456789abc-20261212000000;launcher-config.json";
        fs::write(&current, previous).unwrap();
        fs::write(&core, b"original").unwrap();
        let mut locks = None;
        let error = apply(package(), root, Some(&current), |_| {
            let locked = if lock_original {
                append_suffix(&current, ".old")
            } else {
                current.clone()
            };
            locks = Some((deny_rename(&core), deny_rename(&locked)));
            bail!("launch failed")
        })
        .unwrap_err()
        .to_string();
        drop(locks);
        cleanup_backup(&append_suffix(&current, ".old"));
        assert!(error.contains("launch failed") && error.contains("Could not restore"));
        assert!(!root.join("scripts").exists());
        assert!(!root.join("shader-replace").exists());
        let mut originals = Vec::new();
        for entry in fs::read_dir(root)
            .unwrap()
            .chain(fs::read_dir(portable.path()).unwrap())
            .flatten()
        {
            if entry.path().is_dir() {
                for backup in fs::read_dir(entry.path()).unwrap().flatten() {
                    assert!(error.contains(&backup.path().display().to_string()));
                    originals.push(fs::read(backup.path()).unwrap());
                }
            }
        }
        assert!(originals.contains(&b"original".to_vec()));
        assert!(originals.contains(&previous.to_vec()));
    }

    #[test]
    fn failed_self_replace_or_start_restores_files_and_pruned_shaders() {
        for blocked in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let current = root.join("renamed.exe");
            let old = append_suffix(&current, ".old");
            let original = [
                "neovi.exe",
                "renamed.exe",
                "neovi-launcher.exe",
                "shader-replace/adc5c689b0552cc2.mesh.dxil",
                "mods/sample.dll",
                "cache/file",
                "data/settings.ini",
            ];
            for name in original {
                let path = root.join(name);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, name).unwrap();
            }
            if blocked {
                fs::write(&old, b"previous").unwrap();
            }
            let mut called = false;
            let error = apply(package(), root, Some(&current), |target| {
                called = true;
                assert_eq!(fs::read(target).unwrap(), b"new launcher");
                assert_eq!(fs::read(&current).unwrap(), b"new launcher");
                bail!("synthetic launch failure")
            });
            assert!(error.is_err());
            assert_eq!(called, !blocked);
            assert_eq!(old.exists(), blocked);
            if blocked {
                assert_eq!(fs::read(&old).unwrap(), b"previous");
                assert!(error.unwrap_err().to_string().contains("reopen NeoVI"));
            }
            for name in original {
                assert_eq!(fs::read(root.join(name)).unwrap(), name.as_bytes());
            }
            assert!(!root.join("scripts").exists());
            assert!(
                !root
                    .join("shader-replace/0123456789abcdef.pixel.dxil")
                    .exists()
            );
        }
    }

    #[test]
    fn successful_install_preserves_unrelated_shader_and_user_state() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let current = root.join("neovi-launcher.exe");
        fs::write(&current, b"old launcher").unwrap();
        let custom = [
            "shader-replace/1111222233334444.pixel.dxil",
            "data/settings.ini",
            "larp.exe",
            "mods/vise.dll",
            "cache/test",
            "launcher-config.json",
            "saves/slot",
        ];
        for name in custom {
            let path = root.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, name).unwrap();
        }
        apply(package(), root, Some(&current), |path| {
            assert_eq!(path, current);
            Ok(())
        })
        .unwrap();
        assert_eq!(fs::read(&current).unwrap(), b"new launcher");
        assert_eq!(
            fs::read(append_suffix(&current, ".old")).unwrap(),
            b"old launcher"
        );
        for name in custom {
            assert_eq!(fs::read(root.join(name)).unwrap(), name.as_bytes());
        }
    }

    #[test]
    #[ignore = "Pass an official release ZIP and its tag via NEOVI_TEST_RELEASE_ZIP and NEOVI_TEST_RELEASE_TAG"]
    fn verify_downloaded_history_fixture() {
        let file = File::open(std::env::var_os("NEOVI_TEST_RELEASE_ZIP").unwrap()).unwrap();
        let tag = std::env::var("NEOVI_TEST_RELEASE_TAG").unwrap();
        let package = unpack(file, Some(&tag)).unwrap();
        assert!(package.neovi && package.launcher.is_some());
        assert!(
            package
                .entries
                .iter()
                .any(|(rel, _)| rel.starts_with("shader-replace"))
        );

        // Exercise the actual replacement journal with release-sized files.
        // Keep the fixture hermetic: validate the launch target, never run it.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let current = root.join("neovi-launcher.exe");
        let core = root.join("neovi.exe");
        fs::write(&current, b"previous launcher").unwrap();
        fs::write(&core, b"previous runtime").unwrap();
        let config = root.join("launcher-config.json");
        fs::write(&config, b"preserve me").unwrap();
        apply(package, root, Some(&current), |target| {
            ensure!(target == current, "Wrong restart path");
            history::verify_pair_readers(&tag, File::open(&core)?, File::open(target)?)
        })
        .unwrap();
        assert_eq!(fs::read(&config).unwrap(), b"preserve me");
        assert_eq!(
            fs::read(append_suffix(&current, ".old")).unwrap(),
            b"previous launcher"
        );
    }
}
