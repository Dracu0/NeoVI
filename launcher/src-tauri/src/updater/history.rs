//! Release selection is repeated at install time. The UI supplies a tag, never URLs.
use super::*;
use serde::de::DeserializeOwned;

// v0.1.0 is the initial paired NeoVI release.
const FIRST_PAIRED_BUILD: &str = "0.1.0";

fn stable(tag: &str) -> Option<SemVer> {
    let version = parse_semver(tag)?;
    (tag == format!("v{}.{}.{}", version.major, version.minor, version.patch)).then_some(version)
}

fn rollback_version_below(tag: &str, current: &str) -> Result<SemVer> {
    let version = stable(tag).context("Choose a stable release tag such as v0.1.0")?;
    ensure!(
        version >= parse_semver(FIRST_PAIRED_BUILD).unwrap()
            && version < parse_semver(current).context("Invalid launcher version")?,
        "Choose an older NeoVI release from v{FIRST_PAIRED_BUILD} onward"
    );
    Ok(version)
}

fn rollback_version(tag: &str) -> Result<SemVer> {
    rollback_version_below(tag, CURRENT_VERSION)
}

pub(super) fn response_text(response: reqwest::blocking::Response, limit: u64) -> Result<String> {
    ensure!(
        allowed_update_url(response.url().as_str()),
        "Unexpected release host"
    );
    let mut text = String::new();
    response.take(limit + 1).read_to_string(&mut text)?;
    ensure!(
        text.len() as u64 <= limit,
        "Release response exceeds size limit"
    );
    Ok(text)
}

fn fetch<T: DeserializeOwned>(source: Source, suffix: &str) -> Result<T> {
    const MAX_METADATA_BYTES: u64 = 8 * 1024 * 1024;
    let client = http_client(Duration::from_secs(20))?;
    let name = source.name();
    let url = format!("{}{suffix}", source.api());
    let response = send_with_retry(400, || {
        client
            .get(&url)
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28")
    })
    .with_context(|| format!("Checking {name} for releases"))?;
    ensure!(
        response.status().is_success(),
        "{name} returned HTTP {}",
        response.status()
    );
    ensure!(
        allowed_update_url(response.url().as_str()),
        "Unexpected release host"
    );
    if let Some(len) = response.content_length() {
        ensure!(
            len <= MAX_METADATA_BYTES,
            "Release response exceeds size limit"
        );
    }
    let mut limited = response.take(MAX_METADATA_BYTES + 1);
    let value: T = serde_json::from_reader(std::io::BufReader::new(&mut limited))
        .with_context(|| format!("Parsing {name} release metadata"))?;
    ensure!(limited.limit() > 0, "Release response exceeds size limit");
    Ok(value)
}

fn info(source: Source, release: GitHubRelease, requested: Option<&str>) -> Result<UpdateInfo> {
    let tag = release.tag_name.as_str();
    ensure!(
        !release.draft && !release.prerelease && stable(tag).is_some(),
        "Expected a stable release"
    );
    if let Some(expected) = requested {
        ensure!(
            tag == expected,
            "Requested {expected}, but {} returned {tag}",
            source.name()
        );
    }
    let page = source.page();
    let release_url = format!("{page}/tag/{tag}");
    ensure!(
        release.html_url.eq_ignore_ascii_case(&release_url)
            && release.html_url.ends_with(&format!("/tag/{tag}")),
        "Unexpected release page"
    );
    let asset = |name: &str| -> Result<&GitHubAsset> {
        let mut matches = release
            .assets
            .iter()
            .filter(|a| a.name.eq_ignore_ascii_case(name));
        let file = matches
            .next()
            .with_context(|| format!("{tag} is missing {name}"))?;
        ensure!(
            matches.next().is_none() && file.name == name,
            "Ambiguous release asset {name}"
        );
        let expected_asset_url = format!("{page}/download/{tag}/{name}");
        ensure!(
            file.browser_download_url
                .eq_ignore_ascii_case(&expected_asset_url)
                && file
                    .browser_download_url
                    .ends_with(&format!("/download/{tag}/{name}")),
            "Unexpected {name} URL for {tag}"
        );
        Ok(file)
    };
    let zip = asset(ASSET_NAME)?;
    let sums = asset(CHECKSUMS_NAME)?;
    ensure!(
        (1..=MAX_RELEASE_ZIP).contains(&zip.size) && (1..=65536).contains(&sums.size),
        "Invalid release asset size"
    );
    let latest_version = tag[1..].to_owned();
    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_owned(),
        update_available: is_newer(CURRENT_VERSION, &latest_version),
        latest_version,
        release_name: release
            .name
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| tag.to_owned()),
        release_url,
        notes: release.body.unwrap_or_default(),
        asset_url: Some(zip.browser_download_url.clone()),
        asset_size: Some(zip.size),
        checksums_url: Some(sums.browser_download_url.clone()),
        source: source.name().to_owned(),
    })
}

pub(super) fn release(source: Source, tag: Option<&str>) -> Result<UpdateInfo> {
    let suffix = match tag {
        Some(tag) => {
            ensure!(stable(tag).is_some(), "Invalid release tag");
            format!("/tags/{tag}")
        }
        None => "/latest".to_owned(),
    };
    info(source, fetch(source, &suffix)?, tag)
}

pub(super) fn rollback(tag: &str) -> Result<UpdateInfo> {
    rollback_version(tag)?;
    release(Source::GitHub, Some(tag))
        .map_err(|github| anyhow!("Could not verify {tag}. GitHub: {github:#}"))
}

fn eligible_for(source: Source, releases: Vec<GitHubRelease>, current: &str) -> Vec<UpdateInfo> {
    const MAX_HISTORY_NOTES: usize = 4096;
    let mut versions = std::collections::BTreeMap::new();
    for release in releases {
        if let Ok(version) = rollback_version_below(&release.tag_name, current)
            && let Ok(mut info) = info(source, release, None)
        {
            if info.notes.len() > MAX_HISTORY_NOTES {
                let mut end = MAX_HISTORY_NOTES;
                while end > 0 && !info.notes.is_char_boundary(end) {
                    end -= 1;
                }
                info.notes.truncate(end);
            }
            versions.entry(version).or_insert(info);
        }
    }
    versions.into_values().rev().collect()
}

fn eligible(source: Source, releases: Vec<GitHubRelease>) -> Vec<UpdateInfo> {
    eligible_for(source, releases, CURRENT_VERSION)
}

fn list(source: Source) -> Result<Vec<UpdateInfo>> {
    let suffix = "?per_page=100";
    let summaries: Vec<GitHubReleaseSummary> = fetch(source, suffix)?;
    Ok(eligible(
        source,
        summaries.into_iter().map(Into::into).collect(),
    ))
}

pub fn previous_releases() -> Result<Vec<UpdateInfo>> {
    list(Source::GitHub)
        .map_err(|github| anyhow!("Could not list releases. GitHub: {github:#}"))
}

fn valid_build_id(id: &[u8]) -> bool {
    id.len() == 28
        && id[..12].iter().all(u8::is_ascii_hexdigit)
        && id[12] == b'-'
        && id[13..27].iter().all(u8::is_ascii_digit)
        && id[27] == b';'
}

fn find_byte(haystack: &[u8], needle: u8, start: usize) -> Option<usize> {
    let mut i = start;
    let len = haystack.len();
    let splat = u64::from(needle) * 0x0101_0101_0101_0101u64;
    while i + 8 <= len {
        let word = u64::from_ne_bytes(haystack[i..i + 8].try_into().unwrap());
        let x = word ^ splat;
        let hit = x.wrapping_sub(0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
        if hit != 0 {
            let offset = if cfg!(target_endian = "little") {
                (hit.trailing_zeros() / 8) as usize
            } else {
                (hit.leading_zeros() / 8) as usize
            };
            return Some(i + offset);
        }
        i += 8;
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

// The checksum authenticates the ZIP against the release metadata. Stream the
// actual payload in 64 KiB chunks with overlap carry to catch mislabelled or
// mixed release artifacts without buffering entire executables in RAM.
fn scan_exe(mut reader: impl Read, extra: Option<&[u8]>) -> Result<([u8; 28], bool)> {
    const PREFIX: &[u8] = b"NEOVI-BUILD-ID:";
    const STAMP_LEN: usize = PREFIX.len() + 28;
    let extra_len = extra.map_or(0, <[u8]>::len);
    let carry_max = STAMP_LEN.max(extra_len).saturating_sub(1);
    let mut buf = vec![0u8; 64 * 1024];
    let mut carry = 0usize;
    let mut checked_mz = false;
    let mut found: Option<[u8; 28]> = None;
    let mut found_extra = extra.is_none();
    loop {
        let n = reader.read(&mut buf[carry..])?;
        if n == 0 {
            break;
        }
        let end = carry + n;
        if !checked_mz {
            if end >= 2 {
                ensure!(&buf[..2] == b"MZ", "Not a NeoVI executable");
                checked_mz = true;
            } else {
                carry = end;
                continue;
            }
        }
        if end >= STAMP_LEN {
            let limit = end - STAMP_LEN + 1;
            let mut i = 0usize;
            while let Some(hit) = find_byte(&buf[..limit], b'N', i) {
                if buf[hit..].starts_with(PREFIX) {
                    let id = &buf[hit + PREFIX.len()..hit + STAMP_LEN];
                    if valid_build_id(id) {
                        let id: [u8; 28] = id.try_into().unwrap();
                        ensure!(
                            found.is_none_or(|prev| prev == id),
                            "Conflicting NeoVI build IDs"
                        );
                        found = Some(id);
                        i = hit + STAMP_LEN;
                        continue;
                    }
                }
                i = hit + 1;
            }
        }
        if !found_extra
            && let Some(needle) = extra
            && !needle.is_empty()
            && end >= needle.len()
        {
            let first = needle[0];
            let limit = end - needle.len() + 1;
            let mut pos = 0usize;
            while let Some(hit) = find_byte(&buf[..limit], first, pos) {
                if buf[hit..].starts_with(needle) {
                    found_extra = true;
                    break;
                }
                pos = hit + 1;
            }
        }
        carry = end.min(carry_max);
        buf.copy_within(end - carry..end, 0);
    }
    ensure!(checked_mz, "Not a NeoVI executable");
    let stamp = found.context("Missing NeoVI build ID")?;
    Ok((stamp, found_extra))
}

type BuildIdCacheKey = (PathBuf, u64, Option<std::time::SystemTime>);
type BuildIdCache = std::collections::HashMap<BuildIdCacheKey, Option<String>>;

/// Streams a PE executable to read its single `NEOVI-BUILD-ID:<id>;` stamp
/// without buffering the entire binary in memory, caching by `(canonical_path, len, mtime)`.
pub(crate) fn file_build_id(path: &std::path::Path) -> Option<String> {
    use std::sync::{Mutex, OnceLock};
    const MAX_CACHE_ENTRIES: usize = 64;
    static CACHE: OnceLock<Mutex<BuildIdCache>> = OnceLock::new();

    let file = std::fs::File::open(path).ok()?;
    let cache_key = file.metadata().ok().and_then(|meta| {
        let canonical = path.canonicalize().ok()?;
        Some((canonical, meta.len(), meta.modified().ok()))
    });
    if let Some(ref key) = cache_key
        && let Some(cached) = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    {
        return cached;
    }
    let result = scan_exe(file, None)
        .ok()
        .and_then(|(stamp, _)| std::str::from_utf8(&stamp[..27]).ok().map(str::to_owned));
    if let Some(key) = cache_key {
        let mut cache = CACHE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cache.len() >= MAX_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(key, result.clone());
    }
    result
}

pub(crate) fn is_release_build_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() == 27
        && bytes[..12].iter().all(u8::is_ascii_hexdigit)
        && bytes[12] == b'-'
        && bytes[13..27].iter().all(u8::is_ascii_digit)
}

// A suffix alone does not prove this is a self-update artifact. The runner
// also carries a build ID, so require the launcher's config filename as well.
pub(super) fn launcher_backup(path: &Path) -> bool {
    const CONFIG: &[u8] = b"launcher-config.json";
    let Ok(file) = File::open(path) else {
        return false;
    };
    scan_exe(file, Some(CONFIG)).is_ok_and(|(_, has_config)| has_config)
}

pub(super) fn verify_pair_readers(
    tag: &str,
    core: impl Read,
    launcher: impl Read,
) -> Result<()> {
    verify_pair_for(tag, CURRENT_VERSION, core, launcher)
}

fn verify_pair_for(
    tag: &str,
    current: &str,
    core: impl Read,
    launcher: impl Read,
) -> Result<()> {
    let version = rollback_version_below(tag, current)?;
    let (core_stamp, _) = scan_exe(core, None)?;
    // Tauri writes both file and product versions in VS_FIXEDFILEINFO.
    // Include its resource key and padding to avoid matching a stray DWORD.
    let ms =
        u32::from(u16::try_from(version.major)?) << 16 | u32::from(u16::try_from(version.minor)?);
    let ls = u32::from(u16::try_from(version.patch)?) << 16;
    const KEY: &[u8] = b"V\0S\0_\0V\0E\0R\0S\0I\0O\0N\0_\0I\0N\0F\0O\0\0\0\0\0";
    let mut needle = Vec::with_capacity(KEY.len() + 24);
    needle.extend_from_slice(KEY);
    for word in [0xfeef04bd_u32, 0x10000, ms, ls, ms, ls] {
        needle.extend_from_slice(&word.to_le_bytes());
    }
    let (launcher_stamp, has_version) = scan_exe(launcher, Some(&needle))?;
    ensure!(
        core_stamp == launcher_stamp,
        "Launcher and runner builds do not match"
    );
    ensure!(
        has_version,
        "Downloaded launcher does not report version {tag}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(source: Source, tag: &str) -> GitHubRelease {
        GitHubRelease {
            tag_name: tag.into(),
            name: None,
            body: None,
            html_url: format!("{}/tag/{tag}", source.page()),
            draft: false,
            prerelease: false,
            assets: [ASSET_NAME, CHECKSUMS_NAME]
                .map(|name| GitHubAsset {
                    name: name.into(),
                    size: 42,
                    browser_download_url: format!("{}/download/{tag}/{name}", source.page()),
                })
                .into(),
        }
    }

    #[test]
    fn accepts_only_canonical_paired_older_versions() {
        for tag in [
            "0.2.0",
            "v0.2",
            "v00.2.0",
            "V0.2.0",
            "v0.2.0 ",
            "v0.2.0/../",
            "v0.2.0+local",
            "v0.2.1-beta",
            "v0.0.9",
            "v999.0.0",
            "v0.6.0",
        ] {
            assert!(rollback_version_below(tag, "0.6.0").is_err(), "{tag}");
        }
        assert!(rollback_version_below("v0.1.0", "0.6.0").is_ok());
        assert!(rollback_version(&format!("v{CURRENT_VERSION}")).is_err());
    }

    #[test]
    fn history_excludes_incomplete_drafts_and_duplicates_and_sorts_numerically() {
        let source = Source::GitHub;
        let mut input: Vec<_> = [
            "v0.1.0", "v0.5.0", "v0.1.0", "v0.0.9", "v0.5.1", "v0.5.2", "v0.5.3", "v0.5.4",
        ]
        .map(|tag| fixture(source, tag))
        .into();
        input[0].body = Some("Full release notes".into());
        input[4].draft = true;
        input[5].prerelease = true;
        input[6].assets.pop();
        input[7].assets.remove(0);
        let listed = eligible_for(source, input, "0.6.0");
        assert_eq!(listed[0].notes, "");
        assert_eq!(listed[1].notes, "Full release notes");
        assert_eq!(
            listed
                .into_iter()
                .map(|i| i.latest_version)
                .collect::<Vec<_>>(),
            ["0.5.0", "0.1.0"]
        );
    }

    #[test]
    fn github_must_match_requested_tag_and_all_urls() {
        let source = Source::GitHub;
        let tag = "v0.2.0";
        assert!(info(source, fixture(source, tag), Some(tag)).is_ok());
        assert!(info(source, fixture(source, tag), Some("v0.2.1")).is_err());
        let mut bad = fixture(source, tag);
        bad.assets[1].browser_download_url = "https://evil.example.com/SHA256SUMS.txt".into();
        assert!(info(source, bad, Some(tag)).is_err());
        let mut dup = fixture(source, tag);
        dup.assets.push(fixture(source, tag).assets.remove(0));
        assert!(info(source, dup, Some(tag)).is_err());
        // GitHub repo owner/name path segments are case-insensitive while tags & assets stay exact.
        let mut cased = fixture(source, tag);
        cased.html_url = cased.html_url.replace("Dracu0/NeoVI", "dracu0/neovi");
        for asset in &mut cased.assets {
            asset.browser_download_url = asset.browser_download_url.replace("Dracu0/NeoVI", "dracu0/neovi");
        }
        assert!(info(source, cased, Some(tag)).is_ok());
    }

    #[test]
    fn launcher_must_match_tag_and_core_stamp() {
        let core = b"MZ...NEOVI-BUILD-ID:123456789abc-20261212000000;";
        let mut exe = core.to_vec();
        for c in "VS_VERSION_INFO\0\0".encode_utf16() {
            exe.extend(c.to_le_bytes());
        }
        for word in [0xfeef04bdu32, 0x10000, 5, 0, 5, 0] {
            exe.extend(word.to_le_bytes());
        }
        verify_pair_for("v0.5.0", "0.6.0", core.as_slice(), exe.as_slice()).unwrap();
        assert!(verify_pair_for("v0.5.1", "0.6.0", core.as_slice(), exe.as_slice()).is_err());
        exe[20] = b'f';
        assert!(verify_pair_for("v0.5.0", "0.6.0", core.as_slice(), exe.as_slice()).is_err());
        assert!(scan_exe(b"MZ...NEOVI-BUILD-ID:dev;".as_slice(), None).is_err());
    }

    #[test]
    fn launcher_backup_streams_markers_across_chunk_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neovi-launcher.exe.old");
        let mut bytes = vec![0u8; 64 * 1024 - 10];
        bytes[..2].copy_from_slice(b"MZ");
        bytes.extend_from_slice(b"NEOVI-BUILD-ID:e60fe511e791-20261214232847;");
        bytes.resize(bytes.len() + 64 * 1024 - 10, 0);
        bytes.extend_from_slice(b"launcher-config.json");
        fs::write(&path, &bytes).unwrap();
        assert!(launcher_backup(&path));
    }

    #[test]
    fn file_build_id_streams_across_chunk_boundaries_and_rejects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let split = dir.path().join("split.exe");
        let mut bytes = vec![0u8; 64 * 1024 - 10];
        bytes[..2].copy_from_slice(b"MZ");
        bytes.extend_from_slice(b"NEOVI-BUILD-ID:e60fe511e791-20261214232847;");
        fs::write(&split, &bytes).unwrap();
        assert_eq!(
            file_build_id(&split).as_deref(),
            Some("e60fe511e791-20261214232847")
        );

        let conflict = dir.path().join("conflict.exe");
        let mut dup = bytes;
        dup.extend_from_slice(b"NEOVI-BUILD-ID:ab30097b3b03-20261214220658;");
        fs::write(&conflict, &dup).unwrap();
        assert_eq!(file_build_id(&conflict), None);

        let dev = dir.path().join("dev.exe");
        fs::write(&dev, b"MZ...NEOVI-BUILD-ID:dev;").unwrap();
        assert_eq!(file_build_id(&dev), None);
    }

    #[test]
    fn missing_or_null_title_and_notes_use_the_release_tag() {
        for nullable in [false, true] {
            let mut json = serde_json::json!({
                "tag_name":"v0.2.0", "draft":false, "prerelease":false,
                "html_url":"https://github.com/Dracu0/NeoVI/releases/tag/v0.2.0"
            });
            if nullable {
                json["name"] = serde_json::Value::Null;
                json["body"] = serde_json::Value::Null;
            }
            let mut release: GitHubRelease = serde_json::from_value(json).unwrap();
            release.assets = fixture(Source::GitHub, "v0.2.0").assets;
            let result = info(Source::GitHub, release, None).unwrap();
            assert_eq!(result.release_name, "v0.2.0");
            assert_eq!(result.notes, "");
        }
    }

    #[test]
    #[ignore = "Live read-only request to GitHub releases"]
    fn official_history_tags_are_usable() {
        let history = list(Source::GitHub).unwrap();
        let first = history.first().expect("no eligible versions");
        let tag = format!("v{}", first.latest_version);
        let exact = release(Source::GitHub, Some(&tag)).unwrap();
        assert_eq!(first.asset_url, exact.asset_url);
        assert_eq!(first.checksums_url, exact.checksums_url);
        assert_eq!(first.asset_size, exact.asset_size);
        println!("GitHub: {} releases through {tag}", history.len());
    }
}
