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
    let client = http_client(Duration::from_secs(20))?;
    let request = client
        .get(format!("{}{suffix}", source.api()))
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28");
    let name = source.name();
    let response = request
        .send()
        .with_context(|| format!("Checking {name} for releases"))?;
    ensure!(
        response.status().is_success(),
        "{name} returned HTTP {}",
        response.status()
    );
    serde_json::from_str(&response_text(response, 8 * 1024 * 1024)?)
        .with_context(|| format!("Parsing {name} release metadata"))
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
    let mut versions = std::collections::BTreeMap::new();
    for release in releases {
        if let Ok(version) = rollback_version_below(&release.tag_name, current)
            && let Ok(info) = info(source, release, None)
        {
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
    Ok(eligible(source, fetch(source, suffix)?))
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

// The checksum authenticates the ZIP against the release metadata. Check the
// actual payload as well to catch mislabelled or mixed release artifacts.
fn build_stamp(exe: &[u8]) -> Result<&[u8]> {
    ensure!(exe.starts_with(b"MZ"), "Not a NeoVI executable");
    let mut stamp = None;
    for (offset, _) in exe.iter().enumerate().filter(|(_, b)| **b == b'N') {
        let Some(id) = exe[offset..]
            .strip_prefix(b"NEOVI-BUILD-ID:")
            .and_then(|tail| tail.get(..28))
        else {
            continue;
        };
        if valid_build_id(id) {
            ensure!(
                stamp.is_none_or(|prev| prev == id),
                "Conflicting NeoVI build IDs"
            );
            stamp = Some(id);
        }
    }
    stamp.context("Missing NeoVI build ID")
}

/// Streams a PE executable to read its single `NEOVI-BUILD-ID:<id>;` stamp
/// without buffering the entire binary in memory.
pub(crate) fn file_build_id(path: &std::path::Path) -> Option<String> {
    use std::io::Read;
    const PREFIX: &[u8] = b"NEOVI-BUILD-ID:";
    const STAMP_LEN: usize = PREFIX.len() + 28;
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut carry = 0usize;
    let mut checked_mz = false;
    let mut found: Option<[u8; 27]> = None;
    loop {
        let n = file.read(&mut buf[carry..]).ok()?;
        if n == 0 {
            break;
        }
        let end = carry + n;
        if !checked_mz {
            if end < 2 || &buf[..2] != b"MZ" {
                return None;
            }
            checked_mz = true;
        }
        let mut i = 0usize;
        while i + STAMP_LEN <= end {
            if buf[i] == b'N' && buf[i..].starts_with(PREFIX) {
                let id = &buf[i + PREFIX.len()..i + STAMP_LEN];
                if valid_build_id(id) {
                    let body: [u8; 27] = id[..27].try_into().ok()?;
                    if found.is_some_and(|prev| prev != body) {
                        return None;
                    }
                    found = Some(body);
                    i += STAMP_LEN;
                    continue;
                }
            }
            i += 1;
        }
        carry = end.min(STAMP_LEN - 1);
        buf.copy_within(end - carry..end, 0);
    }
    found.and_then(|bytes| std::str::from_utf8(&bytes).ok().map(str::to_owned))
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
pub(super) fn launcher_backup(bytes: &[u8]) -> bool {
    const CONFIG: &[u8] = b"launcher-config.json";
    build_stamp(bytes).is_ok() && bytes.windows(CONFIG.len()).any(|word| word == CONFIG)
}

pub(super) fn verify_pair(tag: &str, core: &[u8], launcher: &[u8]) -> Result<()> {
    verify_pair_for(tag, CURRENT_VERSION, core, launcher)
}

fn verify_pair_for(tag: &str, current: &str, core: &[u8], launcher: &[u8]) -> Result<()> {
    let version = rollback_version_below(tag, current)?;
    ensure!(
        build_stamp(core)? == build_stamp(launcher)?,
        "Launcher and runner builds do not match"
    );
    // Tauri writes both file and product versions in VS_FIXEDFILEINFO.
    // Include its resource key and padding to avoid matching a stray DWORD.
    let ms =
        u32::from(u16::try_from(version.major)?) << 16 | u32::from(u16::try_from(version.minor)?);
    let ls = u32::from(u16::try_from(version.patch)?) << 16;
    let fixed: Vec<u8> = [0xfeef04bd, 0x10000, ms, ls, ms, ls]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let key = b"V\0S\0_\0V\0E\0R\0S\0I\0O\0N\0_\0I\0N\0F\0O\0\0\0\0\0";
    ensure!(
        launcher.iter().enumerate().any(|(i, byte)| *byte == 0xbd
            && launcher[..i].ends_with(key)
            && launcher[i..].starts_with(&fixed)),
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
        input[4].draft = true;
        input[5].prerelease = true;
        input[6].assets.pop();
        input[7].assets.remove(0);
        assert_eq!(
            eligible_for(source, input, "0.6.0")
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
        verify_pair_for("v0.5.0", "0.6.0", core, &exe).unwrap();
        assert!(verify_pair_for("v0.5.1", "0.6.0", core, &exe).is_err());
        exe[20] = b'f';
        assert!(verify_pair_for("v0.5.0", "0.6.0", core, &exe).is_err());
        assert!(build_stamp(b"MZ...NEOVI-BUILD-ID:dev;").is_err());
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
