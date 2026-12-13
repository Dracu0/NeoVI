//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let rustc_ver = std::process::Command::new(rustc)
        .args(["--version", "--verbose"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=LARP_RUSTC_VERSION={rustc_ver}");
    println!("cargo:rustc-env=LARP_BUILD_CONFIG={}", build_config());
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        // Avoid MSVC 17.10+ constexpr std::mutex ABI break (0xc0000005 in MSVCP140.dll!_Mtx_lock
        // on machines with Visual C++ Redistributable < 14.40).
        .define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None)
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false);
    // The shim catches what its counts throw (`d3d12ma/shim.cpp`); without
    // `/EHsc` MSVC catches it but runs no destructor on the way, so a lock
    // taken by a guard stays taken. GCC and Clang unwind by default.
    // (LarpCity PR #5691.)
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    if build.get_compiler().is_like_msvc() {
        build.flag("/EHsc").flag("/Ob2");
        if targets_avx2() {
            build.flag("/arch:AVX2");
        }
    }
    build.compile("larp_d3d12ma");
    // Keep MSVC's SEH in plain C, separate from the C++ shim's /EHsc.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
    {
        cc::Build::new().file("d3d12ma/seh_guard.c").compile("larp_seh_guard");
    }
    // MinGW needs libuuid.a for D3D12MA's IID_IUnknown (PR #356).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        println!("cargo:rustc-link-lib=uuid");
    }
}

/// The build's configuration beyond the sources and `rustc`, for the pipeline
/// warm manifest's identity (`src/pipeline/manifest.rs`): the active features,
/// the target and its features, the profile, the opt-level and the flags given
/// to `rustc`. One line, the same for the same configuration. The flags go in
/// as a digest: they can hold local paths (`--remap-path-prefix`), which are
/// not to be written into the binary.
fn build_config() -> String {
    const VARS: [&str; 5] = [
        "TARGET",
        "PROFILE",
        "OPT_LEVEL",
        "CARGO_CFG_TARGET_FEATURE",
        "CARGO_ENCODED_RUSTFLAGS",
    ];
    for var in VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let mut features: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| {
            k.to_str()
                .and_then(|s| s.strip_prefix("CARGO_FEATURE_"))
                .map(str::to_ascii_lowercase)
        })
        .collect();
    features.sort();
    let mut target_features: Vec<String> = var("CARGO_CFG_TARGET_FEATURE")
        .split(',')
        .filter(|f| !f.is_empty())
        .map(str::to_owned)
        .collect();
    target_features.sort();
    format!(
        "features={};target={};profile={};opt-level={};target-features={};rustflags={:032x}",
        features.join(","),
        var("TARGET"),
        var("PROFILE"),
        var("OPT_LEVEL"),
        target_features.join(","),
        fnv1a_128(var("CARGO_ENCODED_RUSTFLAGS").as_bytes()),
    )
}

/// FNV-1a, 128 bits: a stable digest without a build dependency.
fn fnv1a_128(bytes: &[u8]) -> u128 {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    bytes
        .iter()
        .fold(OFFSET, |h, &b| (h ^ u128::from(b)).wrapping_mul(PRIME))
}

/// Whether the current x86-64 target enables AVX2 (via `CARGO_CFG_TARGET_FEATURE`,
/// `CARGO_ENCODED_RUSTFLAGS`, or `RUSTFLAGS`) so MSVC D3D12MA builds match
/// `x86-64-v3` codegen while keeping baseline x86-64 builds portable.
fn targets_avx2() -> bool {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        return false;
    }
    if std::env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "avx2")
    {
        return true;
    }
    let has_avx2 = |raw: &str| {
        let mut enable = false;
        let mut disable = false;
        for tok in raw.split(['\x1f', ' ', '\t', '\r', '\n']) {
            let opt = tok
                .strip_prefix("-C")
                .or_else(|| tok.strip_prefix("--codegen="))
                .unwrap_or(tok);
            if let Some(cpu) = opt.strip_prefix("target-cpu=") {
                if cpu == "x86-64-v3" {
                    enable = true;
                }
            } else if let Some(feats) = opt.strip_prefix("target-feature=") {
                for feat in feats.split(',') {
                    if feat == "+avx2" {
                        enable = true;
                    } else if feat == "-avx2" {
                        disable = true;
                    }
                }
            }
        }
        enable && !disable
    };
    has_avx2(&std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default())
        || has_avx2(&std::env::var("RUSTFLAGS").unwrap_or_default())
}
