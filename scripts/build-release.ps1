<#
.SYNOPSIS
Builds and packages the portable Windows x64 release (neovi.exe and neovi-launcher.exe).
.DESCRIPTION
Both programs are built from the current checkout with a fresh build ID (commit + time) that is
compiled into them (apps/larp/build.rs, launcher/src-tauri/build.rs). Before and after zipping,
the script checks that both executables carry that ID, so an executable left over from an
earlier build or another target folder can never be packaged (upstream v0.4.14 shipped a stale
executable that way). It also refuses a checkout with uncommitted changes and verifies via
scripts/set-version.ps1 that VERSION, Cargo manifests/lockfiles, launcher manifests, and
CHANGELOG.md agree.
.PARAMETER TargetDir
Cargo output directory. Defaults to CARGO_TARGET_DIR, then the checkout's target directory.
The launcher is built into <TargetDir>\launcher.
.PARAMETER Dist
Release output directory. Defaults to <repo>\dist.
.PARAMETER SkipBuild
Packages existing builds. Both must carry a build ID of the current commit, from the same run
of this script.
.PARAMETER SkipInstaller
Builds only the portable package and removes any previous installer from Dist.
.PARAMETER AllowDirty
Packages a checkout with uncommitted changes, including untracked files (test builds only).
.PARAMETER ForcePnpmInstall
Re-runs pnpm install --frozen-lockfile even when launcher/pnpm-lock.yaml and node_modules match the cached hash.
.PARAMETER Lto
LTO mode for neovi.exe ('thin' or 'fat'). Defaults to 'thin'.
.PARAMETER CodegenUnits
Codegen units for neovi.exe (0 defaults to 16 for 'thin' and 1 for 'fat').
.PARAMETER UseMsvcLinker
Uses the default MSVC link.exe instead of rust-lld.
.PARAMETER NoSccache
Disables sccache (clears RUSTC_WRAPPER/CARGO_BUILD_RUSTC_WRAPPER and overrides Cargo config during builds).
.PARAMETER PgoInstrument
Builds neovi.exe with LLVM PGO instrumentation (-C profile-generate=<PgoProfileDir>). Mutually exclusive with -PgoProfData.
.PARAMETER PgoProfileDir
Output directory for PGO .profraw files when -PgoInstrument is set. Defaults to <TargetDir>\pgo-data.
.PARAMETER PgoProfData
Path to merged LLVM .profdata file for PGO-optimized neovi.exe builds (-C profile-use=<path>). Mutually exclusive with -PgoInstrument.
.EXAMPLE
.\scripts\build-release.ps1 -TargetDir F:\DevCaches\neovi-fat
#>
[CmdletBinding()]
param(
    [string]$TargetDir = $env:CARGO_TARGET_DIR,
    [string]$Dist,
    [switch]$SkipBuild,
    [switch]$SkipInstaller,
    [switch]$AllowDirty,
    [switch]$ForcePnpmInstall,
    [ValidateSet('fat', 'thin')]
    [string]$Lto = 'thin',
    [ValidateRange(0, [int]::MaxValue)]
    [int]$CodegenUnits = 0,
    [switch]$UseMsvcLinker,
    [switch]$NoSccache,
    [switch]$PgoInstrument,
    [string]$PgoProfileDir,
    [string]$PgoProfData,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Help) {
    Get-Help $PSCommandPath -Detailed
    return
}

if ($PgoInstrument -and $PgoProfData) {
    throw 'Cannot pass both -PgoInstrument and -PgoProfData.'
}
if ($PgoProfileDir -and -not $PgoInstrument) {
    throw '-PgoProfileDir can only be used with -PgoInstrument.'
}

# PowerShell 7 binds a $null argument to an empty string, so SetEnvironmentVariable
# would leave a variable set to "" instead of removing it. Cargo rejects an empty
# CARGO_PROFILE_RELEASE_CODEGEN_UNITS, so remove the variable explicitly.
function Set-ProcessEnvironmentVariable([string]$Name, $Value) {
    if ($null -eq $Value) {
        Remove-Item -LiteralPath "Env:$Name" -ErrorAction SilentlyContinue
    } else {
        [Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process')
    }
}

function Find-Dxc {
    if ($env:DXC) {
        $command = Get-Command -Name $env:DXC -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $command) { throw "DXC points to '$env:DXC', which could not be found." }
        return $command.Source
    }

    $kits = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10\bin'
    foreach ($root in @($kits, 'C:\VulkanSDK')) {
        $relativeDxc = if ($root -eq $kits) { 'x64\dxc.exe' } else { 'Bin\dxc.exe' }
        $versions = Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
            Where-Object Name -Match '^\d+\.\d+(\.\d+){0,2}$' |
            Sort-Object { [version]$_.Name } -Descending
        foreach ($version in $versions) {
            $candidate = Join-Path $version.FullName $relativeDxc
            if (Test-Path -LiteralPath $candidate -PathType Leaf) { return $candidate }
        }
    }

    $command = Get-Command -Name dxc.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    throw 'DXC could not be found. Install the Windows or Vulkan SDK, or set DXC to dxc.exe.'
}

function Find-Makensis {
    if ($env:MAKENSIS) {
        $command = Get-Command -Name $env:MAKENSIS -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $command) { throw "MAKENSIS points to '$env:MAKENSIS', which could not be found." }
        return $command.Source
    }
    $command = Get-Command -Name makensis.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    foreach ($candidate in @(
        (Join-Path ${env:ProgramFiles(x86)} 'NSIS\makensis.exe'),
        (Join-Path $env:ProgramFiles 'NSIS\makensis.exe')
    )) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) { return $candidate }
    }
    throw 'NSIS makensis.exe could not be found. Install NSIS, set MAKENSIS, or pass -SkipInstaller.'
}

function Find-RustLld([string]$TargetTriple) {
    $rustc = Get-Command -Name rustc -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $rustc) { return $null }

    $preference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $sysrootOutput = & $rustc.Source --print sysroot 2>$null
    } finally {
        $ErrorActionPreference = $preference
    }
    if ($LASTEXITCODE -ne 0 -or -not $sysrootOutput) { return $null }

    $sysroot = (@($sysrootOutput) -join "`n").Trim()
    if (-not $sysroot) { return $null }
    $candidate = Join-Path $sysroot "lib\rustlib\$TargetTriple\bin\rust-lld.exe"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) { return 'rust-lld' }
    return $null
}

function Find-Sccache {
    $command = Get-Command -Name sccache.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    return $null
}

function Invoke-PnpmInstallIfNeeded([string]$LauncherDir, [string]$Program, [string[]]$PrefixArgs, [switch]$Force) {
    $lockFile = Join-Path $LauncherDir 'pnpm-lock.yaml'
    if (-not (Test-Path -LiteralPath $lockFile -PathType Leaf)) {
        throw "Missing pnpm lockfile at '$lockFile'."
    }
    $lockHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $lockFile).Hash.ToLowerInvariant()
    $nodeModules = Join-Path $LauncherDir 'node_modules'
    $modulesYaml = Join-Path $nodeModules '.modules.yaml'
    $isWindowsHost = ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT)
    $viteBin = if ($isWindowsHost) {
        Join-Path $nodeModules '.bin\vite.cmd'
    } else {
        Join-Path $nodeModules '.bin\vite'
    }
    $stampFile = Join-Path $nodeModules '.neovi-pnpm-lock.sha256'

    if (-not $Force -and
        (Test-Path -LiteralPath $nodeModules -PathType Container) -and
        (Test-Path -LiteralPath $modulesYaml -PathType Leaf) -and
        (Test-Path -LiteralPath $viteBin -PathType Leaf) -and
        (Test-Path -LiteralPath $stampFile -PathType Leaf)) {
        $recordedHash = ([IO.File]::ReadAllText($stampFile, [Text.Encoding]::UTF8)).Trim().ToLowerInvariant()
        if ($recordedHash -ceq $lockHash) {
            Write-Host 'Skipping pnpm install (pnpm-lock.yaml unchanged).'
            return
        }
    }

    Invoke-Build $LauncherDir @{ COREPACK_ENABLE_AUTO_PIN = '0' } {
        & $Program @PrefixArgs install --frozen-lockfile
    }
    if (Test-Path -LiteralPath $nodeModules -PathType Container) {
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [IO.File]::WriteAllText($stampFile, "$lockHash`n", $utf8NoBom)
    }
}

# The build IDs (`NEOVI-BUILD-ID:<commit12>-<yyyyMMddHHmmss>;`) found in an executable's bytes.
function Get-BuildIds([byte[]]$Bytes) {
    $text = [Text.Encoding]::GetEncoding(28591).GetString($Bytes)
    @([regex]::Matches($text, 'NEOVI-BUILD-ID:([0-9a-f]{12}-\d{14});') | ForEach-Object { $_.Groups[1].Value } |
        Select-Object -Unique)
}

# Throws unless the executable carries exactly the expected build ID.
function Assert-BuildId([string]$Name, [byte[]]$Bytes, [string]$Expected) {
    $ids = @(Get-BuildIds $Bytes)
    if ($ids.Count -ne 1 -or $ids[0] -ne $Expected) {
        $found = if ($ids.Count) { $ids -join ', ' } else { 'none (a build made outside this script)' }
        throw "$Name has build ID $found, expected $Expected. Refusing to package a stale or foreign build."
    }
}

# Read only the launcher's [package] or [[package]] table, never a dependency's version.
function Get-LauncherVersion([string]$Path) {
    $packages = @((Get-Content -LiteralPath $Path -Raw) -csplit '(?m)^(?=\[)' |
        Where-Object { $_ -cmatch '^(?:\[package\]|\[\[package\]\])\s' -and $_ -cmatch '(?m)^name\s*=\s*"larp-launcher"\s*$' })
    if ($packages.Count -ne 1 -or $packages[0] -cnotmatch '(?m)^version\s*=\s*"([^"]+)"\s*$') {
        throw "Expected one larp-launcher package with a version in '$Path'."
    }
    $Matches[1]
}

# Runs a native command in a folder with extra environment variables, restoring them after.
function Invoke-Build([string]$Dir, [hashtable]$Env, [scriptblock]$Command) {
    $previous = @{}
    Push-Location -LiteralPath $Dir
    try {
        foreach ($name in $Env.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            Set-ProcessEnvironmentVariable $name $Env[$name]
        }
        # Windows PowerShell turns redirected cargo and pnpm progress on
        # stderr into error records. Judge the native command by its exit code.
        $ErrorActionPreference = 'Continue'
        & $Command
        if ($LASTEXITCODE -ne 0) { throw "Build step in '$Dir' failed with exit code $LASTEXITCODE." }
    } finally {
        Pop-Location
        foreach ($name in $previous.Keys) {
            Set-ProcessEnvironmentVariable $name $previous[$name]
        }
    }
}

$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
if (-not $TargetDir) { $TargetDir = Join-Path $repo 'target' }
$TargetDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($TargetDir)
$launcherTargetDir = Join-Path $TargetDir 'launcher'
$targetTriple = 'x86_64-pc-windows-msvc'
$launcherDir = Join-Path $repo 'launcher'

# The commit being released, and a clean checkout so the build matches it.
$commit = (& git -C $repo rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{40}$') { throw 'Could not read the checkout commit.' }
if (-not $AllowDirty) {
    $status = & git -C $repo status --porcelain=v1 --untracked-files=all
    if ($LASTEXITCODE -ne 0) { throw 'Could not check the checkout for uncommitted changes.' }
    # Only the seven untracked local icon drafts are exempt. Tracked changes still count.
    $dirty = $status | Where-Object { $_ -cnotmatch '^\?\? launcher/src-tauri/icons/icon-[1-7]\.png$' }
    if ($dirty) {
        throw "The checkout has uncommitted changes:`n$($dirty -join "`n")`nCommit them or pass -AllowDirty."
    }
}

# One version everywhere: VERSION, Cargo workspace/lockfiles, launcher manifests, and CHANGELOG.md.
$global:LASTEXITCODE = 0
& (Join-Path $PSScriptRoot 'set-version.ps1') -Check -RepoRoot $repo
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw 'Version alignment check failed.' }
$version = ([IO.File]::ReadAllText((Join-Path $repo 'VERSION'), [Text.Encoding]::UTF8)).Trim()

# Resolve the installer tool before the long build: a missing NSIS should fail now,
# not after the fat-LTO link and shader pass (the pnpm check below does the same).
$makensis = if (-not $SkipInstaller) { Find-Makensis } else { $null }

$exe = Join-Path $TargetDir "$targetTriple\release\neovi.exe"
$launcherExe = Join-Path $launcherTargetDir 'release\neovi-launcher.exe'

if ($SkipBuild) {
    foreach ($path in @($exe, $launcherExe)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Release executable missing at '$path'. Run the script without -SkipBuild first."
        }
    }
    $ids = @(Get-BuildIds ([IO.File]::ReadAllBytes($exe)))
    if ($ids.Count -ne 1 -or -not $ids[0].StartsWith($commit.Substring(0, 12) + '-')) {
        throw "'$exe' was not built by this script from commit $($commit.Substring(0, 12)). Run without -SkipBuild."
    }
    $buildId = $ids[0]
} else {
    $effectivePgoDir = $null
    $resolvedPgoProfData = $null
    if ($PgoInstrument) {
        $effectivePgoDir = if ($PgoProfileDir) {
            $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PgoProfileDir)
        } else {
            Join-Path $TargetDir 'pgo-data'
        }
        if (-not (Test-Path -LiteralPath $effectivePgoDir -PathType Container)) {
            [void][IO.Directory]::CreateDirectory($effectivePgoDir)
        }
        $effectivePgoDir = (Resolve-Path -LiteralPath $effectivePgoDir).ProviderPath
    } elseif ($PgoProfData) {
        $resolvedPgoProfData = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PgoProfData)
        if (-not (Test-Path -LiteralPath $resolvedPgoProfData -PathType Leaf)) {
            throw "PGO profile data file not found at '$resolvedPgoProfData'."
        }
        $resolvedPgoProfData = (Resolve-Path -LiteralPath $resolvedPgoProfData).ProviderPath
    }

    $buildId = $commit.Substring(0, 12) + '-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddHHmmss')
    $dxc = Find-Dxc
    & $dxc -help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "DXC failed to start at '$dxc'." }

    # pnpm builds the launcher's web UI: check for it (or corepack's) before the long fat-LTO
    # build rather than failing after it (#128).
    $pnpm = @(if (Get-Command pnpm -ErrorAction SilentlyContinue) {
        'pnpm'
    } elseif (Get-Command corepack -ErrorAction SilentlyContinue) {
        'corepack', 'pnpm'
    } else {
        throw "pnpm not found on PATH, and corepack is unavailable. Install pnpm or run 'corepack enable' before building a release."
    })
    $pnpmArgs = @($pnpm | Select-Object -Skip 1)
    # (judged by the exit code alone, as Invoke-Build does: corepack's pnpm writes a download
    # notice to stderr on first use)
    $preference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $pnpm[0] @pnpmArgs --version | Out-Null
    } finally {
        $ErrorActionPreference = $preference
    }
    if ($LASTEXITCODE -ne 0) { throw "pnpm failed to start ('$($pnpm -join ' ') --version')." }

    # Fail on dependency or UI errors before spending minutes linking the runtime.
    Invoke-PnpmInstallIfNeeded $launcherDir $pnpm[0] $pnpmArgs -Force:$ForcePnpmInstall
    Invoke-Build $launcherDir @{ COREPACK_ENABLE_AUTO_PIN = '0' } { & $pnpm[0] @pnpmArgs run build }

    $effectiveCgu = if ($CodegenUnits -gt 0) {
        $CodegenUnits
    } elseif ($Lto -eq 'thin') {
        16
    } else {
        1
    }

    $cargoCommonEnv = @{}
    $cargoExtraArgs = @()
    if ($UseMsvcLinker) {
        $cargoCommonEnv['CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER'] = 'link.exe'
        Write-Host 'Using MSVC linker: link.exe'
    } else {
        $rustLld = Find-RustLld $targetTriple
        if ($rustLld) {
            $cargoCommonEnv['CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER'] = $rustLld
            Write-Host "Using LLVM linker: $rustLld"
        }
    }

    if ($NoSccache) {
        $cargoCommonEnv['RUSTC_WRAPPER'] = $null
        $cargoCommonEnv['CARGO_BUILD_RUSTC_WRAPPER'] = $null
        # TOML single-quoted empty string survives Windows PowerShell 5.1 argument quoting.
        $cargoExtraArgs += @('--config', "build.rustc-wrapper=''")
    } elseif ($env:RUSTC_WRAPPER) {
        $cargoCommonEnv['RUSTC_WRAPPER'] = $env:RUSTC_WRAPPER
    } elseif (-not $env:CARGO_BUILD_RUSTC_WRAPPER) {
        $sccache = Find-Sccache
        if ($sccache) {
            $cargoCommonEnv['RUSTC_WRAPPER'] = $sccache
            Write-Host "Using sccache wrapper: $sccache"
        }
    }

    # neovi.exe: configurable LTO and codegen units (defaults to thin LTO, 16 CGUs).
    $pgoLabel = if ($PgoInstrument) {
        ", pgo=instrument ($effectivePgoDir)"
    } elseif ($PgoProfData) {
        ", pgo=use ($resolvedPgoProfData)"
    } else {
        ''
    }
    Write-Host "Building neovi.exe (lto=$Lto, codegen-units=$effectiveCgu$pgoLabel)..."
    $neoviRustFlags = '-C target-cpu=x86-64-v3'
    $neoviEncodedRustFlags = $null
    if ($PgoInstrument) {
        $neoviRustFlags = $null
        $neoviEncodedRustFlags = (@('-C', 'target-cpu=x86-64-v3', '-C', "profile-generate=$effectivePgoDir") -join [char]0x1f)
    } elseif ($PgoProfData) {
        $neoviRustFlags = $null
        $neoviEncodedRustFlags = (@('-C', 'target-cpu=x86-64-v3', '-C', "profile-use=$resolvedPgoProfData") -join [char]0x1f)
    }
    $neoviEnv = @{
        DXC = $dxc
        RUSTFLAGS = $neoviRustFlags
        CARGO_ENCODED_RUSTFLAGS = $neoviEncodedRustFlags
        CARGO_TARGET_DIR = $TargetDir
        CARGO_PROFILE_RELEASE_LTO = $Lto
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS = [string]$effectiveCgu
        NEOVI_BUILD_ID = $buildId
    }
    foreach ($key in $cargoCommonEnv.Keys) { $neoviEnv[$key] = $cargoCommonEnv[$key] }
    Invoke-Build $repo $neoviEnv { cargo @cargoExtraArgs build --release --locked -p larp --target $targetTriple --features release-log-cap }

    # Embed the web UI built above.
    $launcherEnv = @{
        RUSTFLAGS = $null
        CARGO_ENCODED_RUSTFLAGS = $null
        CARGO_TARGET_DIR = $launcherTargetDir
        NEOVI_BUILD_ID = $buildId
    }
    foreach ($key in $cargoCommonEnv.Keys) { $launcherEnv[$key] = $cargoCommonEnv[$key] }
    Invoke-Build (Join-Path $launcherDir 'src-tauri') $launcherEnv { cargo @cargoExtraArgs build --release --locked }
}

Assert-BuildId 'neovi.exe' ([IO.File]::ReadAllBytes($exe)) $buildId
Assert-BuildId 'neovi-launcher.exe' ([IO.File]::ReadAllBytes($launcherExe)) $buildId

# build.rs writes shader output below the checkout, independent of CARGO_TARGET_DIR.
$shaderSource = Join-Path $repo 'shaders\replace'
$shaderOutput = Join-Path $repo 'target\shader-replace'
# Exclude shaders listed in RETIRED (crates/larp-gpu/src/retired_shaders.rs) so clean installs
# do not ship retired replacements or log "is retired" lines on boot (#227).
$shaderReplaceRs = Get-Content -Raw -LiteralPath (Join-Path $repo 'crates\larp-gpu\src\retired_shaders.rs')
# Fail closed if the Rust format changes, even if some entries still look valid.
$retiredBlocks = [regex]::Matches(($shaderReplaceRs -replace '(?m)//.*$', ''),
    '(?ms)^[ \t]*const RETIRED:\s*&\[&str\]\s*=\s*&\[(.*?)\];')
if ($retiredBlocks.Count -ne 1) { throw 'Expected one RETIRED shader list in retired_shaders.rs.' }
$retiredBlock = $retiredBlocks[0].Groups[1].Value.Trim() -replace ',$', ''
$retiredShaders = foreach ($entry in $retiredBlock.Split(',')) {
    if ($entry.Trim() -cnotmatch '^"([0-9a-f]{16}\.(?:compute|pixel|vertex|mesh))"$') {
        throw "Invalid or empty RETIRED shader entry in retired_shaders.rs: '$entry'."
    }
    $Matches[1]
}
$latestInclude = Get-ChildItem -LiteralPath (Join-Path $repo 'shaders') -File -Recurse |
    Where-Object Extension -In '.hlsli', '.h' |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 1
$sources = @(Get-ChildItem -LiteralPath $shaderSource -File |
    Where-Object Extension -In '.hlsl', '.views', '.interface' |
    Where-Object {
        $stem = [IO.Path]::GetFileNameWithoutExtension($_.Name).ToLowerInvariant()
        $retiredShaders -notcontains $stem
    })
if (-not ($sources | Where-Object Extension -EQ '.hlsl')) { throw 'No replacement shader sources found.' }

function Get-ShaderOutput([IO.FileInfo]$source, [string]$name) {
    $path = Join-Path $shaderOutput $name
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing shader output '$path'." }
    $output = Get-Item -LiteralPath $path
    if ($source.Extension -eq '.hlsl') {
        if ($output.Length -lt 32 -or $output.LastWriteTimeUtc -lt $source.LastWriteTimeUtc -or
            ($latestInclude -and $output.LastWriteTimeUtc -lt $latestInclude.LastWriteTimeUtc)) {
            throw "Shader output '$path' is incomplete or stale. Rebuild before packaging."
        }
    } elseif ((Get-FileHash -LiteralPath $path).Hash -ne (Get-FileHash -LiteralPath $source.FullName).Hash) {
        throw "Shader metadata '$path' differs from its source. Rebuild before packaging."
    }
    $output
}

# Only this compute shader has an unoptimized Blackwell variant. Keep the
# relative paths explicit so an old or unrelated output cannot enter the ZIP.
$shadowName = '191ecaed66eea3b1.compute.dxil'
$shaderFiles = [ordered]@{}
foreach ($source in $sources) {
    $name = if ($source.Extension -eq '.hlsl') {
        [IO.Path]::ChangeExtension($source.Name, '.dxil')
    } else {
        $source.Name
    }
    $shaderFiles[$name] = Get-ShaderOutput $source $name
    if ($name -eq $shadowName) {
        $odName = "nvidia-od/$shadowName"
        $od = Get-ShaderOutput $source $odName
        if ((Get-FileHash -LiteralPath $od.FullName).Hash -eq (Get-FileHash -LiteralPath $shaderFiles[$name].FullName).Hash) {
            throw "Blackwell shader '$odName' is identical to the optimized shader. Rebuild before packaging."
        }
        $shaderFiles[$odName] = $od
    }
}

$package = 'neovi-win64'
$zipName = "$package.zip"
$setupName = 'NeoVI-Setup.exe'
$dist = if ($Dist) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dist)
} else {
    Join-Path $repo 'dist'
}
$release = Join-Path $dist $package
$stage = Join-Path $dist ('.release-' + [guid]::NewGuid().ToString('N') + '.part')
$payload = Join-Path $stage $package
$backup = Join-Path $stage 'previous'

$rootFiles = @('neovi.exe', 'neovi-launcher.exe', 'LICENSE', 'README.md', 'CHANGELOG.md')
$subfolders = @{
    'linux' = '^((setup|run|common)\.sh|README\.md)$'
    'scripts' = '^get-runtimes\.ps1$'
    'licenses' = '^(D3D12MA-(LICENSE|NOTICES)|VI-Ultrawide-CREDITS)\.txt$'
    'shader-replace' = '^[0-9a-f]{16}\.(compute|pixel|vertex|mesh)\.(dxil|views|interface)$'
}
$copies = [ordered]@{
    'linux/run.sh' = 'linux\run.sh'
    'linux/setup.sh' = 'linux\setup.sh'
    'linux/common.sh' = 'linux\common.sh'
    'linux/README.md' = 'linux\README.md'
    'LICENSE' = 'LICENSE'
    'README.md' = 'README.md'
    'CHANGELOG.md' = 'CHANGELOG.md'
    'scripts/get-runtimes.ps1' = 'scripts\get-runtimes.ps1'
    'licenses/D3D12MA-LICENSE.txt' = 'crates\larp-gpu\d3d12ma\LICENSE.txt'
    'licenses/D3D12MA-NOTICES.txt' = 'crates\larp-gpu\d3d12ma\NOTICES.txt'
    'licenses/VI-Ultrawide-CREDITS.txt' = 'crates\larp-ultrawide\CREDITS.txt'
}

# A release folder where someone installed runtimes or copied personal data is in use.
if (Test-Path -LiteralPath $release) {
    $existing = Get-Item -LiteralPath $release -Force
    if (-not $existing.PSIsContainer -or $existing.FullName -ne $release -or
        ($existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a normal release folder at '$release'."
    }
    foreach ($item in Get-ChildItem -LiteralPath $release -Force) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Move '$($item.FullName)' out of the release folder before rebuilding."
        }
        if ($item.PSIsContainer -and $subfolders.ContainsKey($item.Name)) {
            foreach ($file in Get-ChildItem -LiteralPath $item.FullName -Force) {
                if ($item.Name -eq 'shader-replace' -and $file.PSIsContainer -and $file.Name -eq 'nvidia-od' -and
                    -not ($file.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    foreach ($od in Get-ChildItem -LiteralPath $file.FullName -Force) {
                        if ($od.PSIsContainer -or ($od.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                            $od.Name -ne $shadowName) {
                            throw "Move '$($od.FullName)' out of the release folder before rebuilding."
                        }
                    }
                    continue
                }
                if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                    $file.Name -notmatch $subfolders[$item.Name]) {
                    throw "Move '$($file.FullName)' out of the release folder before rebuilding."
                }
            }
        } elseif ($item.PSIsContainer -or $item.Name -notin $rootFiles) {
            throw "Move '$($item.FullName)' out of the release folder before rebuilding."
        }
    }
}

try {
    New-Item -ItemType Directory -Path $payload -Force | Out-Null
    foreach ($folder in $subfolders.Keys) {
        New-Item -ItemType Directory -Path (Join-Path $payload $folder) | Out-Null
    }
    Copy-Item -LiteralPath $exe -Destination (Join-Path $payload 'neovi.exe')
    Copy-Item -LiteralPath $launcherExe -Destination (Join-Path $payload 'neovi-launcher.exe')
    foreach ($name in $copies.Keys) {
        Copy-Item -LiteralPath (Join-Path $repo $copies[$name]) -Destination (Join-Path $payload $name)
    }
    if ($shaderFiles.Contains("nvidia-od/$shadowName")) {
        New-Item -ItemType Directory -Path (Join-Path $payload 'shader-replace\nvidia-od') | Out-Null
    }
    foreach ($name in $shaderFiles.Keys) {
        Copy-Item -LiteralPath $shaderFiles[$name].FullName -Destination (Join-Path $payload "shader-replace/$name")
    }

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $stage $zipName
    $entryNames = @('neovi.exe', 'neovi-launcher.exe') + @($copies.Keys) +
        @($shaderFiles.Keys | ForEach-Object { "shader-replace/$_" })
    $archive = [IO.Compression.ZipFile]::Open($zip, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($entryName in $entryNames) {
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, (Join-Path $payload $entryName), $entryName, [IO.Compression.CompressionLevel]::Optimal)
        }
    } finally {
        $archive.Dispose()
    }

    # Check what was zipped, not only what was built: every file present, both programs this build.
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $entries = @{}
        foreach ($entry in $archive.Entries) { $entries[$entry.FullName] = $entry }
        $missing = @($entryNames | Where-Object { -not $entries.ContainsKey($_) })
        if ($missing) { throw "The zip is missing: $($missing -join ', ')." }
        foreach ($name in @('neovi.exe', 'neovi-launcher.exe')) {
            $memory = New-Object IO.MemoryStream
            $stream = $entries[$name].Open()
            try { $stream.CopyTo($memory) } finally { $stream.Dispose() }
            Assert-BuildId "zipped $name" $memory.ToArray() $buildId
        }
    } finally {
        $archive.Dispose()
    }

    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
    $sumLines = New-Object System.Collections.Generic.List[string]
    $sumLines.Add("$hash  $zipName")

    $setup = $null
    $setupHash = $null
    if ($makensis) {
        $nsi = Join-Path $PSScriptRoot 'neovi-setup.nsi'
        $icon = Join-Path $launcherDir 'src-tauri\icons\icon.ico'
        $setup = Join-Path $stage $setupName
        # Derive the uninstaller from the ZIP allowlist. User scripts and
        # custom replacements can share the same directories.
        $uninstallFiles = Join-Path $stage 'uninstall-files.nsh'
        $deletes = foreach ($entryName in $entryNames) {
            if ($entryName -notmatch '^[a-zA-Z0-9_./-]+$' -or $entryName.Contains('..')) {
                throw "Unexpected package name: $entryName"
            }
            'Delete "$INSTDIR\' + $entryName.Replace('/', '\') + '"'
        }
        if ($shaderFiles.Contains("nvidia-od/$shadowName")) {
            $deletes += 'RMDir "$INSTDIR\shader-replace\nvidia-od"'
        }
        Set-Content -LiteralPath $uninstallFiles -Value $deletes -Encoding ascii
        Invoke-Build $repo @{} {
            & $makensis /V2 "/DVERSION=$version" "/DPAYLOAD=$payload" "/DICON=$icon" "/DOUTFILE=$setup" "/DUNINSTALL_FILES=$uninstallFiles" $nsi
        }
        if (-not (Test-Path -LiteralPath $setup -PathType Leaf) -or (Get-Item -LiteralPath $setup).Length -lt 1MB) {
            throw "NSIS installer '$setup' is missing or unexpectedly small."
        }
        $setupHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $setup).Hash.ToLowerInvariant()
        $sumLines.Add("$setupHash  $setupName")
    }

    $sums = Join-Path $stage 'SHA256SUMS.txt'
    Set-Content -LiteralPath $sums -Value $sumLines -Encoding ascii

    $coreHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $payload 'neovi.exe')).Hash.ToLowerInvariant()
    $launcherHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $payload 'neovi-launcher.exe')).Hash.ToLowerInvariant()
    $builtAtUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)

    $changelogRaw = [IO.File]::ReadAllText((Join-Path $repo 'CHANGELOG.md'), [Text.Encoding]::UTF8)
    $sectionPattern = "(?ms)^##\s+" + [regex]::Escape($version) + "(?:\s[^\r\n]*)?\r?\n(.*?)(?=^##\s|\z)"
    $sectionMatch = [regex]::Match($changelogRaw, $sectionPattern)
    $changelogSection = if ($sectionMatch.Success) { $sectionMatch.Groups[0].Value.Trim() } else { "## $version" }

    $notesPath = Join-Path $stage 'RELEASE-NOTES.md'
    $notesLines = New-Object System.Collections.Generic.List[string]
    $notesLines.Add("# NeoVI v$version")
    $notesLines.Add('')
    $notesLines.Add("- **Build ID:** ``$buildId``")
    $notesLines.Add("- **Commit:** ``$commit``")
    $notesLines.Add('- **Upstream Base:** `skuza-oss/vodka v0.7.0`')
    $notesLines.Add("- **Replacement Shaders:** $($shaderFiles.Count) files")
    $notesLines.Add('')
    $notesLines.Add('## Artifacts & SHA-256 Checksums')
    $notesLines.Add('')
    $notesLines.Add("- ``$zipName``: ``$hash``")
    if ($setupHash) {
        $notesLines.Add("- ``$setupName``: ``$setupHash``")
    }
    $notesLines.Add("- ``neovi.exe``: ``$coreHash``")
    $notesLines.Add("- ``neovi-launcher.exe``: ``$launcherHash``")
    $notesLines.Add('')
    $notesLines.Add($changelogSection)
    [IO.File]::WriteAllText($notesPath, (($notesLines -join "`n") + "`n"), $utf8NoBom)

    $buildInfoPath = Join-Path $stage 'BUILD-INFO.txt'
    $buildInfoLines = @(
        "NeoVI Release v$version"
        "Repository: Dracu0/NeoVI"
        "Version: $version"
        "Build ID: $buildId"
        "Commit: $commit"
        "Built (UTC): $builtAtUtc"
        "Upstream Base: skuza-oss/vodka v0.7.0"
        "Shader Files: $($shaderFiles.Count)"
        "SHA256 neovi.exe: $coreHash"
        "SHA256 neovi-launcher.exe: $launcherHash"
        "SHA256 ${zipName}: $hash"
    )
    if ($setupHash) {
        $buildInfoLines += "SHA256 ${setupName}: $setupHash"
    }
    [IO.File]::WriteAllText($buildInfoPath, (($buildInfoLines -join "`r`n") + "`r`n"), $utf8NoBom)

    $artifacts = @(
        [ordered]@{
            name = $zipName
            kind = 'portable-zip'
            sizeBytes = (Get-Item -LiteralPath $zip).Length
            sha256 = $hash
        }
    )
    if ($setup -and $setupHash) {
        $artifacts += [ordered]@{
            name = $setupName
            kind = 'windows-installer'
            sizeBytes = (Get-Item -LiteralPath $setup).Length
            sha256 = $setupHash
        }
    }
    $manifest = [ordered]@{
        project = 'NeoVI'
        repo = 'Dracu0/NeoVI'
        version = $version
        tag = "v$version"
        buildId = $buildId
        commit = $commit
        builtAtUtc = $builtAtUtc
        upstreamBase = 'skuza-oss/vodka v0.7.0'
        shaderCount = $shaderFiles.Count
        binaries = [ordered]@{
            core = [ordered]@{ name = 'neovi.exe'; sha256 = $coreHash }
            launcher = [ordered]@{ name = 'neovi-launcher.exe'; sha256 = $launcherHash }
        }
        artifacts = $artifacts
    }
    $manifestPath = Join-Path $stage 'release-manifest.json'
    [IO.File]::WriteAllText($manifestPath, (($manifest | ConvertTo-Json -Depth 5) + "`n"), $utf8NoBom)

    if (Test-Path -LiteralPath $release) { [IO.Directory]::Move($release, $backup) }
    try {
        # A locked old installer must stop a portable-only release before the new
        # folder or zip appears. File.Delete is a no-op when no installer exists.
        if ($SkipInstaller) { [IO.File]::Delete((Join-Path $dist $setupName)) }
        [IO.Directory]::Move($payload, $release)
    } catch {
        if (Test-Path -LiteralPath $backup) { [IO.Directory]::Move($backup, $release) }
        throw
    }
    Move-Item -LiteralPath $zip -Destination (Join-Path $dist $zipName) -Force
    if ($setup) {
        Move-Item -LiteralPath $setup -Destination (Join-Path $dist $setupName) -Force
    }
    Move-Item -LiteralPath $sums -Destination (Join-Path $dist 'SHA256SUMS.txt') -Force
    Move-Item -LiteralPath $notesPath -Destination (Join-Path $dist 'RELEASE-NOTES.md') -Force
    Move-Item -LiteralPath $buildInfoPath -Destination (Join-Path $dist 'BUILD-INFO.txt') -Force
    Move-Item -LiteralPath $manifestPath -Destination (Join-Path $dist 'release-manifest.json') -Force
} finally {
    $preserveBackup = (Test-Path -LiteralPath $backup) -and -not (Test-Path -LiteralPath $release)
    if ($preserveBackup) {
        Write-Warning "The previous release folder is still at '$backup'."
    } elseif (Test-Path -LiteralPath $stage -PathType Container) {
        $resolvedStage = (Resolve-Path -LiteralPath $stage).ProviderPath
        if ($resolvedStage -eq $stage -and $resolvedStage.StartsWith("$dist\", [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}

$installerNote = if ($makensis) { ", $(Join-Path $dist $setupName)" } else { '' }
Write-Host "Wrote $(Join-Path $dist $zipName)$installerNote and SHA256SUMS.txt: v$version, build $buildId ($($shaderFiles.Count) shader files)."
