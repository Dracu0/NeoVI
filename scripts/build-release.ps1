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
Cargo output directory. Defaults to CARGO_TARGET_DIR, then the checkout-specific workspace cache.
The launcher is built into <TargetDir>\launcher unless NEOVI_LAUNCHER_TARGET_DIR is set.
.PARAMETER Dist
Explicit reusable output directory for automation. By default saves a new workspace build.
.PARAMETER OutputDirectory
Optional reference receiving the completed output directory.
.PARAMETER Install
Switch the local run directory to the completed package. Does not launch it.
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
    [ref]$OutputDirectory,
    [switch]$Install,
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

. (Join-Path $PSScriptRoot 'lib\toolchain.ps1')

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

function Read-LogText([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return '' }
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try {
        $reader = New-Object IO.StreamReader($stream)
        try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
    } finally {
        $stream.Dispose()
    }
}

function Start-BuildChild(
    [string]$Header,
    [string]$Label,
    [string]$FilePath,
    [string]$WorkDir,
    [hashtable]$EnvMap,
    [string[]]$ArgsList,
    [string]$LogDir
) {
    $stdout = Join-Path $LogDir "$Label.out.log"
    $stderr = Join-Path $LogDir "$Label.err.log"
    $prev = @{}
    try {
        foreach ($key in $EnvMap.Keys) {
            $prev[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
            Set-ProcessEnvironmentVariable $key $EnvMap[$key]
        }
        $quoted = @($ArgsList | ForEach-Object {
            if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
        })
        $proc = Start-Process -FilePath $FilePath -ArgumentList ($quoted -join ' ') `
            -WorkingDirectory $WorkDir -NoNewWindow -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        # Force handle creation so Windows PowerShell 5.1 populates ExitCode after WaitForExit().
        $null = $proc.Handle
        return [pscustomobject]@{
            Header = $Header
            Label = $Label
            Proc = $proc
            StdOut = $stdout
            StdErr = $stderr
            Flushed = $false
        }
    } finally {
        foreach ($key in $prev.Keys) {
            Set-ProcessEnvironmentVariable $key $prev[$key]
        }
    }
}

function Stop-BuildChild([pscustomobject]$Job) {
    if ($null -eq $Job -or $null -eq $Job.Proc) { return }
    try {
        if (-not $Job.Proc.HasExited) {
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'
            try {
                & taskkill.exe /T /F /PID $Job.Proc.Id 2>&1 | Out-Null
            } finally {
                $ErrorActionPreference = $prevPref
            }
        }
    } catch {
        # Process may have exited between HasExited and taskkill.
    }
    try {
        $Job.Proc.WaitForExit()
    } catch {
        # Ignore wait errors during teardown.
    }
}

function Write-BuildChildLogs([pscustomobject]$Job) {
    if ($null -eq $Job -or $Job.Flushed) { return }
    $Job.Flushed = $true
    $outText = Read-LogText $Job.StdOut
    $errText = Read-LogText $Job.StdErr
    if ($outText -or $errText) {
        Write-Host "=== $($Job.Header) ==="
        if ($outText) { Write-Host $outText.TrimEnd() }
        if ($errText) { Write-Host $errText.TrimEnd() }
    }
}

$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
. (Join-Path $PSScriptRoot 'lib\workspace.ps1')
$workspace = Get-NeoWorkspace $repo $TargetDir
$TargetDir = $workspace.Target
if ($Dist) {
    $Dist = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dist)
    foreach ($protected in $workspace.Builds, $workspace.Releases, $workspace.Run) {
        if ($Dist.TrimEnd('\') -eq $protected -or $Dist.StartsWith("$protected\", [StringComparison]::OrdinalIgnoreCase)) {
            throw "Use a separate -Dist outside the managed directory '$protected'."
        }
    }
}
$launcherTargetDir = if (-not [string]::IsNullOrWhiteSpace($env:NEOVI_LAUNCHER_TARGET_DIR)) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:NEOVI_LAUNCHER_TARGET_DIR)
} else {
    Join-Path $TargetDir 'launcher'
}
$targetTriple = 'x86_64-pc-windows-msvc'
$launcherDir = Join-Path $repo 'launcher'

# The commit being released, and a clean checkout so the build matches it.
$commit = (& git -C $repo rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{40}$') { throw 'Could not read the checkout commit.' }
$status = & git -C $repo status --porcelain=v1 --untracked-files=all
if ($LASTEXITCODE -ne 0) { throw 'Could not check the checkout for uncommitted changes.' }
# Only the seven untracked local icon drafts are exempt. Tracked changes still count.
$dirty = @($status | Where-Object { $_ -cnotmatch '^\?\? launcher/src-tauri/icons/icon-[1-7]\.png$' })
if ($dirty.Count -and -not $AllowDirty) {
    throw "The checkout has uncommitted changes:`n$($dirty -join "`n")`nCommit them or pass -AllowDirty."
}

# One version everywhere: VERSION, Cargo workspace/lockfiles, launcher manifests, and CHANGELOG.md.
$global:LASTEXITCODE = 0
& (Join-Path $PSScriptRoot 'set-version.ps1') -Check -RepoRoot $repo
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw 'Version alignment check failed.' }
$version = ([IO.File]::ReadAllText((Join-Path $repo 'VERSION'), [Text.Encoding]::UTF8)).Trim()

# Resolve the installer tool before the long build: a missing NSIS should fail now,
# not after the release link and shader pass (the pnpm check below does the same).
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

    # pnpm builds the launcher's web UI: check for it (or corepack's) before the long release
    # build rather than failing after it (#128).
    $pnpm = @(Find-Pnpm)
    if (-not $pnpm -or -not $pnpm[0]) {
        throw "pnpm not found on PATH, and corepack is unavailable. Install pnpm or run 'corepack enable' before building a release."
    }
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
    Write-Host "neovi.exe build config: lto=$Lto, codegen-units=$effectiveCgu$pgoLabel"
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
        NEOVI_BUILD_TARGET = $TargetDir
        CARGO_PROFILE_RELEASE_LTO = $Lto
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS = [string]$effectiveCgu
        NEOVI_BUILD_ID = $buildId
    }
    foreach ($key in $cargoCommonEnv.Keys) { $neoviEnv[$key] = $cargoCommonEnv[$key] }
    # Embed the web UI built in parallel with neovi.exe below.
    $launcherEnv = @{
        RUSTFLAGS = $null
        CARGO_ENCODED_RUSTFLAGS = $null
        CARGO_TARGET_DIR = $launcherTargetDir
        NEOVI_BUILD_ID = $buildId
    }
    foreach ($key in $cargoCommonEnv.Keys) { $launcherEnv[$key] = $cargoCommonEnv[$key] }
    if ([Environment]::ProcessorCount -le 4 -and -not [Environment]::GetEnvironmentVariable('CARGO_BUILD_JOBS', 'Process')) {
        $neoviEnv['CARGO_BUILD_JOBS'] = '3'
        $launcherEnv['CARGO_BUILD_JOBS'] = '2'
        Write-Host "Capping concurrent Cargo jobs for $([Environment]::ProcessorCount)-CPU host: neovi=3, launcher=2"
    }

    # Build neovi.exe concurrently with the launcher web UI, then overlap neovi-launcher.exe
    # (which embeds launcher/dist) with the remainder of neovi.exe.
    $cargoExe = (Get-Command cargo -CommandType Application | Select-Object -First 1).Source
    $neoviArgs = @($cargoExtraArgs) + @('build', '--release', '--locked', '-p', 'larp', '--target', $targetTriple, '--features', 'release-log-cap')
    $launcherArgs = @($cargoExtraArgs) + @('build', '--release', '--locked')
    $launcherManifestDir = Join-Path $launcherDir 'src-tauri'
    $runDir = Join-Path ([IO.Path]::GetTempPath()) ('neovi-build-logs-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $runDir | Out-Null
    $neoviJob = $null
    $launcherJob = $null
    try {
        Write-Host 'Starting neovi.exe build in parallel with launcher UI build...'
        $neoviJob = Start-BuildChild 'neovi.exe' 'neovi' $cargoExe $repo $neoviEnv $neoviArgs $runDir
        try {
            Invoke-PnpmInstallIfNeeded $launcherDir $pnpm[0] $pnpmArgs -Force:$ForcePnpmInstall
            Invoke-Build $launcherDir @{ COREPACK_ENABLE_AUTO_PIN = '0' } { & $pnpm[0] @pnpmArgs run build }
        } catch {
            Stop-BuildChild $neoviJob
            try { Write-BuildChildLogs $neoviJob } catch { Write-Warning "Could not read logs for $($neoviJob.Header): $_" }
            throw
        }
        Write-Host 'Launcher UI build complete; starting neovi-launcher.exe build in parallel...'
        $launcherJob = Start-BuildChild 'neovi-launcher.exe' 'launcher' $cargoExe $launcherManifestDir $launcherEnv $launcherArgs $runDir
        $neoviJob.Proc.WaitForExit()
        $launcherJob.Proc.WaitForExit()
        Write-BuildChildLogs $neoviJob
        Write-BuildChildLogs $launcherJob
        if ($neoviJob.Proc.ExitCode -ne 0) { throw "neovi.exe build failed with exit code $($neoviJob.Proc.ExitCode)." }
        if ($launcherJob.Proc.ExitCode -ne 0) { throw "neovi-launcher.exe build failed with exit code $($launcherJob.Proc.ExitCode)." }
    } finally {
        foreach ($job in @($neoviJob, $launcherJob)) {
            if ($null -eq $job) { continue }
            try {
                if (-not $job.Proc.HasExited) {
                    Stop-BuildChild $job
                }
            } catch {
                # Best-effort teardown so logs can still be flushed before deleting $runDir.
            }
            try {
                Write-BuildChildLogs $job
            } catch {
                Write-Warning "Could not read logs for $($job.Header): $_"
            }
        }
        Remove-Item -LiteralPath $runDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Assert-BuildId 'neovi.exe' ([IO.File]::ReadAllBytes($exe)) $buildId
Assert-BuildId 'neovi-launcher.exe' ([IO.File]::ReadAllBytes($launcherExe)) $buildId

# Match the exact shader directory selected for this Cargo build.
$shaderSource = Join-Path $repo 'shaders\replace'
$shaderOutput = Join-Path $TargetDir 'shader-replace'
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
$shadersRoot = Join-Path $repo 'shaders'
$latestInclude = Get-ChildItem -LiteralPath $shadersRoot -File -Recurse |
    Where-Object Extension -In '.hlsli', '.h' |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 1
$latestIncludeUtc = if ($latestInclude) { $latestInclude.LastWriteTimeUtc } else { $null }
$includeTimeCache = @{}
function Get-TransitiveIncludeUtc([string]$FilePath, [System.Collections.Generic.HashSet[string]]$Visiting) {
    if ($includeTimeCache.ContainsKey($FilePath)) { return $includeTimeCache[$FilePath] }
    if (-not $Visiting.Add($FilePath)) { return (Get-Item -LiteralPath $FilePath).LastWriteTimeUtc }
    $newest = $null
    try {
        $parent = Split-Path -Parent $FilePath
        foreach ($line in [IO.File]::ReadLines($FilePath)) {
            $trimmed = $line.TrimStart()
            if (-not $trimmed.StartsWith('#include', [StringComparison]::Ordinal)) { continue }
            $rest = $trimmed.Substring(8).TrimStart()
            if (-not $rest.StartsWith('"', [StringComparison]::Ordinal)) { return $latestIncludeUtc }
            $end = $rest.IndexOf('"', 1)
            if ($end -lt 1) { return $latestIncludeUtc }
            $rel = $rest.Substring(1, $end - 1)
            $candidate = Join-Path $parent $rel
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                $candidate = Join-Path $shadersRoot $rel
                if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { return $latestIncludeUtc }
            }
            $resolved = (Get-Item -LiteralPath $candidate).FullName
            $t = (Get-Item -LiteralPath $resolved).LastWriteTimeUtc
            if ($null -eq $newest -or $t -gt $newest) { $newest = $t }
            $nested = Get-TransitiveIncludeUtc $resolved $Visiting
            if ($null -ne $nested -and ($null -eq $newest -or $nested -gt $newest)) { $newest = $nested }
        }
        $includeTimeCache[$FilePath] = $newest
        return $newest
    } finally {
        [void]$Visiting.Remove($FilePath)
    }
}
$sources = @(Get-ChildItem -LiteralPath $shaderSource -File |
    Where-Object Extension -In '.hlsl', '.views', '.interface', '.cbvs', '.srvs', '.tsrvs', '.tuavs' |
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
        $visiting = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
        $includeUtc = Get-TransitiveIncludeUtc $source.FullName $visiting
        if ($output.Length -lt 32 -or $output.LastWriteTimeUtc -lt $source.LastWriteTimeUtc -or
            ($null -ne $includeUtc -and $output.LastWriteTimeUtc -lt $includeUtc)) {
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
$managed = -not $Dist
if ($managed) { $dist = New-NeoBuildPath $workspace $version $commit ($dirty.Count -gt 0) }
$release = Join-Path $dist $package
# A managed build appears in history only after all assets are complete.
$stageParent = if ($managed) { Split-Path -Parent $dist } else { $dist }
$stage = Join-Path $stageParent ('.release-' + [guid]::NewGuid().ToString('N') + '.part')
$payload = Join-Path $stage $package
$backup = Join-Path $stage 'previous'

$rootFiles = @('neovi.exe', 'neovi-launcher.exe', 'LICENSE', 'README.md', 'CHANGELOG.md')
$subfolders = @{
    'linux' = '^((setup|run|common)\.sh|README\.md)$'
    'scripts' = '^get-runtimes\.ps1$'
    'licenses' = '^(D3D12MA-(LICENSE|NOTICES)|VI-Ultrawide-CREDITS)\.txt$'
    'shader-replace' = '^[0-9a-f]{16}\.(compute|pixel|vertex|mesh)\.(dxil|views|interface|cbvs|srvs|tsrvs|tuavs)$'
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

    $entryNames = @('neovi.exe', 'neovi-launcher.exe') + @($copies.Keys) +
        @($shaderFiles.Keys | ForEach-Object { "shader-replace/$_" })
    $setup = $null
    $setupHash = $null
    $uninstallFiles = $null
    $makensisJob = $null
    $makensisLogDir = $null
    try {
        if ($makensis) {
            $nsi = Join-Path $repo 'packaging\windows\neovi-setup.nsi'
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
            $makensisLogDir = Join-Path ([IO.Path]::GetTempPath()) ('neovi-makensis-logs-' + [guid]::NewGuid().ToString('N'))
            New-Item -ItemType Directory -Path $makensisLogDir | Out-Null
            $makensisArgs = @(
                '/V2'
                "/DVERSION=$version"
                "/DPAYLOAD=$payload"
                "/DICON=$icon"
                "/DOUTFILE=$setup"
                "/DUNINSTALL_FILES=$uninstallFiles"
                $nsi
            )
            Write-Host 'Starting NSIS installer build in parallel with ZIP packaging...'
            $makensisJob = Start-BuildChild 'makensis' 'makensis' $makensis $repo @{} $makensisArgs $makensisLogDir
        }

        Add-Type -AssemblyName System.IO.Compression
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = Join-Path $stage $zipName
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

        if ($makensisJob) {
            $makensisJob.Proc.WaitForExit()
            Write-BuildChildLogs $makensisJob
            if ($makensisJob.Proc.ExitCode -ne 0) {
                throw "NSIS installer build failed with exit code $($makensisJob.Proc.ExitCode)."
            }
            if (-not (Test-Path -LiteralPath $setup -PathType Leaf) -or (Get-Item -LiteralPath $setup).Length -lt 1MB) {
                throw "NSIS installer '$setup' is missing or unexpectedly small."
            }
            $setupHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $setup).Hash.ToLowerInvariant()
            $sumLines.Add("$setupHash  $setupName")
        }
    } finally {
        if ($null -ne $makensisJob) {
            try {
                if (-not $makensisJob.Proc.HasExited) {
                    Stop-BuildChild $makensisJob
                }
            } catch {
                # Best-effort teardown so logs can still be flushed and stage can be deleted.
            }
            try {
                Write-BuildChildLogs $makensisJob
            } catch {
                Write-Warning "Could not read logs for $($makensisJob.Header): $_"
            }
        }
        if ($null -ne $makensisLogDir) {
            Remove-Item -LiteralPath $makensisLogDir -Recurse -Force -ErrorAction SilentlyContinue
        }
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
        checkoutId = $workspace.CheckoutId
        dirty = ($dirty.Count -gt 0)
        repackaged = [bool]$SkipBuild
        shaderCount = $shaderFiles.Count
        binaries = [ordered]@{
            core = [ordered]@{ name = 'neovi.exe'; sha256 = $coreHash }
            launcher = [ordered]@{ name = 'neovi-launcher.exe'; sha256 = $launcherHash }
        }
        artifacts = $artifacts
    }
    $manifestPath = Join-Path $stage 'release-manifest.json'
    [IO.File]::WriteAllText($manifestPath, (($manifest | ConvertTo-Json -Depth 5) + "`n"), $utf8NoBom)

    if (-not $AllowDirty) {
        $endCommit = & git -C $repo rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $endCommit -ne $commit) { throw 'HEAD changed while packaging.' }
        $endStatus = & git -C $repo status --porcelain=v1 --untracked-files=all
        if ($LASTEXITCODE -ne 0 -or (Compare-Object @($status | Where-Object { $_ }) @($endStatus | Where-Object { $_ }))) {
            throw 'The source checkout changed while packaging.'
        }
    }
    if ($managed) {
        if ($makensis) { [IO.File]::Delete($uninstallFiles) }
        [IO.Directory]::Move($stage, $dist)
    } else {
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
    }
} finally {
    $preserveBackup = (Test-Path -LiteralPath $backup) -and -not (Test-Path -LiteralPath $release)
    if ($preserveBackup) {
        Write-Warning "The previous release folder is still at '$backup'."
    } else {
        Remove-NeoStage $stageParent $stage
    }
}
if ($null -ne $OutputDirectory) { $OutputDirectory.Value = $dist }

$installerNote = if ($makensis) { ", $(Join-Path $dist $setupName)" } else { '' }
Write-Host "Wrote $(Join-Path $dist $zipName)$installerNote and SHA256SUMS.txt: v$version, build $buildId ($($shaderFiles.Count) shader files)."

if ($Install) {
    . (Join-Path $PSScriptRoot 'lib\packages.ps1')
    . (Join-Path $PSScriptRoot 'lib\install.ps1')
    Set-NeoInstall $workspace $dist
}
