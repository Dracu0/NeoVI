#requires -Version 5.1

<#
.SYNOPSIS
Runs the local runtime and launcher checks without packaging or launching the game.
.PARAMETER Scope
Runtime runs the core library and CLI tests. Launcher builds the UI and tests
the Tauri workspace. Full (the default) runs both.
.PARAMETER TargetDir
Override the checkout-specific Cargo cache directory.
.PARAMETER ForcePnpmInstall
Re-runs pnpm install --frozen-lockfile even when launcher/pnpm-lock.yaml and node_modules match the cached hash.
.PARAMETER NoNextest
Uses classic cargo test even if cargo-nextest is installed on PATH.
.PARAMETER NoSccache
Disables sccache (clears RUSTC_WRAPPER and CARGO_BUILD_RUSTC_WRAPPER during checks).
.EXAMPLE
.\scripts\check.ps1 -Scope Runtime
.EXAMPLE
.\scripts\check.ps1 -Scope Launcher
#>
[CmdletBinding()]
param(
    [ValidateSet('Runtime', 'Launcher', 'Full')]
    [string]$Scope = 'Full',
    [string]$TargetDir = $env:CARGO_TARGET_DIR,
    [switch]$ForcePnpmInstall,
    [switch]$NoNextest,
    [switch]$NoSccache
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot 'lib\toolchain.ps1')

function Invoke-Check([string]$Program, [string[]]$Arguments) {
    Write-Host "[$PWD] $Program $($Arguments -join ' ')"
    # Windows PowerShell treats redirected native progress on stderr as errors.
    # Clear the previous status so a process that fails to start cannot pass.
    $ErrorActionPreference = 'Continue'
    $global:LASTEXITCODE = $null
    & $Program @Arguments
    if ($null -eq $global:LASTEXITCODE) { throw "Could not run $Program." }
    if ($global:LASTEXITCODE -ne 0) {
        throw "$Program $($Arguments -join ' ') failed with exit code $global:LASTEXITCODE."
    }
}

$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
. (Join-Path $PSScriptRoot 'lib\workspace.ps1')
$workspace = Get-NeoWorkspace $repo $TargetDir
$prevTarget = $env:CARGO_TARGET_DIR
$prevBuildTarget = $env:NEOVI_BUILD_TARGET
$cargoCmd = Get-Command cargo -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $cargoCmd) { throw 'Cargo could not be found on PATH.' }
$cargo = $cargoCmd.Source
$nextestCmd = if (-not $NoNextest) {
    Get-Command cargo-nextest -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
} else {
    $null
}
$useNextest = ($null -ne $nextestCmd)

$global:LASTEXITCODE = 0
& (Join-Path $PSScriptRoot 'set-version.ps1') -Check -RepoRoot $repo
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw 'Version alignment check failed.' }

$prevRustcWrapper = [Environment]::GetEnvironmentVariable('RUSTC_WRAPPER', 'Process')
$prevCargoBuildWrapper = [Environment]::GetEnvironmentVariable('CARGO_BUILD_RUSTC_WRAPPER', 'Process')
$prevCargoIncremental = [Environment]::GetEnvironmentVariable('CARGO_INCREMENTAL', 'Process')

Push-Location -LiteralPath $repo
try {
    $env:CARGO_TARGET_DIR = $workspace.Target
    $env:NEOVI_BUILD_TARGET = $workspace.Target
    $cargoPrefix = @()
    $sccacheActive = $false
    if ($NoSccache) {
        Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $null
        Set-ProcessEnvironmentVariable 'CARGO_BUILD_RUSTC_WRAPPER' $null
        # TOML single-quoted empty string survives Windows PowerShell 5.1 argument quoting.
        $cargoPrefix = @('--config', "build.rustc-wrapper=''")
    } elseif ($env:RUSTC_WRAPPER -or $env:CARGO_BUILD_RUSTC_WRAPPER) {
        $activeWrapper = if ($env:RUSTC_WRAPPER) { $env:RUSTC_WRAPPER } else { $env:CARGO_BUILD_RUSTC_WRAPPER }
        $sccacheActive = ($activeWrapper -match '(?i)sccache')
    } else {
        $sccache = Find-Sccache
        if ($sccache) {
            Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $sccache
            $sccacheActive = $true
            Write-Host "Using sccache wrapper: $sccache"
        }
    }
    if ($sccacheActive -and -not $prevCargoIncremental) {
        # sccache skips incremental rustc invocations; disable incremental during full check runs so lib crates hit the cache.
        Set-ProcessEnvironmentVariable 'CARGO_INCREMENTAL' '0'
    }

    if ($Scope -ne 'Launcher') {
        # Run the full workspace in one unified Cargo invocation so shared proc-macro/syn
        # feature graphs (e.g. clap_derive via `larp` + `thiserror` across `crates/*`)
        # are resolved once instead of recompiling the workspace twice.
        if ($useNextest) {
            Invoke-Check $cargo ($cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass', '--workspace', '--lib', '--bins', '--tests'))
        } else {
            Invoke-Check $cargo ($cargoPrefix + @('test', '--locked', '--workspace', '--lib', '--bins', '--tests'))
        }
    }

    if ($Scope -ne 'Runtime') {
        $launcherDir = Join-Path $repo 'launcher'
        Set-Location -LiteralPath $launcherDir
        $pnpm = @(Find-Pnpm)
        if (-not $pnpm -or -not $pnpm[0]) { throw 'Launcher checks require pnpm or Corepack on PATH.' }
        $pnpmExe = $pnpm[0]
        $prefix = @($pnpm | Select-Object -Skip 1)

        # Corepack shims can otherwise add packageManager to package.json.
        $autoPin = [Environment]::GetEnvironmentVariable('COREPACK_ENABLE_AUTO_PIN', 'Process')
        try {
            Set-ProcessEnvironmentVariable 'COREPACK_ENABLE_AUTO_PIN' '0'
            Invoke-PnpmInstallIfNeeded $launcherDir $pnpmExe $prefix -Force:$ForcePnpmInstall
            Invoke-Check $pnpmExe ($prefix + @('run', 'test'))
            # Tauri embeds this output. Reject a skipped build even on a warm checkout.
            $index = Join-Path $PWD 'dist\index.html'
            $previous = [IO.File]::GetLastWriteTimeUtc($index)
            Invoke-Check $pnpmExe ($prefix + @('run', 'build'))
            $built = Get-Item -LiteralPath $index
            if ($built.PSIsContainer -or $built.Length -eq 0 -or $built.LastWriteTimeUtc -eq $previous) {
                throw "The frontend build did not regenerate $index."
            }
        } finally {
            Set-ProcessEnvironmentVariable 'COREPACK_ENABLE_AUTO_PIN' $autoPin
        }

        $env:CARGO_TARGET_DIR = Join-Path $workspace.Target 'launcher'
        Set-Location -LiteralPath (Join-Path $repo 'launcher\src-tauri')
        if ($useNextest) {
            Invoke-Check $cargo ($cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass'))
        } else {
            Invoke-Check $cargo ($cargoPrefix + @('test', '--locked'))
        }
    }
} finally {
    Pop-Location
    Set-ProcessEnvironmentVariable 'CARGO_TARGET_DIR' $prevTarget
    Set-ProcessEnvironmentVariable 'NEOVI_BUILD_TARGET' $prevBuildTarget
    Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $prevRustcWrapper
    Set-ProcessEnvironmentVariable 'CARGO_BUILD_RUSTC_WRAPPER' $prevCargoBuildWrapper
    Set-ProcessEnvironmentVariable 'CARGO_INCREMENTAL' $prevCargoIncremental
}
Write-Host "$Scope checks passed."
