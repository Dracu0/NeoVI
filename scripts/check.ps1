#requires -Version 5.1

<#
.SYNOPSIS
Runs the local runtime and launcher checks without packaging or launching the game.
.PARAMETER Scope
Runtime runs the core library and CLI tests. Launcher builds the UI and tests
the Tauri workspace. Full (the default) runs both.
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
    [switch]$ForcePnpmInstall,
    [switch]$NoNextest,
    [switch]$NoSccache
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Set-ProcessEnvironmentVariable([string]$Name, $Value) {
    if ($null -eq $Value) {
        Remove-Item -LiteralPath "Env:$Name" -ErrorAction SilentlyContinue
    } else {
        [Environment]::SetEnvironmentVariable($Name, [string]$Value, 'Process')
    }
}

function Find-Sccache {
    $command = Get-Command -Name sccache.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return $command.Source }
    return $null
}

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

    Invoke-Check $Program ($PrefixArgs + @('install', '--frozen-lockfile'))
    if (Test-Path -LiteralPath $nodeModules -PathType Container) {
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [IO.File]::WriteAllText($stampFile, "$lockHash`n", $utf8NoBom)
    }
}

$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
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

Push-Location -LiteralPath $repo
try {
    $cargoPrefix = @()
    if ($NoSccache) {
        Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $null
        Set-ProcessEnvironmentVariable 'CARGO_BUILD_RUSTC_WRAPPER' $null
        # TOML single-quoted empty string survives Windows PowerShell 5.1 argument quoting.
        $cargoPrefix = @('--config', "build.rustc-wrapper=''")
    } elseif (-not $env:RUSTC_WRAPPER -and -not $env:CARGO_BUILD_RUSTC_WRAPPER) {
        $sccache = Find-Sccache
        if ($sccache) {
            Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $sccache
            Write-Host "Using sccache wrapper: $sccache"
        }
    }

    if ($Scope -ne 'Launcher') {
        $runtimeCrates = @(
            '-p', 'larp-core', '-p', 'larp-loader', '-p', 'larp-pipeline', '-p', 'larp-formats',
            '-p', 'larp-deflate', '-p', 'larp-opus',
            '-p', 'larp-gpu', '-p', 'larp-shader', '-p', 'larp-hle', '-p', 'larp-game', '-p', 'larp-ultrawide'
        )
        if ($useNextest) {
            # Workspace crates and apps contain no doc-tests (only ```text documentation blocks),
            # and library checks already scope to --lib.
            Invoke-Check $cargo ($cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass', '--lib') + $runtimeCrates)
            Invoke-Check $cargo ($cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass', '-p', 'larp'))
        } else {
            Invoke-Check $cargo ($cargoPrefix + @('test', '--locked', '--lib') + $runtimeCrates)
            Invoke-Check $cargo ($cargoPrefix + @('test', '--locked', '-p', 'larp'))
        }
    }

    if ($Scope -ne 'Runtime') {
        $launcherDir = Join-Path $repo 'launcher'
        Set-Location -LiteralPath $launcherDir
        $pnpm = Get-Command pnpm -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        $prefix = @()
        if (-not $pnpm) {
            $pnpm = Get-Command corepack -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $pnpm) { throw 'Launcher checks require pnpm or Corepack on PATH.' }
            $prefix = @('pnpm')
        }

        # Corepack shims can otherwise add packageManager to package.json.
        $autoPin = [Environment]::GetEnvironmentVariable('COREPACK_ENABLE_AUTO_PIN', 'Process')
        try {
            Set-ProcessEnvironmentVariable 'COREPACK_ENABLE_AUTO_PIN' '0'
            Invoke-PnpmInstallIfNeeded $launcherDir $pnpm.Source $prefix -Force:$ForcePnpmInstall
            Invoke-Check $pnpm.Source ($prefix + @('run', 'test'))
            # Tauri embeds this output. Reject a skipped build even on a warm checkout.
            $index = Join-Path $PWD 'dist\index.html'
            $previous = [IO.File]::GetLastWriteTimeUtc($index)
            Invoke-Check $pnpm.Source ($prefix + @('run', 'build'))
            $built = Get-Item -LiteralPath $index
            if ($built.PSIsContainer -or $built.Length -eq 0 -or $built.LastWriteTimeUtc -eq $previous) {
                throw "The frontend build did not regenerate $index."
            }
        } finally {
            Set-ProcessEnvironmentVariable 'COREPACK_ENABLE_AUTO_PIN' $autoPin
        }

        Set-Location -LiteralPath (Join-Path $repo 'launcher\src-tauri')
        if ($useNextest) {
            Invoke-Check $cargo ($cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass'))
        } else {
            Invoke-Check $cargo ($cargoPrefix + @('test', '--locked'))
        }
    }
} finally {
    Pop-Location
    Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $prevRustcWrapper
    Set-ProcessEnvironmentVariable 'CARGO_BUILD_RUSTC_WRAPPER' $prevCargoBuildWrapper
}
Write-Host "$Scope checks passed."
