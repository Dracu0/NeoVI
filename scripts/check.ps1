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

function Format-ProcessArgument([string]$Argument) {
    if ($Argument.Length -eq 0) {
        return '""'
    }
    if ($Argument -notmatch '[\s"]') {
        return $Argument
    }
    # Escape backslashes before quotes and trailing backslashes before the closing quote.
    $escaped = $Argument -replace '(\\*)"', '$1$1\"'
    $escaped = $escaped -replace '(\\+)$', '$1$1'
    return '"' + $escaped + '"'
}

function Join-ProcessArguments([string[]]$Arguments) {
    return (@($Arguments | ForEach-Object { Format-ProcessArgument $_ }) -join ' ')
}

function Start-CheckProcess(
    [string]$FilePath,
    [string[]]$Arguments,
    [string]$WorkingDirectory,
    [string]$StdoutPath,
    [string]$StderrPath
) {
    $argumentString = Join-ProcessArguments $Arguments
    Write-Host "[$WorkingDirectory] $FilePath $argumentString"
    $startParams = @{
        FilePath               = $FilePath
        WorkingDirectory       = $WorkingDirectory
        RedirectStandardOutput = $StdoutPath
        RedirectStandardError  = $StderrPath
        NoNewWindow            = $true
        PassThru               = $true
    }
    if ($argumentString.Length -gt 0) {
        $startParams['ArgumentList'] = $argumentString
    }
    $proc = Start-Process @startParams
    if (-not $proc) {
        throw "Could not start $FilePath."
    }
    # Force handle acquisition immediately so Windows PowerShell 5.1 populates ExitCode after WaitForExit().
    $null = $proc.Handle
    return $proc
}

function Write-CheckLog([string]$Header, [string]$StdoutPath, [string]$StderrPath) {
    Write-Host "=== $Header ==="
    foreach ($logPath in @($StdoutPath, $StderrPath)) {
        if (-not (Test-Path -LiteralPath $logPath -PathType Leaf)) { continue }
        $content = [IO.File]::ReadAllText($logPath)
        if ($content.Length -eq 0) { continue }
        if ($content.EndsWith("`n")) {
            Write-Host $content -NoNewline
        } else {
            Write-Host $content
        }
    }
}

$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
. (Join-Path $PSScriptRoot 'lib\workspace.ps1')
$workspace = Get-NeoWorkspace $repo $TargetDir
$prevTarget = $env:CARGO_TARGET_DIR
$prevBuildTarget = $env:NEOVI_BUILD_TARGET
$prevLauncherTarget = [Environment]::GetEnvironmentVariable('NEOVI_LAUNCHER_TARGET_DIR', 'Process')
$launcherTargetDir = if (-not [string]::IsNullOrWhiteSpace($prevLauncherTarget)) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($prevLauncherTarget)
} else {
    Join-Path $workspace.Target 'launcher'
}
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
$prevCargoBuildJobs = [Environment]::GetEnvironmentVariable('CARGO_BUILD_JOBS', 'Process')

Push-Location -LiteralPath $repo
try {
    $env:CARGO_TARGET_DIR = $workspace.Target
    $env:NEOVI_BUILD_TARGET = $workspace.Target
    if (-not [string]::IsNullOrWhiteSpace($prevLauncherTarget)) {
        $env:NEOVI_LAUNCHER_TARGET_DIR = $launcherTargetDir
    }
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

    # Run the full workspace in one unified Cargo invocation so shared proc-macro/syn
    # feature graphs (e.g. clap_derive via `larp` + `thiserror` across `crates/*`)
    # are resolved once instead of recompiling the workspace twice.
    $runtimeArgs = if ($useNextest) {
        $cargoPrefix + @('nextest', 'run', '--locked', '--no-tests=pass', '--workspace', '--lib', '--bins', '--tests')
    } else {
        $cargoPrefix + @('test', '--locked', '--workspace', '--lib', '--bins', '--tests')
    }

    if ($Scope -eq 'Full') {
        $powershellExe = Join-Path $PSHOME 'powershell.exe'
        if (-not (Test-Path -LiteralPath $powershellExe -PathType Leaf)) {
            $powershellCmd = Get-Command powershell.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $powershellCmd) { throw 'powershell.exe could not be found.' }
            $powershellExe = $powershellCmd.Source
        }

        $launcherArgs = @(
            '-NoProfile',
            '-ExecutionPolicy', 'Bypass',
            '-File', $PSCommandPath,
            '-Scope', 'Launcher',
            '-TargetDir', $workspace.Target
        )
        if ($ForcePnpmInstall) { $launcherArgs += '-ForcePnpmInstall' }
        if ($NoNextest) { $launcherArgs += '-NoNextest' }
        if ($NoSccache) { $launcherArgs += '-NoSccache' }

        $logDir = Join-Path ([IO.Path]::GetTempPath()) ('neovi-check-' + [guid]::NewGuid().ToString('N'))
        [void][IO.Directory]::CreateDirectory($logDir)
        $runtimeStdout = Join-Path $logDir 'runtime.stdout.log'
        $runtimeStderr = Join-Path $logDir 'runtime.stderr.log'
        $launcherStdout = Join-Path $logDir 'launcher.stdout.log'
        $launcherStderr = Join-Path $logDir 'launcher.stderr.log'
        $runtimeProc = $null
        $launcherProc = $null
        try {
            $capJobs = ([Environment]::ProcessorCount -le 4) -and [string]::IsNullOrWhiteSpace($prevCargoBuildJobs)
            try {
                if ($capJobs) { Set-ProcessEnvironmentVariable 'CARGO_BUILD_JOBS' '3' }
                $runtimeProc = Start-CheckProcess -FilePath $cargo -Arguments $runtimeArgs -WorkingDirectory $repo -StdoutPath $runtimeStdout -StderrPath $runtimeStderr
                if ($capJobs) { Set-ProcessEnvironmentVariable 'CARGO_BUILD_JOBS' '2' }
                $launcherProc = Start-CheckProcess -FilePath $powershellExe -Arguments $launcherArgs -WorkingDirectory $repo -StdoutPath $launcherStdout -StderrPath $launcherStderr
            } finally {
                Set-ProcessEnvironmentVariable 'CARGO_BUILD_JOBS' $prevCargoBuildJobs
            }
            $runtimeProc.WaitForExit()
            $launcherProc.WaitForExit()
            $runtimeExit = $runtimeProc.ExitCode
            $launcherExit = $launcherProc.ExitCode
            $failures = @()
            if ($null -eq $runtimeExit -or $runtimeExit -ne 0) {
                $failures += "Runtime checks failed with exit code $runtimeExit."
            }
            if ($null -eq $launcherExit -or $launcherExit -ne 0) {
                $failures += "Launcher checks failed with exit code $launcherExit."
            }
            if ($failures.Count -gt 0) {
                throw ($failures -join ' ')
            }
        } finally {
            foreach ($proc in @($runtimeProc, $launcherProc)) {
                if ($null -ne $proc) {
                    if (-not $proc.HasExited) { $proc.WaitForExit() }
                    $proc.Dispose()
                }
            }
            Write-CheckLog -Header 'Runtime checks' -StdoutPath $runtimeStdout -StderrPath $runtimeStderr
            Write-CheckLog -Header 'Launcher checks' -StdoutPath $launcherStdout -StderrPath $launcherStderr
            if (Test-Path -LiteralPath $logDir) {
                Remove-Item -LiteralPath $logDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    } elseif ($Scope -eq 'Runtime') {
        Invoke-Check $cargo $runtimeArgs
    } else {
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

        $env:CARGO_TARGET_DIR = $launcherTargetDir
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
    Set-ProcessEnvironmentVariable 'NEOVI_LAUNCHER_TARGET_DIR' $prevLauncherTarget
    Set-ProcessEnvironmentVariable 'RUSTC_WRAPPER' $prevRustcWrapper
    Set-ProcessEnvironmentVariable 'CARGO_BUILD_RUSTC_WRAPPER' $prevCargoBuildWrapper
    Set-ProcessEnvironmentVariable 'CARGO_INCREMENTAL' $prevCargoIncremental
    Set-ProcessEnvironmentVariable 'CARGO_BUILD_JOBS' $prevCargoBuildJobs
}
Write-Host "$Scope checks passed."
