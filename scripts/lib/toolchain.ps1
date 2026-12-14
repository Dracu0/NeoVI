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

function Find-Pnpm {
    $command = Get-Command -Name pnpm -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($command) { return @($command.Source) }

    # Corepack's shim can fail against native pnpm v12 layouts; prefer the cached binary directly.
    if ($env:LOCALAPPDATA) {
        $corepackPnpm = Join-Path $env:LOCALAPPDATA 'node\corepack\v1\pnpm'
        if (Test-Path -LiteralPath $corepackPnpm -PathType Container) {
            $versions = @(Get-ChildItem -LiteralPath $corepackPnpm -Directory -ErrorAction SilentlyContinue |
                Sort-Object {
                    $parsed = $null
                    if ([version]::TryParse($_.Name, [ref]$parsed)) { $parsed } else { [version]'0.0' }
                } -Descending)
            foreach ($version in $versions) {
                $candidate = Join-Path $version.FullName 'pnpm.cmd'
                if (Test-Path -LiteralPath $candidate -PathType Leaf) { return @($candidate) }
            }
        }
    }

    $corepack = Get-Command -Name corepack -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($corepack) { return @($corepack.Source, 'pnpm') }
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
        $global:LASTEXITCODE = $null
        & $Command
        if ($null -eq $LASTEXITCODE) { throw "Could not start build command in '$Dir'." }
        if ($LASTEXITCODE -ne 0) { throw "Build step in '$Dir' failed with exit code $LASTEXITCODE." }
    } finally {
        Pop-Location
        foreach ($name in $previous.Keys) {
            Set-ProcessEnvironmentVariable $name $previous[$name]
        }
    }
}
