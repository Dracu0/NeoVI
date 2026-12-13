#requires -Version 5.1

<#
.SYNOPSIS
Checks and configures the Windows x64 NeoVI build environment (sccache, cargo-nextest, rust-lld/lld-link, and Windows Defender exclusions).
.DESCRIPTION
Inspects local developer tooling for NeoVI builds without requiring administrator elevation.
When run with no action switches, prints the status of sccache, cargo-nextest, rustup's bundled
LLVM linkers (`rust-lld.exe` and `gcc-ld\lld-link.exe`), `%USERPROFILE%\.cargo\config.toml`,
and Windows Defender exclusion paths.

Action switches can be combined:
- -InstallTools: Downloads and SHA256-verifies official Windows x64 `sccache` and `cargo-nextest`
  releases into `%USERPROFILE%\.cargo\bin`.
- -ConfigureCargo: Creates or updates `%USERPROFILE%\.cargo\config.toml` with
  `rustc-wrapper = "sccache"` and `linker = "rust-lld"` under `[target.x86_64-pc-windows-msvc]`.
- -AddDefenderExclusions: When run in an elevated Administrator PowerShell, adds Windows Defender
  exclusions for the repo directory, Cargo target directory, `%USERPROFILE%\.cargo`, and
  `%LOCALAPPDATA%\Mozilla\sccache`. When not elevated, never triggers UAC; instead prints the
  exact copy-pasteable elevated PowerShell command.
.PARAMETER TargetDir
Cargo target directory to exclude from Windows Defender. Defaults to `$env:CARGO_TARGET_DIR`,
then an existing sibling `..\target` directory (outer workspace target), otherwise `<repo>\target`.
.PARAMETER InstallTools
Download and install `sccache` and `cargo-nextest` into `%USERPROFILE%\.cargo\bin`.
.PARAMETER ConfigureCargo
Write or update `%USERPROFILE%\.cargo\config.toml` for `sccache` and `rust-lld`.
.PARAMETER AddDefenderExclusions
Apply Windows Defender exclusions if elevated, or print the elevated command if not elevated.
.PARAMETER Help
Show detailed script help.
.EXAMPLE
.\scripts\setup-build-env.ps1
.EXAMPLE
.\scripts\setup-build-env.ps1 -InstallTools -ConfigureCargo -AddDefenderExclusions
#>
[CmdletBinding()]
param(
    [string]$TargetDir = $env:CARGO_TARGET_DIR,
    [switch]$InstallTools,
    [switch]$ConfigureCargo,
    [switch]$AddDefenderExclusions,
    [switch]$Help
)

$ErrorActionPreference = 'Stop'
if ($Help) {
    Get-Help $PSCommandPath -Detailed
    return
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Resolve-FullPath([string]$Path) {
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
}

function Resolve-RepoRoot {
    return (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
}

function Resolve-TargetDir([string]$RepoRoot, [string]$RequestedTargetDir) {
    if ($RequestedTargetDir) {
        return (Resolve-FullPath $RequestedTargetDir)
    }
    $outerTarget = Join-Path (Split-Path -Parent $RepoRoot) 'target'
    if (Test-Path -LiteralPath $outerTarget -PathType Container) {
        return (Resolve-FullPath $outerTarget)
    }
    return (Resolve-FullPath (Join-Path $RepoRoot 'target'))
}

function Get-RustcSysroot {
    $rustc = Get-Command rustc.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $rustc) {
        return $null
    }
    return (Get-NativeCommandOutput $rustc.Source @('--print', 'sysroot'))
}

function Get-NativeCommandOutput([string]$Executable, [string[]]$Arguments) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = @(& $Executable @Arguments 2>&1)
        if ($LASTEXITCODE -eq 0 -and $output.Count -gt 0) {
            return ($output[0].ToString().Trim())
        }
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prev
    }
    return $null
}

function Find-CargoTool([string]$ExeName, [string]$CargoBinDir) {
    $cmd = Get-Command $ExeName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) {
        return [ordered]@{
            Found  = $true
            OnPath = $true
            Path   = $cmd.Source
        }
    }
    $fallback = Join-Path $CargoBinDir $ExeName
    if (Test-Path -LiteralPath $fallback -PathType Leaf) {
        return [ordered]@{
            Found  = $true
            OnPath = $false
            Path   = $fallback
        }
    }
    return [ordered]@{
        Found  = $false
        OnPath = $false
        Path   = $fallback
    }
}

function Get-LatestReleaseAssets([string]$OwnerRepo) {
    $gh = Get-Command gh.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($gh) {
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $json = & $gh.Source release view --repo $OwnerRepo --json tagName,assets 2>$null
            if ($LASTEXITCODE -eq 0 -and $json) {
                $parsed = $json | ConvertFrom-Json
                return [ordered]@{
                    TagName = $parsed.tagName
                    Assets  = @($parsed.assets | ForEach-Object {
                        [ordered]@{ Name = $_.name; Url = $_.url }
                    })
                    UseGh   = $true
                }
            }
        } finally {
            $ErrorActionPreference = $prev
        }
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $headers = @{ 'User-Agent' = 'NeoVI-setup-build-env' }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$OwnerRepo/releases/latest" -Headers $headers
    return [ordered]@{
        TagName = $release.tag_name
        Assets  = @($release.assets | ForEach-Object {
            [ordered]@{ Name = $_.name; Url = $_.browser_download_url }
        })
        UseGh   = $false
    }
}

function Save-ReleaseAsset([string]$OwnerRepo, [string]$TagName, [hashtable]$Asset, [bool]$UseGh, [string]$DestinationDir) {
    $destFile = Join-Path $DestinationDir $Asset.Name
    if ($UseGh) {
        $gh = (Get-Command gh.exe -CommandType Application | Select-Object -First 1).Source
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $gh release download $TagName --repo $OwnerRepo --pattern $Asset.Name --dir $DestinationDir --clobber | Out-Null
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $destFile -PathType Leaf)) {
                throw "gh release download failed for $($Asset.Name) in $OwnerRepo ($TagName)."
            }
        } finally {
            $ErrorActionPreference = $prev
        }
        return $destFile
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $headers = @{ 'User-Agent' = 'NeoVI-setup-build-env' }
    Invoke-WebRequest -Uri $Asset.Url -OutFile $destFile -Headers $headers -UseBasicParsing
    return $destFile
}

function Assert-Sha256Match([string]$ArchivePath, [string]$ShaFilePath, [string]$AssetName) {
    $actual = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $lines = (Get-Content -LiteralPath $ShaFilePath -Raw) -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 }
    $matchedLine = $lines | Where-Object { $_ -match [regex]::Escape($AssetName) } | Select-Object -First 1
    if (-not $matchedLine -and $lines.Count -eq 1) {
        $matchedLine = $lines[0]
    }
    if (-not $matchedLine) {
        throw "Could not find checksum entry for '$AssetName' in '$ShaFilePath'."
    }
    $expected = ($matchedLine.Trim() -split '\s+')[0].ToLowerInvariant()
    if ($expected -notmatch '^[0-9a-f]{64}$') {
        throw "Unexpected SHA256 format in '$ShaFilePath': '$matchedLine'."
    }
    if ($actual -ne $expected) {
        throw "SHA256 mismatch for '$AssetName': expected $expected, got $actual."
    }
}

function Install-CargoZipTool(
    [string]$OwnerRepo,
    [string]$ZipPattern,
    [string]$ShaPattern,
    [string]$ExeName,
    [string]$CargoBinDir
) {
    $release = Get-LatestReleaseAssets $OwnerRepo
    $zipAsset = $release.Assets | Where-Object { $_.Name -match $ZipPattern } | Select-Object -First 1
    $shaAsset = $release.Assets | Where-Object { $_.Name -match $ShaPattern } | Select-Object -First 1
    if (-not $zipAsset -or -not $shaAsset) {
        throw "Could not locate release zip/sha256 assets for $OwnerRepo ($($release.TagName))."
    }

    $tmp = Join-Path $env:TEMP ('neovi-tool-' + [guid]::NewGuid().ToString('N'))
    [void][IO.Directory]::CreateDirectory($tmp)
    try {
        Write-Host "Downloading $($zipAsset.Name) ($OwnerRepo $($release.TagName))..."
        $zipPath = Save-ReleaseAsset $OwnerRepo $release.TagName $zipAsset $release.UseGh $tmp
        $shaPath = Save-ReleaseAsset $OwnerRepo $release.TagName $shaAsset $release.UseGh $tmp
        Assert-Sha256Match $zipPath $shaPath $zipAsset.Name

        $extractDir = Join-Path $tmp 'extract'
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
        $exe = Get-ChildItem -LiteralPath $extractDir -Filter $ExeName -Recurse -File | Select-Object -First 1
        if (-not $exe) {
            throw "Extracted archive '$($zipAsset.Name)' did not contain '$ExeName'."
        }

        if ($ExeName -eq 'sccache.exe') {
            $existing = Get-Command sccache.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($existing) {
                $prev = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                try { & $existing.Source --stop-server *> $null } finally { $ErrorActionPreference = $prev }
            }
        }

        [void][IO.Directory]::CreateDirectory($CargoBinDir)
        $dest = Join-Path $CargoBinDir $ExeName
        Copy-Item -LiteralPath $exe.FullName -Destination $dest -Force
        Write-Host "Installed $ExeName -> $dest"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Set-TomlSectionKey(
    [System.Collections.Generic.List[string]]$Lines,
    [string]$SectionRegex,
    [string]$SectionHeader,
    [string]$KeyName,
    [string]$ValueLiteral
) {
    $secStart = -1
    $secEnd = $Lines.Count
    for ($i = 0; $i -lt $Lines.Count; $i++) {
        $trimmed = $Lines[$i].Trim()
        if ($trimmed -match '^\[') {
            if ($secStart -ge 0) {
                $secEnd = $i
                break
            }
            if ($trimmed -match $SectionRegex) {
                $secStart = $i
            }
        }
    }

    $assignment = "$KeyName = $ValueLiteral"
    if ($secStart -lt 0) {
        if ($Lines.Count -gt 0 -and $Lines[$Lines.Count - 1].Trim().Length -gt 0) {
            $Lines.Add('')
        }
        $Lines.Add($SectionHeader)
        $Lines.Add($assignment)
        return
    }

    $keyPattern = '^\s*' + [regex]::Escape($KeyName) + '\s*='
    for ($i = $secStart + 1; $i -lt $secEnd; $i++) {
        if ($Lines[$i] -match $keyPattern) {
            $Lines[$i] = $assignment
            return
        }
    }

    $insertAt = $secEnd
    while ($insertAt -gt ($secStart + 1) -and $Lines[$insertAt - 1].Trim().Length -eq 0) {
        $insertAt--
    }
    $Lines.Insert($insertAt, $assignment)
}

function Update-UserCargoConfig([string]$ConfigPath) {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $ConfigPath))
    $lines = New-Object System.Collections.Generic.List[string]
    if (Test-Path -LiteralPath $ConfigPath -PathType Leaf) {
        $raw = [IO.File]::ReadAllText($ConfigPath, [Text.Encoding]::UTF8)
        foreach ($line in ($raw -split "`r?`n")) {
            $lines.Add($line)
        }
        while ($lines.Count -gt 0 -and $lines[$lines.Count - 1].Length -eq 0) {
            $lines.RemoveAt($lines.Count - 1)
        }
    } else {
        $lines.Add('# Machine-local Cargo defaults (managed via NeoVI scripts/setup-build-env.ps1).')
    }

    Set-TomlSectionKey $lines '^\[\s*build\s*\]' '[build]' 'rustc-wrapper' '"sccache"'
    # Stock rustc resolves `rust-lld` from `<sysroot>\lib\rustlib\<host>\bin` and
    # passes `-flavor link`, whereas `gcc-ld\lld-link.exe` rejects `-flavor link`.
    Set-TomlSectionKey $lines '^\[\s*target\.(?:''|")?x86_64-pc-windows-msvc(?:''|")?\s*\]' '[target.x86_64-pc-windows-msvc]' 'linker' '"rust-lld"'

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText($ConfigPath, (($lines -join "`r`n") + "`r`n"), $utf8NoBom)
    Write-Host "Configured $ConfigPath (rustc-wrapper = `"sccache`", x86_64-pc-windows-msvc linker = `"rust-lld`")."
}

function Get-DefenderExclusionPaths([string]$RepoRoot, [string]$ResolvedTargetDir) {
    $cargoHome = if ($env:CARGO_HOME) { Resolve-FullPath $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
    $sccacheDir = if ($env:SCCACHE_DIR) { Resolve-FullPath $env:SCCACHE_DIR } else { Join-Path $env:LOCALAPPDATA 'Mozilla\sccache' }

    $ordered = New-Object System.Collections.Generic.List[string]
    foreach ($candidate in @($RepoRoot, $ResolvedTargetDir, $cargoHome, $sccacheDir)) {
        if (-not $candidate) { continue }
        $normalized = $candidate.TrimEnd('\')
        $already = $false
        foreach ($item in $ordered) {
            if ($item.Equals($normalized, [StringComparison]::OrdinalIgnoreCase)) {
                $already = $true
                break
            }
        }
        if (-not $already) {
            $ordered.Add($normalized)
        }
    }
    return @($ordered)
}

function Format-ElevatedDefenderCommand([string[]]$Paths) {
    $quoted = $Paths | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }
    return "Add-MpPreference -ExclusionPath @($($quoted -join ', '))"
}

function Invoke-DefenderExclusions([string[]]$Paths) {
    $elevatedCmd = Format-ElevatedDefenderCommand $Paths
    if (-not (Test-IsAdministrator)) {
        Write-Host ''
        Write-Host 'Windows Defender exclusions require an elevated Administrator PowerShell.'
        Write-Host 'Run the following command in an Administrator PowerShell window:'
        Write-Host "  $elevatedCmd"
        return
    }

    if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {
        Write-Warning 'Add-MpPreference cmdlet is unavailable on this system; skipping Windows Defender exclusions.'
        return
    }

    Add-MpPreference -ExclusionPath $Paths
    Write-Host 'Added Windows Defender exclusions:'
    foreach ($path in $Paths) {
        Write-Host "  $path"
    }
}

$repoRoot = Resolve-RepoRoot
$resolvedTargetDir = Resolve-TargetDir $repoRoot $TargetDir
$cargoHome = if ($env:CARGO_HOME) { Resolve-FullPath $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$cargoBinDir = Join-Path $cargoHome 'bin'
$userCargoConfig = Join-Path $cargoHome 'config.toml'
$exclusionPaths = Get-DefenderExclusionPaths $repoRoot $resolvedTargetDir

if ($InstallTools) {
    Install-CargoZipTool `
        -OwnerRepo 'mozilla/sccache' `
        -ZipPattern '^sccache-v.+-x86_64-pc-windows-msvc\.zip$' `
        -ShaPattern '^sccache-v.+-x86_64-pc-windows-msvc\.zip\.sha256$' `
        -ExeName 'sccache.exe' `
        -CargoBinDir $cargoBinDir

    Install-CargoZipTool `
        -OwnerRepo 'nextest-rs/nextest' `
        -ZipPattern '^cargo-nextest-.+-x86_64-pc-windows-msvc\.zip$' `
        -ShaPattern '^cargo-nextest-.+-x86_64-pc-windows-msvc\.sha256$' `
        -ExeName 'cargo-nextest.exe' `
        -CargoBinDir $cargoBinDir
}

if ($ConfigureCargo) {
    Update-UserCargoConfig $userCargoConfig
}

if ($AddDefenderExclusions) {
    Invoke-DefenderExclusions $exclusionPaths
}

$sccacheInfo = Find-CargoTool 'sccache.exe' $cargoBinDir
$nextestInfo = Find-CargoTool 'cargo-nextest.exe' $cargoBinDir
$sysroot = Get-RustcSysroot
$rustLldPath = if ($sysroot) { Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe' } else { $null }
$lldLinkPath = if ($sysroot) { Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\bin\gcc-ld\lld-link.exe' } else { $null }
$isAdmin = Test-IsAdministrator

Write-Host ''
Write-Host '=== NeoVI Windows Build Environment Status ==='
Write-Host "Repo root:      $repoRoot"
Write-Host "Target dir:     $resolvedTargetDir"
Write-Host "Elevated admin: $isAdmin"

if ($sccacheInfo.Found) {
    $scVer = Get-NativeCommandOutput $sccacheInfo.Path @('--version')
    $pathNote = if ($sccacheInfo.OnPath) { 'on PATH' } else { 'NOT on PATH' }
    Write-Host "sccache:        OK ($scVer, $pathNote) [$($sccacheInfo.Path)]"
} else {
    Write-Host "sccache:        MISSING (run with -InstallTools to install into $cargoBinDir)"
}

if ($nextestInfo.Found) {
    $nxVer = (Get-NativeCommandOutput $nextestInfo.Path @('--version'))
    $pathNote = if ($nextestInfo.OnPath) { 'on PATH' } else { 'NOT on PATH' }
    Write-Host "cargo-nextest:  OK ($nxVer, $pathNote) [$($nextestInfo.Path)]"
} else {
    Write-Host "cargo-nextest:  MISSING (run with -InstallTools to install into $cargoBinDir)"
}

if ($sysroot) {
    $rustcVer = Get-NativeCommandOutput 'rustc.exe' @('--version')
    Write-Host "rustc:          $rustcVer ($sysroot)"
    if (Test-Path -LiteralPath $rustLldPath -PathType Leaf) {
        $lldVer = Get-NativeCommandOutput $rustLldPath @('-flavor', 'link', '--version')
        Write-Host "rust-lld.exe:   OK ($lldVer) [$rustLldPath]"
    } else {
        Write-Host "rust-lld.exe:   MISSING [$rustLldPath]"
    }
    if (Test-Path -LiteralPath $lldLinkPath -PathType Leaf) {
        Write-Host "lld-link.exe:   OK [$lldLinkPath]"
    } else {
        Write-Host "lld-link.exe:   MISSING [$lldLinkPath]"
    }
} else {
    Write-Host 'rustc:          MISSING (not found on PATH)'
}

if (Test-Path -LiteralPath $userCargoConfig -PathType Leaf) {
    $cfgRaw = [IO.File]::ReadAllText($userCargoConfig, [Text.Encoding]::UTF8)
    $hasWrapper = $cfgRaw -match '(?m)^\s*rustc-wrapper\s*=\s*"sccache"'
    $hasLinker = $cfgRaw -match '(?m)^\s*linker\s*=\s*"[^"]*(?:rust-lld|lld-link)'
    Write-Host "User Cargo cfg: OK [$userCargoConfig] (sccache=$hasWrapper, lld-linker=$hasLinker)"
} else {
    Write-Host "User Cargo cfg: MISSING [$userCargoConfig] (run with -ConfigureCargo)"
}

if ($isAdmin -and (Get-Command Get-MpPreference -ErrorAction SilentlyContinue)) {
    $existingExclusions = @((Get-MpPreference).ExclusionPath)
    Write-Host 'Defender exclusions:'
    foreach ($p in $exclusionPaths) {
        $present = $existingExclusions -contains $p
        $state = if ($present) { 'EXCLUDED' } else { 'NOT EXCLUDED' }
        Write-Host "  [$state] $p"
    }
} elseif (-not $AddDefenderExclusions) {
    Write-Host 'Defender exclusions: (run elevated or pass -AddDefenderExclusions to view/apply command)'
    Write-Host "  Elevated command: $(Format-ElevatedDefenderCommand $exclusionPaths)"
}
