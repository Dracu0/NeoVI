<#
.SYNOPSIS
Checks or updates the single-source NeoVI release version across all manifests,
lockfiles, and CHANGELOG.md.

.PARAMETER Version
Set an explicit semantic version (X.Y.Z).

.PARAMETER Bump
Increment the current VERSION component (`patch`, `minor`, or `major`).

.PARAMETER ChangelogTitle
Optional heading title used when -Version or -Bump inserts a new CHANGELOG.md entry.

.PARAMETER Check
Verify that all versioned files match VERSION and exit non-zero on mismatch.

.EXAMPLE
.\scripts\set-version.ps1 -Check

.EXAMPLE
.\scripts\set-version.ps1 -Bump patch -ChangelogTitle "Stability and VRAM fixes"
#>
[CmdletBinding(DefaultParameterSetName = 'Check')]
param(
    [Parameter(ParameterSetName = 'Check')]
    [switch]$Check,

    [Parameter(ParameterSetName = 'Set', Mandatory = $true)]
    [ValidatePattern('^\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$')]
    [string]$Version,

    [Parameter(ParameterSetName = 'Bump', Mandatory = $true)]
    [ValidateSet('patch', 'minor', 'major')]
    [string]$Bump,

    [Parameter(ParameterSetName = 'Set')]
    [Parameter(ParameterSetName = 'Bump')]
    [string]$ChangelogTitle,

    [string]$RepoRoot
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repo = if ($RepoRoot) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RepoRoot)
} else {
    Split-Path -Parent $PSScriptRoot
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Read-Utf8([string]$Path) {
    [IO.File]::ReadAllText($Path, [Text.Encoding]::UTF8)
}

function Write-Utf8([string]$Path, [string]$Text) {
    [IO.File]::WriteAllText($Path, $Text, $utf8NoBom)
}

function Get-LockfilePackageVersions([string]$LockText, [string[]]$Names, [switch]$LocalOnly) {
    $blocks = $LockText -split '(?m)(?=^\[)'
    $found = @{}
    foreach ($block in $blocks) {
        if ($block -notmatch '\A(?:\[package\]|\[\[package\]\])[ \t]*\r?\n') { continue }
        if ($block -notmatch '(?m)^name\s*=\s*"([^"]+)"\s*$') { continue }
        $name = $Matches[1]
        if ($Names -notcontains $name) { continue }
        if ($LocalOnly -and $block -match '(?m)^source\s*=') { continue }
        if ($block -notmatch '(?m)^version\s*=\s*"([^"]+)"\s*$') {
            throw "Package '$name' has no explicit version."
        }
        if ($found.ContainsKey($name)) {
            throw "Expected one $name package in lockfile."
        }
        $found[$name] = $Matches[1]
    }
    return $found
}

function Update-LockfilePackageVersions([string]$LockText, [string[]]$Names, [string]$NewVersion, [switch]$LocalOnly) {
    $blocks = $LockText -split '(?m)(?=^\[)'
    $updated = foreach ($block in $blocks) {
        if ($block -match '\A(?:\[package\]|\[\[package\]\])[ \t]*\r?\n' -and
            $block -match '(?m)^name\s*=\s*"([^"]+)"\s*$' -and
            ($Names -contains $Matches[1])) {
            if (-not $LocalOnly -or $block -notmatch '(?m)^source\s*=') {
                $block = [regex]::Replace(
                    $block,
                    '(?m)^(version\s*=\s*")[^"]+(")',
                    ('${1}' + $NewVersion + '${2}'),
                    1
                )
            }
        }
        $block
    }
    return ($updated -join '')
}

function Get-NamedCargoVersion([string]$Path, [string]$PackageName, [switch]$LocalOnly) {
    $text = Read-Utf8 $Path
    $versions = Get-LockfilePackageVersions -LockText $text -Names @($PackageName) -LocalOnly:$LocalOnly
    if (-not $versions.ContainsKey($PackageName)) {
        throw "Expected one $PackageName package with a version in '$Path'."
    }
    return $versions[$PackageName]
}

function Get-ChangelogTopVersion([string]$Path) {
    $text = Read-Utf8 $Path
    $m = [regex]::Match($text, '(?m)^##\s+(\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?)(?:\s|$|—)')
    if (-not $m.Success) { return '' }
    return $m.Groups[1].Value
}

function Get-AllVersions([string]$Root) {
    $versionFile = Join-Path $Root 'VERSION'
    $larpCargo = Join-Path $Root 'apps\larp\Cargo.toml'
    $rootLock = Join-Path $Root 'Cargo.lock'
    $launcherPkg = Join-Path $Root 'launcher\package.json'
    $tauriCargo = Join-Path $Root 'launcher\src-tauri\Cargo.toml'
    $tauriLock = Join-Path $Root 'launcher\src-tauri\Cargo.lock'
    $tauriConf = Join-Path $Root 'launcher\src-tauri\tauri.conf.json'
    $changelog = Join-Path $Root 'CHANGELOG.md'

    $pkgJson = Read-Utf8 $launcherPkg | ConvertFrom-Json
    $tauriJson = Read-Utf8 $tauriConf | ConvertFrom-Json
    $pkgVer = if ($pkgJson.PSObject.Properties['version']) { [string]$pkgJson.version } else { '' }
    $tauriVer = if ($tauriJson.PSObject.Properties['version']) { [string]$tauriJson.version } else { '' }

    return [ordered]@{
        'VERSION'                            = (Read-Utf8 $versionFile).Trim()
        'apps/larp/Cargo.toml'               = Get-NamedCargoVersion $larpCargo 'larp'
        'Cargo.lock (larp)'                  = Get-NamedCargoVersion $rootLock 'larp' -LocalOnly
        'launcher/package.json'              = $pkgVer
        'launcher/src-tauri/Cargo.toml'      = Get-NamedCargoVersion $tauriCargo 'neovi-launcher'
        'launcher/src-tauri/Cargo.lock'      = Get-NamedCargoVersion $tauriLock 'neovi-launcher' -LocalOnly
        'launcher/src-tauri/tauri.conf.json' = $tauriVer
        'CHANGELOG.md'                       = Get-ChangelogTopVersion $changelog
    }
}

$versionFile = Join-Path $repo 'VERSION'
if (-not (Test-Path -LiteralPath $versionFile -PathType Leaf)) {
    throw "Missing '$versionFile'."
}

if ($PSCmdlet.ParameterSetName -eq 'Bump') {
    $current = (Read-Utf8 $versionFile).Trim()
    if ($current -notmatch '^(\d+)\.(\d+)\.(\d+)$') {
        throw "Invalid current VERSION '$current' in '$versionFile'."
    }
    $maj = [int]$Matches[1]
    $min = [int]$Matches[2]
    $pat = [int]$Matches[3]
    switch ($Bump) {
        'major' { $maj++; $min = 0; $pat = 0 }
        'minor' { $min++; $pat = 0 }
        'patch' { $pat++ }
    }
    $Version = "$maj.$min.$pat"
}

if ($Version) {
    $larpCargoPath = Join-Path $repo 'apps\larp\Cargo.toml'
    $rootLockPath = Join-Path $repo 'Cargo.lock'
    $pkgPath = Join-Path $repo 'launcher\package.json'
    $tauriCargoPath = Join-Path $repo 'launcher\src-tauri\Cargo.toml'
    $tauriLockPath = Join-Path $repo 'launcher\src-tauri\Cargo.lock'
    $tauriConfPath = Join-Path $repo 'launcher\src-tauri\tauri.conf.json'
    $changelogPath = Join-Path $repo 'CHANGELOG.md'

    [void](Get-NamedCargoVersion $larpCargoPath 'larp')
    [void](Get-NamedCargoVersion $rootLockPath 'larp' -LocalOnly)
    [void](Get-NamedCargoVersion $tauriCargoPath 'neovi-launcher')
    [void](Get-NamedCargoVersion $tauriLockPath 'neovi-launcher' -LocalOnly)

    Write-Utf8 $versionFile "$Version`n"

    Write-Utf8 $larpCargoPath (Update-LockfilePackageVersions -LockText (Read-Utf8 $larpCargoPath) -Names @('larp') -NewVersion $Version)
    Write-Utf8 $rootLockPath (Update-LockfilePackageVersions -LockText (Read-Utf8 $rootLockPath) -Names @('larp') -NewVersion $Version -LocalOnly)

    $pkgNext = [regex]::Replace((Read-Utf8 $pkgPath), '(?m)((?:^|\{|,)\s*"version"\s*:\s*")[^"]+(")', ('${1}' + $Version + '${2}'), 1)
    Write-Utf8 $pkgPath $pkgNext

    Write-Utf8 $tauriCargoPath (Update-LockfilePackageVersions -LockText (Read-Utf8 $tauriCargoPath) -Names @('neovi-launcher') -NewVersion $Version)
    Write-Utf8 $tauriLockPath (Update-LockfilePackageVersions -LockText (Read-Utf8 $tauriLockPath) -Names @('neovi-launcher') -NewVersion $Version -LocalOnly)

    $tauriConfNext = [regex]::Replace((Read-Utf8 $tauriConfPath), '(?m)((?:^|\{|,)\s*"version"\s*:\s*")[^"]+(")', ('${1}' + $Version + '${2}'), 1)
    Write-Utf8 $tauriConfPath $tauriConfNext

    $changelogText = Read-Utf8 $changelogPath
    if ((Get-ChangelogTopVersion $changelogPath) -cne $Version) {
        $headingTitle = if ($ChangelogTitle) { $ChangelogTitle } else { "Release $Version" }
        $newline = if ($changelogText.Contains("`r`n")) { "`r`n" } else { "`n" }
        $entry = "## $Version — $headingTitle$newline$newline- Pending release notes.$newline"
        if ($changelogText -match '(?m)^#\s+Changelog\s*\r?\n') {
            $changelogNext = [regex]::Replace(
                $changelogText,
                '(?m)^(#\s+Changelog\s*\r?\n(?:\r?\n)?)',
                ('$1' + $entry + $newline),
                1
            )
        } else {
            $changelogNext = "# Changelog$newline$newline$entry$newline$changelogText"
        }
        Write-Utf8 $changelogPath $changelogNext
    }
    Write-Host "Updated NeoVI version files to $Version."
}

$all = Get-AllVersions $repo
$expected = $all['VERSION']
$bad = @($all.GetEnumerator() | Where-Object { $_.Value -isnot [string] -or $_.Value -cne $expected })
if ($expected -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$' -or $bad.Count -gt 0) {
    $summary = ($all.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ', '
    throw "NeoVI versions disagree: $summary."
}

$global:LASTEXITCODE = 0
Write-Host "NeoVI version verified: v$expected"
