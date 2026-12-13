<#
.SYNOPSIS
End-to-end NeoVI release orchestrator: verifies version alignment and tests,
builds and verifies the release package, and optionally tags/publishes to GitHub.

.PARAMETER Dist
Output directory for release artifacts. Defaults to 'dist' in the repo root.

.PARAMETER TargetDir
Cargo target directory passed through to scripts/build-release.ps1.

.PARAMETER AllowDirty
Allow packaging from a checkout with uncommitted modifications.

.PARAMETER SkipTests
Skip running preflight tests before building the release.

.PARAMETER SkipBuild
Pass -SkipBuild through to scripts/build-release.ps1 to repackage existing binaries.

.PARAMETER SkipInstaller
Skip building NeoVI-Setup.exe with NSIS.

.PARAMETER AllowMissingNsis
Skip NeoVI-Setup.exe with a warning when NSIS makensis.exe is not installed.

.PARAMETER ForcePnpmInstall
Re-run pnpm install --frozen-lockfile even when launcher/pnpm-lock.yaml and node_modules match the cached hash.

.PARAMETER Lto
LTO mode for neovi.exe ('thin' or 'fat') passed through to scripts/build-release.ps1. Defaults to 'thin'.

.PARAMETER CodegenUnits
Codegen units for neovi.exe passed through to scripts/build-release.ps1 (0 defaults to 16 for 'thin' and 1 for 'fat').

.PARAMETER UseMsvcLinker
Use the default MSVC link.exe instead of rust-lld in scripts/build-release.ps1.

.PARAMETER NoSccache
Disable sccache during preflight checks and release builds.

.PARAMETER NoNextest
Use classic cargo test instead of cargo-nextest in scripts/check.ps1.

.PARAMETER PgoInstrument
Build neovi.exe with LLVM PGO instrumentation (-C profile-generate=<PgoProfileDir>) in scripts/build-release.ps1.

.PARAMETER PgoProfileDir
Output directory for PGO .profraw files passed to scripts/build-release.ps1 when -PgoInstrument is set.

.PARAMETER PgoProfData
Path to merged LLVM .profdata file passed to scripts/build-release.ps1 for PGO-optimized neovi.exe builds.

.PARAMETER Publish
Create/update the GitHub Release on Dracu0/NeoVI for tag v<VERSION>.

.PARAMETER Repo
GitHub repository (<owner>/<name>) for -Publish. Defaults to 'Dracu0/NeoVI'.

.PARAMETER Draft
Publish the GitHub Release as a draft.

.PARAMETER Prerelease
Mark the GitHub Release as a prerelease.

.PARAMETER Replace
Delete/replace an existing GitHub Release with the same tag when -Publish is set.
#>
[CmdletBinding()]
param(
    [string]$Dist,
    [string]$TargetDir = $env:CARGO_TARGET_DIR,
    [switch]$AllowDirty,
    [switch]$SkipTests,
    [switch]$SkipBuild,
    [switch]$SkipInstaller,
    [switch]$AllowMissingNsis,
    [switch]$ForcePnpmInstall,
    [ValidateSet('fat', 'thin')]
    [string]$Lto = 'thin',
    [ValidateRange(0, [int]::MaxValue)]
    [int]$CodegenUnits = 0,
    [switch]$UseMsvcLinker,
    [switch]$NoSccache,
    [switch]$NoNextest,
    [switch]$PgoInstrument,
    [string]$PgoProfileDir,
    [string]$PgoProfData,
    [switch]$Publish,
    [string]$Repo = 'Dracu0/NeoVI',
    [switch]$Draft,
    [switch]$Prerelease,
    [switch]$Replace
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Dist) { $Dist = Join-Path $repoRoot 'dist' }
$Dist = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dist)

if ($PgoInstrument -and $PgoProfData) {
    throw 'Cannot pass both -PgoInstrument and -PgoProfData.'
}
if ($PgoProfileDir -and -not $PgoInstrument) {
    throw '-PgoProfileDir can only be used with -PgoInstrument.'
}
if ($PgoProfData -and -not $SkipBuild) {
    $resolvedPgoProfData = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($PgoProfData)
    if (-not (Test-Path -LiteralPath $resolvedPgoProfData -PathType Leaf)) {
        throw "PGO profile data file not found at '$resolvedPgoProfData'."
    }
}

Write-Host '=== NeoVI Release: Version Alignment Check ==='
$global:LASTEXITCODE = 0
& (Join-Path $PSScriptRoot 'set-version.ps1') -Check -RepoRoot $repoRoot
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$version = ([IO.File]::ReadAllText((Join-Path $repoRoot 'VERSION'), [Text.Encoding]::UTF8)).Trim()
$tag = "v$version"

if (-not $SkipTests) {
    Write-Host '=== NeoVI Release: Running Preflight Checks ==='
    & (Join-Path $PSScriptRoot 'tests\build-release.ps1')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Push-Location $repoRoot
    try {
        & node --test 'scripts/tests/issue-logs.test.mjs'
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }

    $checkParams = @{}
    if ($ForcePnpmInstall) { $checkParams['ForcePnpmInstall'] = $true }
    if ($NoNextest) { $checkParams['NoNextest'] = $true }
    if ($NoSccache) { $checkParams['NoSccache'] = $true }
    & (Join-Path $PSScriptRoot 'check.ps1') @checkParams
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$useSkipInstaller = [bool]$SkipInstaller
if (-not $useSkipInstaller -and $AllowMissingNsis) {
    $hasMakensis = [bool](
        ($env:MAKENSIS -and (Test-Path -LiteralPath $env:MAKENSIS -PathType Leaf)) -or
        (Get-Command makensis.exe -CommandType Application -ErrorAction SilentlyContinue) -or
        (Test-Path -LiteralPath (Join-Path ${env:ProgramFiles(x86)} 'NSIS\makensis.exe') -PathType Leaf) -or
        (Test-Path -LiteralPath (Join-Path $env:ProgramFiles 'NSIS\makensis.exe') -PathType Leaf)
    )
    if (-not $hasMakensis) {
        Write-Warning 'NSIS makensis.exe is not installed; continuing with portable release only (-SkipInstaller).'
        $useSkipInstaller = $true
    }
}

Write-Host "=== NeoVI Release: Packaging $tag ==="
$buildParams = @{
    Dist = $Dist
    Lto = $Lto
    CodegenUnits = $CodegenUnits
}
if ($TargetDir) { $buildParams['TargetDir'] = $TargetDir }
if ($AllowDirty) { $buildParams['AllowDirty'] = $true }
if ($SkipBuild) { $buildParams['SkipBuild'] = $true }
if ($useSkipInstaller) { $buildParams['SkipInstaller'] = $true }
if ($ForcePnpmInstall) { $buildParams['ForcePnpmInstall'] = $true }
if ($UseMsvcLinker) { $buildParams['UseMsvcLinker'] = $true }
if ($NoSccache) { $buildParams['NoSccache'] = $true }
if ($PgoInstrument) { $buildParams['PgoInstrument'] = $true }
if ($PgoProfileDir) { $buildParams['PgoProfileDir'] = $PgoProfileDir }
if ($PgoProfData) { $buildParams['PgoProfData'] = $PgoProfData }

& (Join-Path $PSScriptRoot 'build-release.ps1') @buildParams
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$zipPath = Join-Path $Dist 'neovi-win64.zip'
$sumsPath = Join-Path $Dist 'SHA256SUMS.txt'
$notesPath = Join-Path $Dist 'RELEASE-NOTES.md'
$manifestPath = Join-Path $Dist 'release-manifest.json'
$setupPath = Join-Path $Dist 'NeoVI-Setup.exe'

foreach ($required in @($zipPath, $sumsPath, $notesPath, $manifestPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Expected release artifact missing: '$required'."
    }
}

if ($Publish) {
    Write-Host "=== NeoVI Release: Publishing $tag to $Repo ==="
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        throw 'GitHub CLI (gh) is required for -Publish.'
    }
    if (-not $AllowDirty) {
        $dirty = & git -C $repoRoot status --porcelain --untracked-files=normal
        if ($LASTEXITCODE -ne 0) { throw 'git status failed.' }
        if ($dirty) { throw 'Refusing to publish from a dirty git tree (pass -AllowDirty to override).' }
    }

    & gh auth status | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'GitHub CLI is not authenticated.' }

    $branch = (& git -C $repoRoot rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $branch -or $branch -eq 'HEAD') {
        throw 'Release publishing requires a checked-out branch.'
    }

    $headCommit = (& git -C $repoRoot rev-parse HEAD).Trim()
    $existingTag = & git -C $repoRoot tag --list $tag
    if ($existingTag) {
        $tagCommit = (& git -C $repoRoot rev-parse "$tag^{commit}").Trim()
        if ($tagCommit -ne $headCommit) {
            throw "Local tag '$tag' already points to $tagCommit, expected $headCommit."
        }
    } else {
        & git -C $repoRoot tag -a $tag -m "NeoVI $tag"
        if ($LASTEXITCODE -ne 0) { throw "Failed creating tag '$tag'." }
    }

    & git -C $repoRoot push origin $branch
    if ($LASTEXITCODE -ne 0) { throw "Failed pushing branch '$branch'." }
    & git -C $repoRoot push origin "refs/tags/${tag}:refs/tags/${tag}"
    if ($LASTEXITCODE -ne 0) { throw "Failed pushing tag '$tag'." }

    $assets = @($zipPath, $sumsPath, $notesPath, $manifestPath)
    if (Test-Path -LiteralPath $setupPath -PathType Leaf) {
        $assets += $setupPath
    }

    $releaseExists = $false
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & gh release view $tag -R $Repo *> $null
        if ($LASTEXITCODE -eq 0) { $releaseExists = $true }
    } finally {
        $ErrorActionPreference = $prevPref
    }

    if ($releaseExists) {
        if (-not $Replace) {
            throw "GitHub release '$tag' already exists on $Repo. Pass -Replace to replace its assets/notes."
        }
        & gh release delete $tag -R $Repo --yes
        if ($LASTEXITCODE -ne 0) { throw "Failed deleting existing release '$tag'." }
    }

    $ghArgs = @('release', 'create', $tag, '-R', $Repo, '--title', "NeoVI $tag", '--notes-file', $notesPath, '--target', $headCommit)
    if ($Draft) { $ghArgs += '--draft' }
    if ($Prerelease) { $ghArgs += '--prerelease' }
    $ghArgs += $assets

    & gh @ghArgs
    if ($LASTEXITCODE -ne 0) { throw "Failed creating GitHub release '$tag'." }
}

Write-Host "NeoVI release ready in '$Dist' (v$version)."
