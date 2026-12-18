# Common paths for Windows PowerShell 5.1 and PowerShell 7.
function Get-NeoWorkspace([string]$RepoRoot, [string]$TargetDir = $env:CARGO_TARGET_DIR) {
    $root = (Get-Item -LiteralPath $RepoRoot).FullName
    $main = $root
    if (Test-Path -LiteralPath (Join-Path $root '.git') -PathType Leaf) {
        $common = & git -C $root rev-parse --path-format=absolute --git-common-dir
        if ($LASTEXITCODE -ne 0) { throw "Cannot locate the main checkout for '$root'." }
        $main = (Get-Item -LiteralPath $common -Force).Parent.FullName
    }
    $homeDir = if ($env:NEOVI_WORKSPACE) {
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:NEOVI_WORKSPACE)
    } else {
        "$main-workspace"
    }
    # Stable across branch changes. A different checkout (or a move) needs fresh build scripts.
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $hash = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant()))
        $key = [BitConverter]::ToString($hash, 0, 6).Replace('-', '').ToLowerInvariant()
    } finally { $sha.Dispose() }
    $label = if ($main -eq $root) { 'main' } else { 'wt' }
    $cargoDir = if ($TargetDir) {
        $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($TargetDir)
    } else {
        Join-Path $homeDir "cache\cargo\$label-$key"
    }
    [pscustomobject]@{
        Root = $homeDir
        Checkout = $root
        CheckoutId = "$label-$key"
        Target = $cargoDir
        Builds = Join-Path $homeDir 'builds'
        Releases = Join-Path $homeDir 'releases'
        Run = Join-Path $homeDir 'run'
    }
}

function New-NeoBuildPath($Workspace, [string]$Version, [string]$Commit, [bool]$Dirty) {
    if ($Version -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$' -or $Commit -notmatch '^[a-f0-9]{40}$') {
        throw 'Invalid version or commit for build path.'
    }
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmssfffZ')
    $suffix = if ($Dirty) { '-dirty' } else { '' }
    $nonce = [guid]::NewGuid().ToString('N').Substring(0, 8)
    Join-Path $Workspace.Builds "v$Version\$stamp-$($Commit.Substring(0,12))$suffix-$nonce"
}

function Remove-NeoStage([string]$ParentDir, [string]$Stage) {
    if (-not (Test-Path -LiteralPath $Stage -PathType Container)) { return }
    $item = Get-Item -LiteralPath $Stage -Force
    if ($item.Parent.FullName -ne [IO.Path]::GetFullPath($ParentDir).TrimEnd('\') -or
        $item.Name -notmatch '^\.release-[0-9a-f]{32}\.part$' -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Unexpected staging path '$Stage'."
    }
    Remove-Item -LiteralPath $item.FullName -Recurse -Force
}
