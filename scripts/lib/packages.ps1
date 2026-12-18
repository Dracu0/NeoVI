# Package history is derived from completed manifests. No mutable "latest" pointer.
function Get-NeoHistory($Workspace) {
    foreach ($kind in 'Builds', 'Releases') {
        $base = $Workspace.$kind
        if (-not (Test-Path -LiteralPath $base)) { continue }
        foreach ($versionDir in Get-ChildItem -LiteralPath $base -Directory) {
            if ($versionDir.Name -notmatch '^v\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$') { continue }
            foreach ($dir in Get-ChildItem -LiteralPath $versionDir.FullName -Directory) {
                if ($dir.Name.StartsWith('.')) { continue }
                $file = Join-Path $dir.FullName 'release-manifest.json'
                if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { continue }
                try {
                    $meta = [IO.File]::ReadAllText($file) | ConvertFrom-Json
                    if ($meta.project -ne 'NeoVI' -or $meta.tag -ne $versionDir.Name) { throw 'Wrong project or version' }
                    $local = $meta.PSObject.Properties['checkoutId'] -and $meta.checkoutId -eq $Workspace.CheckoutId
                    [pscustomobject]@{
                        Kind = $kind
                        Version = $meta.tag
                        Built = $meta.builtAtUtc
                        Id = $dir.Name
                        Local = $local
                        Repackaged = ($meta.PSObject.Properties['repackaged'] -and $meta.repackaged)
                        Path = $dir.FullName
                    }
                } catch { Write-Warning "Ignoring incomplete package '$file': $_" }
            }
        }
    }
}

function Resolve-NeoPackage($Workspace, [string]$From) {
    if ($From -eq 'latest') {
        $version = 'v' + [IO.File]::ReadAllText((Join-Path $Workspace.Checkout 'VERSION')).Trim()
        $match = Get-NeoHistory $Workspace | Where-Object {
            $_.Kind -eq 'Builds' -and $_.Local -and $_.Version -eq $version
        } | Sort-Object Id -Descending | Select-Object -First 1
    } elseif ($From -match '^v\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$') {
        $match = Get-NeoHistory $Workspace | Where-Object {
            $_.Kind -eq 'Releases' -and $_.Version -eq $From
        } | Sort-Object Built, Id -Descending | Select-Object -First 1
    } elseif (Test-Path -LiteralPath $From -PathType Container) {
        return (Get-Item -LiteralPath $From).FullName
    } else {
        $matchesById = @(Get-NeoHistory $Workspace | Where-Object Id -EQ $From)
        if ($matchesById.Count -gt 1) { throw "Ambiguous package '$From'. Pass its full path." }
        $match = $matchesById | Select-Object -First 1
    }
    if (-not $match) { throw "No matching NeoVI package '$From'. Run workspace.ps1 list." }
    $match.Path
}

function Read-NeoPackage([string]$Directory) {
    $meta = [IO.File]::ReadAllText((Join-Path $Directory 'release-manifest.json')) | ConvertFrom-Json
    if ($meta.project -cne 'NeoVI' -or $meta.version -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?$' -or
        $meta.tag -cne "v$($meta.version)" -or $meta.commit -cnotmatch '^[a-f0-9]{40}$' -or
        $meta.buildId -cnotmatch '^[a-f0-9]{12}-\d{14}$' -or -not $meta.buildId.StartsWith($meta.commit.Substring(0,12))) {
        throw "Invalid NeoVI package identity in '$Directory'."
    }
    $sums = [IO.File]::ReadAllLines((Join-Path $Directory 'SHA256SUMS.txt'))
    $seen = @{}
    foreach ($asset in $meta.artifacts) {
        if ($asset.name -cnotin 'neovi-win64.zip','NeoVI-Setup.exe' -or $seen.ContainsKey($asset.name)) {
            throw "Unexpected or duplicate artifact '$($asset.name)'."
        }
        $seen[$asset.name] = $true
        $file = Get-Item -LiteralPath (Join-Path $Directory $asset.name)
        if ($file.Length -ne $asset.sizeBytes -or $asset.sha256 -notmatch '^[0-9a-f]{64}$' -or
            $sums -notcontains "$($asset.sha256)  $($asset.name)" -or
            (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $asset.sha256) {
            throw "Checksum mismatch for '$($file.FullName)'."
        }
    }
    if (-not $seen.ContainsKey('neovi-win64.zip') -or $seen.Count -ne $sums.Count) {
        throw 'Package must contain a portable ZIP and matching checksums.'
    }
    foreach ($name in 'RELEASE-NOTES.md','BUILD-INFO.txt') {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $name) -PathType Leaf)) { throw "Missing $name." }
    }
    $meta
}

function Save-NeoRelease($Workspace, [string]$Directory) {
    $meta = Read-NeoPackage $Directory
    $parentDir = Join-Path $Workspace.Releases $meta.tag
    $dest = Join-Path $parentDir $meta.buildId
    $files = @('release-manifest.json','SHA256SUMS.txt','RELEASE-NOTES.md','BUILD-INFO.txt') + @($meta.artifacts.name)
    if (Test-Path -LiteralPath $dest) {
        foreach ($file in $files) {
            if ((Get-FileHash -LiteralPath (Join-Path $dest $file)).Hash -ne
                (Get-FileHash -LiteralPath (Join-Path $Directory $file)).Hash) {
                throw "A different snapshot already exists at '$dest'."
            }
        }
        return $dest
    }
    $stage = Join-Path $parentDir ('.release-' + [guid]::NewGuid().ToString('N') + '.part')
    try {
        [void][IO.Directory]::CreateDirectory($stage)
        foreach ($file in $files) {
            [IO.File]::Copy((Join-Path $Directory $file), (Join-Path $stage $file))
        }
        $null = Read-NeoPackage $stage
        [IO.Directory]::Move($stage, $dest)
    } finally { Remove-NeoStage $parentDir $stage }
    $dest
}
