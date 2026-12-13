# Install from a verified ZIP, never from a development folder with extra files.
function Expand-NeoPackage([string]$Directory, [string]$Stage, $Metadata) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead((Join-Path $Directory 'neovi-win64.zip'))
    $files = @{}
    try {
        foreach ($entry in $archive.Entries) {
            $name = $entry.FullName
            if ($name -cnotmatch '^[a-zA-Z0-9_-][a-zA-Z0-9_./-]*$' -or
                $name -match '(^|/)\.|\.(/|$)|//|/$' -or $files.ContainsKey($name)) {
                throw "Unexpected ZIP entry '$name'."
            }
            $path = Join-Path $Stage $name
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path))
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $path, $false)
            $files[$name] = (Get-FileHash -LiteralPath $path).Hash
        }
    } finally { $archive.Dispose() }
    if ($files['neovi.exe'] -ne $Metadata.binaries.core.sha256 -or
        $files['neovi-launcher.exe'] -ne $Metadata.binaries.launcher.sha256) {
        throw 'The packaged binaries do not match the release manifest.'
    }
    $receipt = [ordered]@{ version = $Metadata.version; buildId = $Metadata.buildId; files = $files }
    [IO.File]::WriteAllText((Join-Path $Stage '.neovi-install.json'), ($receipt | ConvertTo-Json -Depth 4))
}

function Copy-NeoLocalFiles([string]$Current, [string]$Stage) {
    $record = [IO.File]::ReadAllText((Join-Path $Current '.neovi-install.json')) | ConvertFrom-Json
    $managed = @{}
    foreach ($prop in $record.files.PSObject.Properties) { $managed[$prop.Name] = $prop.Value }
    $pending = New-Object 'System.Collections.Generic.Stack[string]'
    $pending.Push($Current)
    while ($pending.Count) {
        foreach ($item in Get-ChildItem -LiteralPath $pending.Pop() -Force) {
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Cannot carry over a link at '$($item.FullName)'."
            }
            $relative = $item.FullName.Substring($Current.Length + 1).Replace('\','/')
            if ($relative -eq '.neovi-install.json') { continue }
            $dest = Join-Path $Stage $relative
            if ($item.PSIsContainer) {
                $pending.Push($item.FullName)
                continue
            }
            # Retire obsolete packaged files, but keep custom additions and refuse to overwrite edits.
            if ($managed.ContainsKey($relative) -and (Get-FileHash -LiteralPath $item.FullName).Hash -eq $managed[$relative]) {
                continue
            }
            if (Test-Path -LiteralPath $dest) {
                throw "Local file '$relative' conflicts with the package. The active install is unchanged."
            }
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
            [IO.File]::Copy($item.FullName, $dest)
        }
    }
}

function Set-NeoInstall($Workspace, [string]$Directory, [switch]$Rollback) {
    $runDir = $Workspace.Run
    $current = Join-Path $runDir 'current'
    $backups = Join-Path $runDir 'backups'
    [void][IO.Directory]::CreateDirectory($backups)
    $lock = [IO.File]::Open((Join-Path $runDir '.install.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    $stage = Join-Path $runDir ('.release-' + [guid]::NewGuid().ToString('N') + '.part')
    try {
        $exists = Test-Path -LiteralPath $current
        if ($exists) {
            $item = Get-Item -LiteralPath $current -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
                -not (Test-Path -LiteralPath (Join-Path $current '.neovi-install.json') -PathType Leaf)) {
                throw "Refusing to replace unmanaged directory '$current'."
            }
            foreach ($process in Get-Process -Name 'neovi','neovi-launcher' -ErrorAction SilentlyContinue) {
                if ($process.Path -and [IO.Path]::GetDirectoryName($process.Path) -eq $current) {
                    throw "Close $($process.Name) before switching builds."
                }
            }
        }
        if ($Rollback) {
            $prior = Get-ChildItem -LiteralPath $backups -Directory |
                Where-Object { $_.Name -match '^\d{8}-\d{9}Z-[a-f0-9]{8}$' -and
                    -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -and
                    (Test-Path -LiteralPath (Join-Path $_.FullName '.neovi-install.json') -PathType Leaf) } |
                Sort-Object Name -Descending | Select-Object -First 1
            if (-not $prior) { throw 'No previous installation to restore.' }
            $source = $prior.FullName
        } else {
            $meta = Read-NeoPackage $Directory
            [void][IO.Directory]::CreateDirectory($stage)
            Expand-NeoPackage $Directory $stage $meta
            if ($exists) { Copy-NeoLocalFiles $current $stage }
            $source = $stage
        }
        $stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmssfffZ') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8)
        $backup = Join-Path $backups $stamp
        if ($exists) { [IO.Directory]::Move($current, $backup) }
        try {
            [IO.Directory]::Move($source, $current)
        } catch {
            if ($exists) { [IO.Directory]::Move($backup, $current) }
            throw
        }
    } finally {
        $lock.Dispose()
        Remove-NeoStage $runDir $stage
    }
    Join-Path $current 'neovi-launcher.exe'
}
