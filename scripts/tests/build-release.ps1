# Run with Windows PowerShell. Exercises the real packager without Cargo, DXC or NSIS.
$ErrorActionPreference = 'Stop'
$temp = [IO.Path]::GetTempPath()
$fixture = Join-Path $temp ('neovi-package-[local]-' + [guid]::NewGuid().ToString('N'))
$packager = Join-Path $fixture 'scripts\build-release.ps1'
$target = Join-Path $fixture 'target'
$fixtureDist = Join-Path $fixture 'dist'
$previousWorkspace = $env:NEOVI_WORKSPACE
$env:NEOVI_WORKSPACE = Join-Path $fixture 'out'

function Set-FixtureFile([string]$Name, [string]$Content) {
    $path = Join-Path $fixture $Name
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path))
    [IO.File]::WriteAllText($path, $Content)
}

# No commits needed. Leave status to Git so the test exercises its real porcelain output.
function git {
    if ($args[2] -eq 'rev-parse') { $global:LASTEXITCODE = 0; return 'a' * 40 }
    & git.exe @args
}

function Assert-PackageFailure([string]$Pattern) {
    try {
        & $packager -TargetDir $target -Dist $fixtureDist -SkipBuild -SkipInstaller
    } catch {
        if ($_.Exception.Message -notmatch $Pattern) { throw }
        return
    }
    throw "Expected packaging to fail with '$Pattern'."
}

try {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $packager))
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\lib') -Destination (Join-Path $fixture 'scripts\lib') -Recurse
    foreach ($script in 'release.ps1','workspace.ps1') {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\$script") -Destination (Join-Path $fixture "scripts\$script")
    }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\build-release.ps1') -Destination $packager
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\set-version.ps1') -Destination (Join-Path $fixture 'scripts\set-version.ps1')
    foreach ($file in @('LICENSE', 'README.md', 'scripts/get-runtimes.ps1', 'crates/larp-ultrawide/CREDITS.txt',
        'crates/larp-gpu/d3d12ma/LICENSE.txt', 'crates/larp-gpu/d3d12ma/NOTICES.txt')) {
        Set-FixtureFile $file 'fixture'
    }
    Set-FixtureFile 'VERSION' "1.2.3`n"
    $internalCrates = @(
        'larp-core', 'larp-deflate', 'larp-formats', 'larp-game',
        'larp-gpu', 'larp-hle', 'larp-loader', 'larp-opus', 'larp-pe',
        'larp-pipeline', 'larp-shader', 'larp-tracy', 'larp-ultrawide'
    )
    $rootCargo = "[workspace.package]`nversion = `"0.1.0`"`n"
    $larpCargo = "[package]`nname = `"larp`"`nversion = `"1.2.3`"`n`n[[bin]]`nname = `"neovi`"`n"
    $larpLock = "[[package]]`nname = `"larp`"`nversion = `"1.2.3`"`n"
    $sourcedLarpLock = "[[package]]`nname = `"larp`"`nversion = `"9.9.9`"`nsource = `"registry+https://example.invalid`"`n"
    $internalLocks = ($internalCrates | ForEach-Object { "[[package]]`nname = `"$_`"`nversion = `"0.1.0`"`n" }) -join "`n"
    $rootLock = "version = 4`n`n$larpLock`n$sourcedLarpLock`n$internalLocks"
    Set-FixtureFile 'Cargo.toml' $rootCargo
    Set-FixtureFile 'apps/larp/Cargo.toml' $larpCargo
    Set-FixtureFile 'Cargo.lock' $rootLock
    $package = 'name = "neovi-launcher"' + "`n" + 'version = "1.2.3"'
    $lock = 'launcher/src-tauri/Cargo.lock'
    Set-FixtureFile 'launcher/src-tauri/Cargo.toml' "[package]`n$package"
    Set-FixtureFile $lock "version = 4`n[[package]]`n$package"
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'launcher/src-tauri/tauri.conf.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'CHANGELOG.md' "## 1.2.3 — Example`n`n- Fixture release note.`n"
    $linux = @('linux/setup.sh', 'linux/run.sh', 'linux/common.sh', 'linux/README.md')
    foreach ($file in $linux) { Set-FixtureFile $file 'fixture' }
    Set-FixtureFile 'linux/build.sh' 'source only'
    $rust = 'crates/larp-gpu/src/retired_shaders.rs'
    $list = 'const RETIRED: &[&str] = &['
    Set-FixtureFile $rust ($list + " // ignored`n" + '"aaaaaaaaaaaaaaaa.pixel",];')
    $shadow = '191ecaed66eea3b1.compute'
    $odName = "shader-replace/nvidia-od/$shadow.dxil"
    foreach ($shader in 'aaaaaaaaaaaaaaaa.pixel', 'bbbbbbbbbbbbbbbb.compute', $shadow) {
        Set-FixtureFile "shaders/replace/$shader.hlsl" 'fixture'
        Set-FixtureFile "target/shader-replace/$shader.dxil" ('0' * 32)
    }
    Set-FixtureFile "target/$odName" ('2' * 32)
    Set-FixtureFile 'target/shader-replace/nvidia-od/bbbbbbbbbbbbbbbb.compute.dxil' 'unrelated'
    $id = 'NEOVI-BUILD-ID:aaaaaaaaaaaa-20260101000000;'
    Set-FixtureFile 'target/x86_64-pc-windows-msvc/release/neovi.exe' $id
    Set-FixtureFile 'target/launcher/release/neovi-launcher.exe' $id
    & git.exe init --quiet $fixture
    if ($LASTEXITCODE) { throw 'Fixture git init failed.' }
    # Ignore only the baseline files and outputs. New inputs must remain visible.
    $baseline = Get-ChildItem -LiteralPath $fixture -Recurse -File |
        ForEach-Object { $_.FullName.Substring($fixture.Length).Replace('\', '/') }
    Set-FixtureFile '.git/info/exclude' (($baseline + '/dist/' + '/out/') -join "`n")
    foreach ($i in 1..7) { Set-FixtureFile "launcher/src-tauri/icons/icon-$i.png" 'draft' }
    Set-FixtureFile 'dist/NeoVI-Setup.exe' 'old installer'
    Set-FixtureFile 'dist/neovi-win64.zip' 'old zip'
    Set-FixtureFile 'dist/neovi-win64/README.md' 'old folder'
    $setup = Join-Path $fixture 'dist\NeoVI-Setup.exe'
    $zip = Join-Path $fixture 'dist\neovi-win64.zip'
    # A missing installer tool must be diagnosed before checking an absent
    # binary, even in a checkout whose name contains wildcard characters.
    $oldNsis = $env:MAKENSIS
    try {
        $env:MAKENSIS = 'missing-' + [guid]::NewGuid().ToString('N') + '.exe'
        try {
            & $packager -TargetDir (Join-Path $fixture 'missing') -SkipBuild
            throw 'Expected the installer preflight to fail.'
        } catch {
            if ($_.Exception.Message -notmatch 'MAKENSIS points to') { throw }
        }
    } finally {
        if ($null -eq $oldNsis) { Remove-Item -LiteralPath Env:MAKENSIS -ErrorAction SilentlyContinue }
        else { $env:MAKENSIS = $oldNsis }
    }

    $setVersion = Join-Path $fixture 'scripts\set-version.ps1'
    $global:LASTEXITCODE = 0
    & $setVersion -Check -RepoRoot $fixture
    if ($LASTEXITCODE -ne 0) { throw 'set-version.ps1 -Check failed with internal crates at 0.1.0.' }

    $handle = [IO.File]::Open($setup, 'Open', 'Read', 'None')
    try { Assert-PackageFailure 'NeoVI-Setup\.exe' } finally { $handle.Dispose() }
    if ([IO.File]::ReadAllText($zip) -ne 'old zip') { throw 'Published zip with locked installer.' }
    if ([IO.File]::ReadAllText((Join-Path $fixture 'dist\neovi-win64\README.md')) -ne 'old folder') {
        throw 'Did not restore the previous folder with locked installer.'
    }
    & {
        # Dot-source only the fixture copy, in an isolated scope, to exercise
        # the real environment helper without invoking cargo, pnpm or NSIS.
        . $packager -TargetDir $target -Dist $fixtureDist -SkipBuild -SkipInstaller
        $key = 'NEOVI_FIXTURE_' + [guid]::NewGuid().ToString('N')
        try {
            Invoke-Build $fixture @{ $key = '1' } {
                if ([Environment]::GetEnvironmentVariable($key) -ne '1') { throw 'Variable not set.' }
                $global:LASTEXITCODE = 0
            }
            if ($null -ne [Environment]::GetEnvironmentVariable($key)) { throw 'Absent variable became empty.' }
            [Environment]::SetEnvironmentVariable($key, 'prior')
            try {
                Invoke-Build $fixture @{ $key = $null } {
                    if ($null -ne [Environment]::GetEnvironmentVariable($key)) { throw 'Variable not removed.' }
                    throw 'Simulated command failure.'
                }
                throw 'Ignored command failure.'
            } catch {
                if ($_.Exception.Message -ne 'Simulated command failure.') { throw }
            }
            if ([Environment]::GetEnvironmentVariable($key) -ne 'prior') { throw 'Variable not restored.' }
        } finally {
            Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
        }
    }
    if (Test-Path -LiteralPath $setup) { throw 'Stale installer survived.' }
    $sums = [IO.File]::ReadAllText((Join-Path $fixture 'dist\SHA256SUMS.txt')).Trim()
    if ($sums -ne "$((Get-FileHash -LiteralPath $zip).Hash)  neovi-win64.zip") { throw 'Incorrect sums.' }
    foreach ($meta in @('RELEASE-NOTES.md', 'BUILD-INFO.txt', 'release-manifest.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $fixture "dist\$meta") -PathType Leaf)) {
            throw "Missing release metadata '$meta'."
        }
    }
    $manifest = [IO.File]::ReadAllText((Join-Path $fixture 'dist\release-manifest.json')) | ConvertFrom-Json
    if ($manifest.project -ne 'NeoVI' -or $manifest.version -ne '1.2.3' -or $manifest.repo -ne 'Dracu0/NeoVI') {
        throw "Unexpected release-manifest.json contents."
    }
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $scripts = @($archive.Entries.FullName -like 'linux/*')
        if (Compare-Object $linux $scripts) { throw "Unexpected Linux files: $scripts" }
        $shaders = @($archive.Entries.FullName -like 'shader-replace/*')
        $expected = @('shader-replace/bbbbbbbbbbbbbbbb.compute.dxil', "shader-replace/$shadow.dxil", $odName)
        if (Compare-Object $expected $shaders) {
            throw "Unexpected packaged shaders: $shaders"
        }
        $reader = [IO.StreamReader]::new($archive.GetEntry($odName).Open())
        try {
            if ($reader.ReadToEnd() -ne ('2' * 32)) { throw 'Wrong Blackwell shader in ZIP.' }
        } finally { $reader.Dispose() }
    } finally { $archive.Dispose() }

    # Managed iterations must be additive, even on the same commit and version.
    $manager = Join-Path $fixture 'scripts\workspace.ps1'
    $releaseScript = Join-Path $fixture 'scripts\release.ps1'
    $layout = & $manager paths
    if ($layout.Root -ne $env:NEOVI_WORKSPACE) { throw 'Workspace override was ignored.' }
    $first = $null
    & $packager -TargetDir $target -SkipBuild -SkipInstaller -Install -OutputDirectory ([ref]$first)
    $snapshot = & $manager archive -From latest
    if (Test-Path -LiteralPath (Join-Path $snapshot 'neovi-win64')) { throw 'Unpacked files entered release archive.' }
    $before = (Get-FileHash -LiteralPath (Join-Path $first 'neovi-win64.zip')).Hash
    Set-FixtureFile 'out/run/current/D3D12/local.dll' 'my runtime'
    Set-FixtureFile 'out/run/current/shader-replace/custom.dxil' 'custom shader'
    Set-FixtureFile 'README.md' 'second iteration'
    & $releaseScript -TargetDir $target -SkipBuild -SkipTests -SkipInstaller
    $history = @(& $manager list | Where-Object Kind -EQ 'Builds')
    if ($history.Count -ne 2 -or $history[0].Path -eq $first -or
        (Get-FileHash -LiteralPath (Join-Path $first 'neovi-win64.zip')).Hash -ne $before) {
        throw 'Repackaging overwrote a build.'
    }
    $null = & $manager verify -From $history[0].Id
    $null = & $manager verify -From v1.2.3
    $null = & $manager install -From latest
    $current = Join-Path $layout.Run 'current'
    if ([IO.File]::ReadAllText((Join-Path $current 'README.md')) -ne 'second iteration' -or
        [IO.File]::ReadAllText((Join-Path $current 'D3D12\local.dll')) -ne 'my runtime' -or
        [IO.File]::ReadAllText((Join-Path $current 'shader-replace\custom.dxil')) -ne 'custom shader') {
        throw 'Switching builds lost local files or installed stale content.'
    }
    $null = & $manager rollback
    if ([IO.File]::ReadAllText((Join-Path $current 'README.md')) -ne 'fixture') { throw 'Rollback failed.' }
    Set-FixtureFile 'out/run/current/README.md' 'local edit'
    try {
        & $manager install -From latest
        throw 'Overwrote a modified local file.'
    } catch { if ($_.Exception.Message -notmatch 'conflicts with the package') { throw } }
    $latestZip = Join-Path $history[0].Path 'neovi-win64.zip'
    [IO.File]::AppendAllText($latestZip,'damaged')
    try {
        & $manager install -From latest
        throw 'Installed a damaged ZIP.'
    } catch { if ($_.Exception.Message -notmatch 'Checksum mismatch') { throw } }
    if ([IO.File]::ReadAllText((Join-Path $current 'README.md')) -ne 'local edit') { throw 'Changed local files on failure.' }
    try {
        & $packager -TargetDir $target -SkipBuild -SkipInstaller -Dist $first
        throw 'Accepted -Dist inside build history.'
    } catch { if ($_.Exception.Message -notmatch 'managed directory') { throw } }
    # Force failure after staging began. No partial build should appear in history.
    Remove-Item -LiteralPath (Join-Path $fixture 'README.md')
    try {
        & $packager -TargetDir $target -SkipBuild -SkipInstaller
        throw 'Built a broken package.'
    } catch { if ($_.Exception.Message -notmatch 'README.md') { throw } }
    Set-FixtureFile 'README.md' 'fixture'
    if (@(& $manager list).Count -ne 3 -or
        (Get-ChildItem -LiteralPath $layout.Builds -Recurse -Force -Filter '*.part') -or
        (Get-ChildItem -LiteralPath $layout.Run -Recurse -Force -Filter '*.part')) {
        throw 'Partial package or install was left behind.'
    }
    $moved = & $manager tidy -Keep 1
    if ((Test-Path -LiteralPath $first) -or -not (Test-Path -LiteralPath $moved) -or
        @(& $manager list).Count -ne 2 -or -not (Test-Path -LiteralPath $snapshot)) {
        throw 'Tidy failed to retain the latest iteration and saved release.'
    }
    $null = & $manager verify -From $moved
    Write-Host 'Workspace iteration, verification, rollback and tidy checks passed.'

    $odPath = Join-Path $fixture "target/$odName"
    Remove-Item -LiteralPath $odPath
    Assert-PackageFailure 'Missing shader output .*nvidia-od'
    Set-FixtureFile "target/$odName" 'short'
    Assert-PackageFailure 'nvidia-od.*incomplete or stale'
    Set-FixtureFile "target/$odName" ('0' * 32)
    Assert-PackageFailure 'identical to the optimized shader'
    Set-FixtureFile "target/$odName" ('2' * 32)
    [IO.File]::SetLastWriteTimeUtc($odPath, [DateTime]::UtcNow.AddDays(-1))
    Assert-PackageFailure 'nvidia-od.*incomplete or stale'
    Set-FixtureFile "target/$odName" ('2' * 32)
    $extra = 'dist/neovi-win64/shader-replace/nvidia-od/bbbbbbbbbbbbbbbb.compute.dxil'
    Set-FixtureFile $extra 'user file'
    Assert-PackageFailure 'Move .*nvidia-od.*bbbbbbbbbbbbbbbb'
    Remove-Item -LiteralPath (Join-Path $fixture $extra)
    & $packager -TargetDir $target -Dist $fixtureDist -SkipBuild -SkipInstaller

    # Exercise release.ps1 -Publish ordering, dirty-tree icon exemption, and non-destructive -Replace.
    $publishPkg = Join-Path $fixture 'out\publish-pkg'
    Copy-Item -LiteralPath $fixtureDist -Destination $publishPkg -Recurse
    $pubManifestPath = Join-Path $publishPkg 'release-manifest.json'
    $pubManifest = [IO.File]::ReadAllText($pubManifestPath) | ConvertFrom-Json
    $pubManifest.dirty = $false
    $pubManifest.repackaged = $false
    [IO.File]::WriteAllText($pubManifestPath, ($pubManifest | ConvertTo-Json -Depth 5) + "`n")
    & {
        $prevPubWorkspace = $env:NEOVI_WORKSPACE
        $env:NEOVI_WORKSPACE = Join-Path $fixture 'out\publish-ws'
        try {
        $calls = New-Object 'System.Collections.Generic.List[string]'
        $mockViewMode = 'exists'
        function git {
            if ($args[2] -eq 'rev-parse') {
                $global:LASTEXITCODE = 0
                if ($args[3] -eq '--abbrev-ref') { return 'main' }
                return 'a' * 40
            }
            if ($args[2] -eq 'tag') {
                $calls.Add("git $($args[2..($args.Count - 1)] -join ' ')")
                $global:LASTEXITCODE = 0
                return
            }
            if ($args[2] -eq 'push') {
                $calls.Add("git $($args[2..($args.Count - 1)] -join ' ')")
                $global:LASTEXITCODE = 0
                return
            }
            & git.exe @args
        }
        function gh {
            $calls.Add("gh $($args -join ' ')")
            if ($args[0] -eq 'auth') { $global:LASTEXITCODE = 0; return }
            if ($args[0] -eq 'release' -and $args[1] -eq 'view') {
                if ($mockViewMode -eq 'exists') {
                    $global:LASTEXITCODE = 0
                    return '{"assets":[{"name":"neovi-win64.zip"},{"name":"NeoVI-Setup.exe"}]}'
                }
                if ($mockViewMode -eq 'missing') {
                    $global:LASTEXITCODE = 1
                    Write-Error 'release not found'
                    return
                }
                $global:LASTEXITCODE = 1
                Write-Error 'HTTP 500: server error'
                return
            }
            $global:LASTEXITCODE = 0
        }

        # Existing release without -Replace must fail before creating or pushing any tag/branch.
        try {
            & $releaseScript -From $publishPkg -Publish -SkipTests
            throw 'Expected -Publish without -Replace to fail.'
        } catch {
            if ($_.Exception.Message -notmatch 'already exists') { throw }
        }
        if ($calls | Where-Object { $_ -match '^git (tag -a|push)' }) {
            throw "Mutated git before rejecting duplicate release: $($calls -join '; ')"
        }

        # Non-404 gh release view failure must fail before creating or pushing any tag/branch.
        $calls.Clear()
        $mockViewMode = 'error'
        try {
            & $releaseScript -From $publishPkg -Publish -SkipTests
            throw 'Expected -Publish to fail on gh release view error.'
        } catch {
            if ($_.Exception.Message -notmatch 'HTTP 500') { throw }
        }
        if ($calls | Where-Object { $_ -match '^git (tag -a|push)' }) {
            throw "Mutated git after gh release view error: $($calls -join '; ')"
        }

        # -Replace uploads with --clobber, deletes stale NeoVI-Setup.exe, edits metadata, and never deletes the release.
        $calls.Clear()
        $mockViewMode = 'exists'
        & $releaseScript -From $publishPkg -Publish -Replace -SkipTests
        if ($calls | Where-Object { $_ -match '^gh release delete ' }) {
            throw "Unexpected gh release delete on -Replace: $($calls -join '; ')"
        }
        $viewIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^gh release view ' })
        $tagIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^git tag -a ' })
        $uploadIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^gh release upload .* --clobber' })
        $delAssetIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^gh release delete-asset v1\.2\.3 NeoVI-Setup\.exe ' })
        $editIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^gh release edit v1\.2\.3 .* --draft=false --prerelease=false$' })
        if ($viewIdx -lt 0 -or $tagIdx -le $viewIdx -or $uploadIdx -le $tagIdx -or $delAssetIdx -le $uploadIdx -or $editIdx -le $delAssetIdx) {
            throw "Unexpected -Replace sequence: $($calls -join ' | ')"
        }

        # Missing remote release creates it after git checks and push.
        $calls.Clear()
        $mockViewMode = 'missing'
        & $releaseScript -From $publishPkg -Publish -SkipTests
        $createIdx = $calls.FindIndex([Predicate[string]]{ param($c) $c -match '^gh release create v1\.2\.3 ' })
        if ($createIdx -lt 0 -or ($calls | Where-Object { $_ -match '^gh release (upload|delete|edit)' })) {
            throw "Unexpected create sequence: $($calls -join ' | ')"
        }

        # Non-exempt untracked file must still be rejected by release.ps1 -Publish.
        Set-FixtureFile 'launcher/src-tauri/icons/icon-8.png' 'unexpected'
        try {
            try {
                & $releaseScript -From $publishPkg -Publish -SkipTests
                throw 'Expected -Publish to reject icon-8.png.'
            } catch {
                if ($_.Exception.Message -notmatch 'icon-8\.png') { throw }
            }
        } finally {
            Remove-Item -LiteralPath (Join-Path $fixture 'launcher/src-tauri/icons/icon-8.png')
        }
        } finally {
            $env:NEOVI_WORKSPACE = $prevPubWorkspace
        }
    }
    Remove-Item -LiteralPath $publishPkg -Recurse -Force

    Set-FixtureFile $lock ("[[package]]`n$package" -replace '1\.2\.3', '1.2.4')
    Assert-PackageFailure 'versions disagree: .*Cargo\.lock=1\.2\.4'
    Set-FixtureFile $lock ("[[package]]`n$package" -replace 'neovi-launcher', 'other')
    Assert-PackageFailure 'Expected one neovi-launcher package'
    Set-FixtureFile $lock "[[package]]`n$package"
    Set-FixtureFile 'apps/larp/Cargo.toml' ($larpCargo -replace '1\.2\.3', '1.2.4')
    Assert-PackageFailure 'versions disagree: .*apps/larp/Cargo\.toml=1\.2\.4'
    Set-FixtureFile 'apps/larp/Cargo.toml' ($larpCargo -replace 'version = "1\.2\.3"', 'version.workspace = true')
    Assert-PackageFailure "Package 'larp' has no explicit version"
    Set-FixtureFile 'apps/larp/Cargo.toml' $larpCargo
    Set-FixtureFile 'Cargo.lock' ("version = 4`n`n$($larpLock -replace '1\.2\.3', '1.2.4')`n$sourcedLarpLock`n$internalLocks")
    Assert-PackageFailure 'versions disagree: .*Cargo\.lock \(larp\)=1\.2\.4'
    Set-FixtureFile 'Cargo.lock' ("version = 4`n`n$sourcedLarpLock`n$internalLocks")
    Assert-PackageFailure 'Expected one larp package'
    Set-FixtureFile 'Cargo.lock' $rootLock
    Set-FixtureFile 'VERSION' "1.2.4`n"
    Assert-PackageFailure 'versions disagree'
    Set-FixtureFile 'VERSION' "1.2.3`n"
    Set-FixtureFile 'launcher/package.json' '{}'
    Assert-PackageFailure 'versions disagree'
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    foreach ($bad in 'missing', "$list];", ($list + '"aaaaaaaaaaaaaaaa.pixel", UNKNOWN];')) {
        Set-FixtureFile $rust $bad
        Assert-PackageFailure 'RETIRED'
    }
    Set-FixtureFile $rust ($list + '"aaaaaaaaaaaaaaaa.pixel"];')
    Set-FixtureFile 'launcher/src-tauri/icons/icon-8.png' 'unexpected'
    Assert-PackageFailure '\?\? launcher/src-tauri/icons/icon-8\.png'
    Remove-Item -LiteralPath (Join-Path $fixture 'launcher/src-tauri/icons/icon-8.png')
    Set-FixtureFile 'shaders/replace/local.hlsli' 'untracked'
    Assert-PackageFailure '\?\? shaders/replace/local\.hlsli'
    Set-FixtureFile 'target/shader-replace/bbbbbbbbbbbbbbbb.compute.dxil' ('1' * 32)
    Set-FixtureFile "target/shader-replace/$shadow.dxil" ('0' * 32)
    Set-FixtureFile "target/$odName" ('2' * 32)
    & $packager -TargetDir $target -Dist $fixtureDist -SkipBuild -SkipInstaller -AllowDirty

    # Confirm -Bump patch updates only release-facing manifests and local larp in Cargo.lock
    # while keeping [workspace.package] and all 13 internal crates pinned at 0.1.0.
    $global:LASTEXITCODE = 0
    & $setVersion -Bump patch -RepoRoot $fixture
    if ($LASTEXITCODE -ne 0) { throw 'set-version.ps1 -Bump patch failed.' }
    $global:LASTEXITCODE = 0
    & $setVersion -Check -RepoRoot $fixture
    if ($LASTEXITCODE -ne 0) { throw 'set-version.ps1 -Check failed after -Bump patch.' }
    if (([IO.File]::ReadAllText((Join-Path $fixture 'VERSION'), [Text.Encoding]::UTF8)).Trim() -cne '1.2.4') {
        throw 'VERSION did not bump to 1.2.4.'
    }
    $bumpedRootCargo = [IO.File]::ReadAllText((Join-Path $fixture 'Cargo.toml'), [Text.Encoding]::UTF8)
    if ($bumpedRootCargo -cne $rootCargo) {
        throw "Cargo.toml [workspace.package] changed during -Bump patch: $bumpedRootCargo"
    }
    $bumpedLarpCargo = [IO.File]::ReadAllText((Join-Path $fixture 'apps\larp\Cargo.toml'), [Text.Encoding]::UTF8)
    if ($bumpedLarpCargo -cne ($larpCargo -replace '1\.2\.3', '1.2.4')) {
        throw "apps/larp/Cargo.toml did not bump cleanly to 1.2.4: $bumpedLarpCargo"
    }
    $bumpedLock = [IO.File]::ReadAllText((Join-Path $fixture 'Cargo.lock'), [Text.Encoding]::UTF8)
    $expectedLock = "version = 4`n`n$($larpLock -replace '1\.2\.3', '1.2.4')`n$sourcedLarpLock`n$internalLocks"
    if ($bumpedLock -cne $expectedLock) {
        throw "Cargo.lock did not keep internal crates at 0.1.0 or bump local larp to 1.2.4.`n$bumpedLock"
    }
    $bumpedPkgJson = ([IO.File]::ReadAllText((Join-Path $fixture 'launcher\package.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json).version
    $bumpedTauriConf = ([IO.File]::ReadAllText((Join-Path $fixture 'launcher\src-tauri\tauri.conf.json'), [Text.Encoding]::UTF8) | ConvertFrom-Json).version
    if ($bumpedPkgJson -cne '1.2.4' -or $bumpedTauriConf -cne '1.2.4') {
        throw "Launcher JSON manifests did not bump to 1.2.4 ($bumpedPkgJson, $bumpedTauriConf)."
    }
    $bumpedTauriCargo = [IO.File]::ReadAllText((Join-Path $fixture 'launcher\src-tauri\Cargo.toml'), [Text.Encoding]::UTF8)
    $bumpedTauriLock = [IO.File]::ReadAllText((Join-Path $fixture 'launcher\src-tauri\Cargo.lock'), [Text.Encoding]::UTF8)
    if ($bumpedTauriCargo -notmatch '(?m)^version\s*=\s*"1\.2\.4"\s*$' -or
        $bumpedTauriLock -notmatch '(?m)^version\s*=\s*"1\.2\.4"\s*$') {
        throw 'Launcher Cargo manifests did not bump to 1.2.4.'
    }
    $bumpedChangelog = [IO.File]::ReadAllText((Join-Path $fixture 'CHANGELOG.md'), [Text.Encoding]::UTF8)
    if ($bumpedChangelog -notmatch '(?m)^## 1\.2\.4\b') {
        throw "CHANGELOG.md did not insert 1.2.4 heading: $bumpedChangelog"
    }
    Write-Host 'Release packaging checks passed.'
} finally {
    if ($null -eq $previousWorkspace) { Remove-Item -LiteralPath Env:NEOVI_WORKSPACE -ErrorAction SilentlyContinue }
    else { $env:NEOVI_WORKSPACE = $previousWorkspace }
    if ((Test-Path -LiteralPath $fixture) -and (Resolve-Path -LiteralPath $fixture).ProviderPath -eq $fixture -and
        $fixture.StartsWith($temp, [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $fixture -Recurse -Force
    }
}
