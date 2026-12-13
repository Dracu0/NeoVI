<#
.SYNOPSIS
Inspect, verify, archive, install or roll back local NeoVI packages.
.PARAMETER Keep
For tidy, keep this many builds per version from this checkout. Older builds move to archive.
.PARAMETER From
A build folder name, a directory, an archived version such as v0.3.6, or latest
(the newest build from this checkout for VERSION). Never publishes or launches.
.EXAMPLE
.\scripts\workspace.ps1 list
.EXAMPLE
.\scripts\workspace.ps1 install -From latest
.EXAMPLE
.\scripts\workspace.ps1 rollback
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Position=0)]
    [ValidateSet('paths','list','verify','archive','install','rollback','tidy')]
    [string]$Action = 'paths',
    [string]$From = 'latest',
    [ValidateRange(1,10000)] [int]$Keep = 5
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'lib\workspace.ps1')
. (Join-Path $PSScriptRoot 'lib\packages.ps1')
. (Join-Path $PSScriptRoot 'lib\install.ps1')
$layout = Get-NeoWorkspace (Split-Path -Parent $PSScriptRoot)
if ($Action -in 'paths','list','rollback','tidy' -and $PSBoundParameters.ContainsKey('From')) {
    throw "-From does not apply to $Action."
}
if ($Action -ne 'tidy' -and $PSBoundParameters.ContainsKey('Keep')) { throw '-Keep is only valid for tidy.' }
switch ($Action) {
    'tidy' {
        $groups = Get-NeoHistory $layout | Where-Object {
            $_.Kind -eq 'Builds' -and $_.Local -and $_.Id -match '^\d{8}-\d{9}Z-[a-f0-9]{12}(-dirty)?-[a-f0-9]{8}$'
        } | Group-Object Version
        foreach ($group in $groups) {
            foreach ($build in $group.Group | Sort-Object Id -Descending | Select-Object -Skip $Keep) {
                $folder = Get-Item -LiteralPath $build.Path -Force
                $archiveDir = Join-Path $layout.Root "archive\builds\$($group.Name)"
                $dest = Join-Path $archiveDir $build.Id
                if ($folder.Parent.Parent.FullName -ne $layout.Builds -or $folder.LinkType -or $folder.Parent.LinkType) {
                    throw "Unexpected build directory '$folder'."
                }
                if ($PSCmdlet.ShouldProcess($folder.FullName, "Move to $dest")) {
                    [void][IO.Directory]::CreateDirectory($archiveDir)
                    [IO.Directory]::Move($folder.FullName, $dest)
                    $dest
                }
            }
        }
    }
    'paths' { $layout }
    'list' { Get-NeoHistory $layout | Sort-Object Built, Id -Descending }
    'rollback' { if ($PSCmdlet.ShouldProcess($layout.Run, 'Restore previous install')) { Set-NeoInstall $layout -Rollback } }
    default {
        $directory = Resolve-NeoPackage $layout $From
        switch ($Action) {
            'verify' { Read-NeoPackage $directory | Select-Object tag, buildId, commit, builtAtUtc }
            'archive' { if ($PSCmdlet.ShouldProcess($directory, 'Archive package')) { Save-NeoRelease $layout $directory } }
            'install' { if ($PSCmdlet.ShouldProcess($layout.Run, "Install $directory")) { Set-NeoInstall $layout $directory } }
        }
    }
}
