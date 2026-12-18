param(
    [Parameter(Position=0)]
    [ValidateSet('train', 'replay', 'test', 'view', 'chart')]
    [string]$Mode = 'train',
    [ValidateRange(1, 100)]
    [int]$Generations = 100,
    [int]$Population = 100,
    [int]$Frames = 350,
    [int]$Seed = 7,
    [switch]$BothFields,
    [string]$Blender = $env:BLENDER_EXE
)
$ErrorActionPreference = 'Stop'
if (-not $Blender) {
    $blenderCommand = Get-Command blender -ErrorAction SilentlyContinue
    if ($blenderCommand) { $Blender = $blenderCommand.Source }
}
if (-not $Blender) {
    $localBlender = 'C:\Portable_Software\blender-4.5.4-windows-x64\blender.exe'
    if (Test-Path -LiteralPath $localBlender) { $Blender = $localBlender }
}
if (-not $Blender -or -not (Test-Path -LiteralPath $Blender)) {
    throw 'Blender was not found. Set BLENDER_EXE or pass -Blender followed by its full path.'
}
if ($Mode -eq 'view') {
    $replayFile = Join-Path $PSScriptRoot 'output\replay.blend'
    if (-not (Test-Path -LiteralPath $replayFile)) { throw 'Train first to create output\replay.blend.' }
    & $Blender --disable-autoexec $replayFile
    exit $LASTEXITCODE
}
$blenderArgs = @('--factory-startup', '--background', '--disable-autoexec',
    (Join-Path $PSScriptRoot 'start.blend'), '--python-exit-code', '1',
    '--python', (Join-Path $PSScriptRoot 'experiment.py'), '--', $Mode)
if ($Mode -eq 'train') {
    $blenderArgs += @('--generations', "$Generations", '--population', "$Population",
                     '--frames', "$Frames", '--seed', "$Seed")
    if ($BothFields) { $blenderArgs += '--both-fields' }
} elseif ($Mode -eq 'replay') {
    $blenderArgs += @('--output', (Join-Path $PSScriptRoot 'output\replay.blend'))
}
& $Blender @blenderArgs
exit $LASTEXITCODE
