param(
    [switch]$Execute,
    [switch]$AllowCpu,
    [switch]$SkipExisting,
    [switch]$Resume,
    [int]$Limit = 0,
    [int]$Epochs = 100,
    [int]$Workers = 4,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$V2Root = Split-Path -Parent $ScriptDir
$arguments = @(
    (Join-Path $ScriptDir "run_formal.py"),
    "--python", $Python,
    "--epochs", $Epochs,
    "--workers", $Workers
)

if ($Execute) { $arguments += "--execute" }
if ($AllowCpu) { $arguments += "--allow-cpu" }
if ($SkipExisting) { $arguments += "--skip-existing" }
if ($Resume) { $arguments += "--resume" }
if ($Limit -gt 0) { $arguments += @("--limit", $Limit) }

& $Python @arguments
exit $LASTEXITCODE
