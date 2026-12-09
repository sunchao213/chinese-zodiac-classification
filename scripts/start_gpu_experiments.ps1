param(
    [string]$OutputRoot = 'runs/experiments_gpu_20261208',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$gpuPython = Join-Path $projectRoot '.venv-gpu/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $gpuPython)) { throw 'GPU Python missing; run scripts/setup_gpu.ps1 first.' }
if ([IO.Path]::IsPathRooted($OutputRoot)) { throw 'OutputRoot must be relative to the project.' }
$output = [IO.Path]::GetFullPath((Join-Path $projectRoot $OutputRoot))
if (-not $output.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'OutputRoot must stay inside the project.'
}
New-Item -ItemType Directory -Force -Path $output | Out-Null
$pidFile = Join-Path $output 'queue.pid'
if (Test-Path -LiteralPath $pidFile) {
    $previousId = [int](Get-Content -LiteralPath $pidFile -Raw)
    if (Get-Process -Id $previousId -ErrorAction SilentlyContinue) {
        throw "Queue process $previousId is still running; do not start a second queue."
    }
}
if ((Test-Path -LiteralPath (Join-Path $output 'queue_status.json')) -and -not $Resume) {
    throw 'An existing queue is present; use -Resume for completed runs or choose another OutputRoot.'
}
$env:TEMP = Join-Path $projectRoot '.cache/tmp'
$env:TMP = $env:TEMP
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
$env:PADDLE_HOME = Join-Path $projectRoot '.cache/paddle'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$arguments = @('-u', 'scripts/run_experiments.py', '--data-root', '../zodiac_dataset_clean',
    '--output-root', ('"' + $output + '"'), '--device', 'gpu:0', '--epochs', '20',
    '--early-stopping-patience', '4', '--early-stopping-min-delta', '0.001', '--run')
if ($Resume) { $arguments += '--resume' }
$process = Start-Process -FilePath $gpuPython -ArgumentList $arguments -WorkingDirectory $projectRoot `
    -WindowStyle Hidden -RedirectStandardOutput (Join-Path $output 'queue.log') `
    -RedirectStandardError (Join-Path $output 'queue_errors.log') -PassThru
Set-Content -LiteralPath $pidFile -Value $process.Id -Encoding ascii
Write-Host "GPU experiment queue started: PID=$($process.Id)"
Write-Host "Status: $output/queue_status.json"
Write-Host "Live progress: Get-Content '$output/resnet18_A.log' -Tail 15 -Wait"
