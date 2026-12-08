param(
    [string]$IndexUrl = 'https://mirrors.aliyun.com/pypi/simple'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$gpuPython = Join-Path $projectRoot '.venv-gpu\Scripts\python.exe'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:PADDLE_HOME = Join-Path $projectRoot '.cache\paddle'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
if (-not (Test-Path -LiteralPath $gpuPython)) {
    $cpuPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $cpuPython) {
        & $cpuPython -m venv .venv-gpu
    } else {
        & py -3.12 -m venv .venv-gpu
    }
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 environment creation failed.' }
}
# This official wheel targets Windows x64, CPython 3.12 and CUDA 11.8.
# CUDA runtime libraries are supplied by the wheel; keep the NVIDIA driver installed.
$wheel = 'https://paddle-whl.cdn.bcebos.com/stable/cu118/paddlepaddle-gpu/paddlepaddle_gpu-3.2.2-cp312-cp312-win_amd64.whl'
$wheelCache = Join-Path $projectRoot '.cache\wheels'
$localWheel = Join-Path $wheelCache 'paddlepaddle_gpu-3.2.2-cp312-cp312-win_amd64.whl'
if (Test-Path -LiteralPath $localWheel) { $wheel = $localWheel }
& $gpuPython -m pip install --find-links $wheelCache --index-url $IndexUrl 'numpy==1.26.4' 'setuptools==75.8.0' 'Pillow==11.3.0' 'matplotlib==3.10.7' $wheel
if ($LASTEXITCODE -ne 0) { throw 'GPU dependencies failed to install.' }
& $gpuPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
& $gpuPython -c "from zodiac import common; import paddle; print('Paddle:', paddle.__version__); print('CUDA build:', paddle.device.is_compiled_with_cuda()); print('GPU count:', paddle.device.cuda.device_count()); assert paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0; paddle.set_device('gpu:0'); paddle.utils.run_check()"
if ($LASTEXITCODE -ne 0) { throw 'GPU execution check failed; do not start long training yet.' }
Write-Host 'GPU training environment ready: .venv-gpu. CPU demo environment remains .venv.'
