param(
    [string]$PythonCommand = 'py',
    [string]$IndexUrl = 'https://pypi.org/simple'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
New-Item -ItemType Directory -Force -Path (Join-Path $projectRoot '.cache\tmp') | Out-Null
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $projectRoot '.cache\pip'
$env:PADDLE_HOME = Join-Path $projectRoot '.cache\paddle'
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $PythonCommand -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '需要先安装 Python 3.12，并确保 py 启动器可用。' }
}
& '.\.venv\Scripts\python.exe' -m pip install --index-url $IndexUrl -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请检查网络及 Python 版本。' }
& '.\.venv\Scripts\python.exe' -c "import paddle; print('Paddle:', paddle.__version__); print('CUDA build:', paddle.is_compiled_with_cuda())"
if ($LASTEXITCODE -ne 0) { throw '飞桨加载失败，环境尚未就绪。' }
& '.\.venv\Scripts\python.exe' -m pip check
if ($LASTEXITCODE -ne 0) { throw '依赖兼容性检查失败。' }
Write-Host '环境已放在当前项目文件夹中。训练命令见 README.md。'

