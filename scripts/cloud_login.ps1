$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$cloudDirectory = Join-Path $projectRoot '.cache\wandb'
New-Item -ItemType Directory -Force -Path $cloudDirectory | Out-Null
$env:NETRC = Join-Path $cloudDirectory 'netrc'
$env:WANDB_CONFIG_DIR = Join-Path $cloudDirectory 'config'
$env:WANDB_CACHE_DIR = Join-Path $cloudDirectory 'cache'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
Write-Host '请在接下来的登录提示中输入你自己的 W&B API key，不要发到聊天或提交到仓库。'
& '.\.venv\Scripts\python.exe' -m wandb login
if ($LASTEXITCODE -ne 0) { throw 'W&B 登录未完成。' }
Write-Host '当前终端已配置好云端登录。请在同一终端运行带 --wandb 的训练或同步命令。'
