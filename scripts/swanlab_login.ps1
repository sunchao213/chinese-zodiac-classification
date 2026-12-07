$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:SWANLAB_ROOT = Join-Path $projectRoot '.cache\swanlab'
$env:TEMP = Join-Path $projectRoot '.cache\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:SWANLAB_ROOT | Out-Null
Write-Host '请按 SwanLab 官方提示完成登录。密钥只在本机输入，不要发到聊天或提交到仓库。'
& '.\.venv\Scripts\python.exe' -m swanlab login --local
if ($LASTEXITCODE -ne 0) { throw 'SwanLab 登录未完成。' }
Write-Host '项目级凭据保存在 E 盘项目的 .swanlab 目录，已被 Git 忽略。'
