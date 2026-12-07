# 使用SwanLab共享训练指标

可以使用[SwanLab](https://swanlab.cn/)代替W&B，本机已安装0.10.6版本，离线记录已验证。在线可用性、账号及团队权限仍需在你自己的账号下确认。

先在网站注册或登录，然后在项目目录执行：

```powershell
.\scripts\swanlab_login.ps1
```

按SDK提示在本机输入密钥，不要发送到聊天或上传GitHub。登录文件位于E盘项目的`.swanlab/`中，已被Git忽略。新电脑可先安装`requirements-swanlab.txt`；AI Studio已有GPU框架时只安装`swanlab==0.10.6`及缺少的辅助依赖。

新训练同步指标：

```powershell
.\.venv\Scripts\python.exe -m zodiac train --data-root ..\zodiac_dataset_clean --config configs/resnet18.json --output runs/resnet18_shared --epochs 5 --swanlab
```

个人账号下可省略workspace；团队空间使用`--swanlab-workspace 你的空间标识`。组员须具有相应项目访问权限，分享终端显示的看板链接即可。

已经训练中的实验无需停止，另开终端执行登录，然后运行：

```powershell
.\.venv\Scripts\python.exe scripts/share_existing_run.py --run-dir runs/resnet18_baseline --provider swanlab --follow
```

每轮训练结束后同步已有history.csv。Ctrl+C只停止这个同步器，不会停止另一终端的原训练。

新训练加`--swanlab-mode offline`、旧日志回传加`--mode offline`可离线记录，此时组员尚不能在线观看。日志目录写在实验目录的tracking.json，之后可以用SwanLab官方sync命令上传。

共享内容包括损失、准确率、验证F1、参数和最佳轮次；已关闭终端捕获、代码、Git、硬件与系统信息自动采集。不自动上传原图或权重。SDK仍保存必要运行记录。权重使用本仓库Releases共享，见[组员下载模型](组员下载模型.md)。
