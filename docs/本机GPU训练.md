# 本机RTX 4060训练

本机已检测到NVIDIA GeForce RTX 4060 Laptop GPU，显存约8GB。原`.venv`是CPU运行环境；新的`.venv-gpu`仅用于GPU训练，均位于E盘。不要在GPU环境中安装`requirements.txt`，该文件指定了CPU版飞桨。

## 本机短测结果（2026年12月8日）

GPU版飞桨3.2.2、CUDA 11.8运行库已安装到`.venv-gpu`。`pip check`及飞桨官方GPU运算检查通过。

| 模型 | 平均训练批次 | 推算每轮（含验证） | 推算5轮 | 推算20轮 |
| --- | --- | --- | --- | --- |
| VGG16 | 0.189秒 | 1.47分钟 | 7.34分钟 | 29.36分钟 |
| ResNet18 | 0.094秒 | 0.75分钟 | 3.75分钟 | 14.99分钟 |

以上使用真实数据短测，输入224、batch size 16；不是完整实验耗时。5轮VGG16建议预留10–15分钟，ResNet18预留5–10分钟。两种模型各6组、每组20轮的计算与数据加载时间线性外推约4.4小时，可先预留6–8小时；强增强、散热降频、保存和其它程序竞争都可能使时间增加。短测不替代实际运行记录，也不算一次正式调参实验。

原CPU VGG16第一轮记录约18小时，但包含进程存续时间；后两轮增量约2.94和2.16小时，不能将第一轮18小时直接外推整套实验耗时。

## 安装与检查

项目根目录的PowerShell运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_gpu.ps1
```

脚本使用飞桨官方的Windows、Python 3.12、CUDA 11.8版`paddlepaddle-gpu==3.2.2`，下载包包含所需运行库。本机NVIDIA驱动须正常，运行`nvidia-smi`能显示GPU。下载、环境和缓存均放在项目目录。安装结束后会验证CUDA可用、GPU数量及真实GPU运算；失败时不要启动长训练。

## 测量速度

```powershell
.\.venv-gpu\Scripts\python.exe scripts/benchmark_gpu.py --data-root ..\zodiac_dataset_clean --model vgg16 --output .cache/vgg16-gpu-benchmark.json
.\.venv-gpu\Scripts\python.exe scripts/benchmark_gpu.py --data-root ..\zodiac_dataset_clean --model resnet18 --output .cache/resnet18-gpu-benchmark.json
```

使用224像素输入、batch size 16、真实训练/验证图片与ImageNet预训练网络，预热3步后计时20个训练批次和5个验证批次。只测速度，不保存训练权重、不读取测试集，也不算一次正式调参实验。估计不包含初次加载、数据指纹、保存与绘图，且短测不能完全代表长时间散热后的速度。电脑接电、保持通风并避免休眠。

## 正式训练

使用新的输出目录从ImageNet预训练权重开始，不覆盖CPU训练结果：

```powershell
.\.venv-gpu\Scripts\python.exe -m zodiac train --data-root ..\zodiac_dataset_clean --config configs/vgg16.json --output runs/vgg16_gpu_baseline --epochs 5 --batch-size 16 --device gpu:0
```

若显存不足，用新目录加`--batch-size 8`重试。现有训练工具不支持从旧最佳权重精确续训。不要同时运行多组长训练争抢显存；先完整跑完这一组，查看验证成绩再安排下一组。

## 评估与演示

```powershell
.\.venv-gpu\Scripts\python.exe -m zodiac evaluate --data-root ..\zodiac_dataset_clean --checkpoint runs/vgg16_gpu_baseline --split valid --device gpu:0
.\.venv\Scripts\python.exe -m streamlit run app.py
```

GPU训练与CPU演示使用同一套权重及元数据文件，完成后网页可选择新模型。演示、发布模型均无需安装GPU版。按[统一训练与模型发布](统一训练与模型发布.md)打包与分享即可。

## 自动完成12组对比（含早停）

2026年12月8日已完成的VGG16 GPU基线共5轮，训练循环用时约7分21秒，最佳为第4轮：验证准确率84.64%、Macro F1 0.8508。第5轮验证准确率82.92%，使用时应加载已保存的最佳权重。已有ResNet18 CPU基线最佳验证准确率91.22%、Macro F1 0.9120。上述成绩都不是测试集成绩，CPU运行记录含暂停，不能据此计算GPU加速比。

后续正式对比另存到`runs/experiments_gpu_20261208`：两种模型各6组，共12组，每组最多20轮。两份已有5轮基线保留为先期记录，不冒充这12组已经完成。所有正式组统一使用相同数据划分、224像素、batch size 16、seed 42、ImageNet预训练初始化和早停规则，每组均重新初始化，不是接着旧权重精确续训。

| 编号 | 优化器 | 学习率 | 数据增强 |
| --- | --- | --- | --- |
| A | Adam | 0.0001 | basic |
| B | Adam | 0.0003 | basic |
| C | Adam | 0.00003 | basic |
| D | Momentum SGD | 0.001 | basic |
| E | Adam | 0.0001 | none |
| F | Adam | 0.0001 | strong |

D同时调整优化器和对应学习率，是优化方案比较，不能将结果完全归因于优化器本身。其余组分别与同模型A组比较。

早停仅监测验证准确率：连续4轮未比早停参考最佳值提升超过0.001（0.1个百分点）即结束该组。小幅提高即使不足以重置早停计数，仍会保存准确率最高的权重。元数据记录实际完成轮数、最佳轮次和停止原因。默认单次训练不启用早停，须显式传入参数或配置。

首次启动批量任务（已启动时不要重复执行）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_gpu_experiments.ps1
```

脚本在后台串行运行，不打开新窗口；关闭查看日志的终端不会主动停止后台任务。保持电脑接电、通风，避免休眠、关机和同时运行另一组训练。仍运行的队列会拒绝重复启动。

查看当前组与已完成数量：

```powershell
Get-Content .\runs\experiments_gpu_20261208\queue_status.json
Import-Csv .\runs\experiments_gpu_20261208\experiment_table.csv | Format-Table experiment,status,completed_epochs,best_valid_accuracy
```

当前组运行时日志位于批量目录内，如`resnet18_A.log`，完成后移动到`resnet18_A/train.log`。每组的`history.csv`按轮更新，`best.pdparams`保存当前最佳权重，完整队列进度见`queue.log`，启动错误见`queue_errors.log`。脚本只读取训练和验证数据，不执行最终测试，也不自动上传权重。

如果队列退出，先根据错误日志处理原因。`-Resume`只跳过配置、数据版本相同且已完成的组；不支持恢复某组训练的优化器状态，遇到未完成目录会拒绝覆盖。应保留该目录，选择新的`-OutputRoot`重跑，或人工整理后恢复队列。不要删除已有权重来强行重试。

需要前台运行并自选目录时：

```powershell
.\.venv-gpu\Scripts\python.exe -u scripts/run_experiments.py --data-root ..\zodiac_dataset_clean --output-root runs/experiments_gpu_new --device gpu:0 --epochs 20 --early-stopping-patience 4 --early-stopping-min-delta 0.001 --run
```

全部结束后用`scripts/summarize_runs.py`汇总验证成绩，分析各参数影响并确定最终模型，再进行最终测试与模型发布。早停使每组实际轮数不同，应在报告中列明，不能都填写成完成20轮。
