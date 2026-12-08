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
