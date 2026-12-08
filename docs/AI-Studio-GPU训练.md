# 在AI Studio GPU上训练

建议只把训练迁到AI Studio；本机Streamlit演示、GitHub代码仓库和组员使用流程保持原样。云端训练完成后打包下载权重，再发布到GitHub Releases。

## 1. 创建GPU Notebook

在百度AI Studio创建Notebook/项目，选择可用GPU资源，启动后打开终端。先确认平台提供CUDA版飞桨：

```bash
nvidia-smi
python -c "import paddle; print('Paddle:', paddle.__version__); print('CUDA build:', paddle.device.is_compiled_with_cuda()); print('GPU count:', paddle.device.cuda.device_count())"
```

`CUDA build`应为`True`，GPU数量应大于0。如果平台当前选的是CPU环境，先切换/重建GPU环境，不要继续启动长训练。

## 2. 获取代码

在Notebook终端执行：

```bash
cd /home/aistudio/work
git clone -b main https://github.com/sunchao213/chinese-zodiac-classification.git
cd chinese-zodiac-classification
```

如果AI Studio项目已连接仓库或已导入代码，进入对应项目目录即可，不要重复克隆。

**不要在AI Studio直接运行`pip install -r requirements.txt`。** 该文件固定的是本机CPU版`paddlepaddle`，可能覆盖平台预装的GPU版。先检查已有包：

```bash
python -c "import paddle, numpy, PIL, matplotlib; print('paddle',paddle.__version__,'cuda',paddle.device.is_compiled_with_cuda()); print('numpy',numpy.__version__)"
```

若仅缺Matplotlib，再按平台说明补装Matplotlib；不要为解决无关依赖而重装Paddle、CUDA或NumPy。

## 3. 上传已整理数据集

在AI Studio的数据集管理界面上传本机`E:\人工智能\zodiac_dataset_clean`中的整理后数据，或打包该**已整理数据集**后上传并解压。不要重新随机切分，不要把整个原始下载包当成整理后的数据集。应保留`classes.json`、`train/valid/test`目录和三个清单文件。

确认Notebook能访问数据目录。例如：

```bash
find /home/aistudio -maxdepth 4 -name train.txt -print
```

下面把`/实际挂载目录/zodiac_dataset_clean`替换为上一步查到的路径。先做数据检查；应有8315张图片，解码失败和跨集合精确重复均为0：

```bash
export DATA_ROOT=/实际挂载目录/zodiac_dataset_clean
python -m zodiac check-data --data-root "$DATA_ROOT" --check-images
```

若平台的项目目录不在默认`/home/aistudio/work`，将结果输出指定到AI Studio的持久工作目录。训练输出目录不要放在临时缓存挂载点。

## 4. 启动GPU训练

本机正在运行的CPU任务不会迁移到云端；本方案从ImageNet预训练权重重新开始。使用全新的输出目录，避免覆盖已有结果。

```bash
python -m zodiac train \
  --data-root "$DATA_ROOT" \
  --config configs/vgg16.json \
  --output runs/vgg16_aistudio_gpu5 \
  --epochs 5 \
  --batch-size 16 \
  --device gpu:0
```

如果显存不足，停止该任务、确认输出目录内容后，用**新的输出目录**和`--batch-size 8`重跑。不要只根据GPU型号猜测可用显存；先在平台确认其分配给Notebook的显存。训练每结束一轮会保存当前最佳权重`best.pdparams`和`history.csv`，终端出现`Saved best checkpoint`才表示命令正常完成。保持云端会话/算力实例运行，确认平台的Notebook停止规则与持久存储规则。

评估仍用原固定验证集：

```bash
python -m zodiac evaluate --data-root "$DATA_ROOT" --checkpoint runs/vgg16_aistudio_gpu5 --split valid --device gpu:0
python scripts/summarize_runs.py
```

测试集保留到选择好最终方案后再评估；每次调参使用新的输出目录并记录改动原因和验证结果。

## 5. 把权重带回本机并分享

只打包已完成且确认使用正式数据训练的模型，不发布`smoke_only`流程检查模型：

```bash
python scripts/package_checkpoint.py \
  --checkpoint runs/vgg16_aistudio_gpu5 \
  --output /home/aistudio/work/vgg16-aistudio-gpu5.zip
sha256sum /home/aistudio/work/vgg16-aistudio-gpu5.zip
```

从AI Studio文件浏览器下载ZIP和对应`.zip.sha256`。在本机校验后解压到仓库的`runs/`：

```powershell
Get-FileHash .\vgg16-aistudio-gpu5.zip -Algorithm SHA256
```

再运行本机识别页面验证，并将ZIP与校验文件作为新版本附件上传到GitHub Releases。**训练不会自动同步到GitHub**，也不要把数据集提交到代码仓库。

## 迁移边界

当前正在运行的本地VGG16不能把Python进程或准确的优化器状态直接转移到AI Studio。检查点按轮保存；如停止本地训练，已写出的最佳权重和历史CSV会保留在本机，但该CLI目前不支持从中精确续训。新云端实验从预训练初始化开始，单独命名并记录，不与本地实验混为一个连续运行。
