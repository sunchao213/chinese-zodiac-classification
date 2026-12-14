# 将已训练项目放到AI Studio

本组已完成训练。当前目标是在AI Studio运行并公开项目，不需要再训练一遍。可以先使用飞桨CPU环境运行Notebook预测；需要重做GPU训练时再参考[AI Studio GPU训练](AI-Studio-GPU训练.md)。

## 1 准备两个文件

本机上传目录为 `E:\人工智能\aistudio_upload`：

| 文件 | 内容 |
| --- | --- |
| `chinese-zodiac-aistudio-final.zip` | 最新代码、`AI_Studio_运行.ipynb`、两个最终模型及实验记录，约97 MB |
| `zodiac_dataset_clean-8315-images.zip` | 整理后完整数据，约1.41 GB，训练7076/验证638/测试601张 |

使用新的运行包，旧的 `chinese-zodiac-classification-main-004a19a.zip` 不包含最新功能和最终权重。完整数据ZIP与本机 `E:\人工智能\zodiac_dataset_clean` 已逐文件核对一致。

## 2 创建项目与上传

在AI Studio创建一个可以运行Python的Notebook项目，选择带PaddlePaddle的环境。优先接近本项目的PaddlePaddle 3.2.2；只做预测可以先用CPU，不必等待GPU。GPU环境也能按Notebook中的CPU预测运行。

进入项目编辑环境后，在文件区上传约97 MB的运行包。完整数据可以上传到项目文件区，也可以通过平台数据集功能上传后挂载到项目。平台入口名称和挂载位置可能变化，以你当前界面为准。

若环境尚未启动或文件上传仍在进行，等待实际完成再解压。完整数据较大，请确认项目存储空间足够。

## 3 解压运行包

在文件区查看运行ZIP实际存放位置。如果有“解压”操作，可以解压到可写工作目录。没有解压按钮时，在Notebook新建代码单元格运行下面代码。`ZIP_PATH` 必须改成文件区显示的实际完整路径，`DESTINATION` 改为项目可写持久目录：

```python
from pathlib import Path
import zipfile

ZIP_PATH = Path('/实际上传目录/chinese-zodiac-aistudio-final.zip')
DESTINATION = Path('/home/aistudio/work')
DESTINATION.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as archive:
    for item in archive.infolist():
        target = (DESTINATION / item.filename).resolve()
        if not target.is_relative_to(DESTINATION.resolve()):
            raise ValueError('ZIP包含非法路径')
    archive.extractall(DESTINATION)
print(DESTINATION / 'chinese-zodiac-classification')
```

解压后应直接看到：

```text
chinese-zodiac-classification/
  AI_Studio_运行.ipynb
  app.py
  zodiac/
  configs/
  runs/
    resnet18_D/
      best.pdparams
      metadata.json
    vgg16_C/
      best.pdparams
      metadata.json
```

解压已有文件夹前先确认没有需要保留的个人修改，必要时换一个新的目标目录。

## 4 打开Notebook逐格运行

在文件区打开 `AI_Studio_运行.ipynb`，从上到下逐格运行，通常按Shift+Enter执行当前单元格。它依次完成：

1. 定位代码目录并显示Python、Paddle和GPU信息。
2. 仅补装缺少的Pillow和Matplotlib，不重装Paddle、CUDA或NumPy。
3. 加载ResNet18-D和VGG16-C最终权重。
4. 可选地定位、解压完整数据，再检查文件、标签映射、解码和重复。
5. 对一张自选图片运行两个模型，显示候选类别和分数。
6. 读取已有测试指标，无需重新计算测试集成绩。

**不要直接运行 `pip install -r requirements.txt` 覆盖AI Studio预装的GPU版Paddle。** 本机依赖文件默认CPU版，平台环境应单独检查。

完整数据尚未上传时可以先跳过数据集步骤，仍可预测你自己上传的图片。把预测单元格中的 `IMAGE_PATH` 改成实际图片位置，例如：

```python
IMAGE_PATH = Path('/实际上传目录/我的图片.jpg')
```

如果Notebook自动选择了数据集示例，它只用于确认运行，还需另上传一张临时图片验证。模型只输出12类，没有“其他”类；模型分数不是校准后的正确概率。

## 5 验证并公开项目

先确认两种权重都能加载、自选图片能获得实际预测、数据清单保持原划分。若Paddle版本不同导致加载或算子错误，先保留报错，再选择兼容环境，不要盲目覆盖平台依赖。

在Notebook开头补充项目目标、数据来源、网络修改和实验结果。现有结果为ResNet18-D测试Accuracy 92.68%、Macro-F1 0.9269；VGG16-C为91.35%、0.9120。说明这些结果来自本机已保存实验，并非在AI Studio重新训练所得。

然后使用AI Studio当前界面的“发布/公开”等入口发布项目，检查代码、必要权重和数据的访问设置。原数据具体页面、作者与许可仍待小组核实，公开时如实说明，发布包不改变第三方图片许可。

让组员用另一账号打开项目链接并按Notebook运行，验证项目确实可访问、可运行。将这个AI Studio公开链接填入报告。仅上传文件、保存项目或开通算力，不等于完成公开发布。

## 网页展示与Notebook的区别

本机Streamlit网页继续用于课堂现场演示。AI Studio Notebook可以通过图片预览、两模型预测和指标输出展示程序运行，不需要先解决外网网页访问。

若一定要在AI Studio显示Streamlit网页，还需平台提供对应的端口预览或应用部署功能；具体入口以当前平台为准。在云端启动 `streamlit` 后得到的 `127.0.0.1` 地址不能直接当成其他人可访问的公开项目网址。
