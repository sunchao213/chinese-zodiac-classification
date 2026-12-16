# 十二生肖图像分类

基于 **PaddlePaddle 3.2.2** 的课程实践项目。复用飞桨视觉模型，重点完成数据处理、VGG16与ResNet18的训练对比、至少10次调参、指标分析和图片预测。

当前代码提供完整实验流程。12组对比实验已经完成，最终模型和测试结果已发布到 [GitHub Release `models-final-20261209`](https://github.com/sunchao213/chinese-zodiac-classification/releases/tag/models-final-20261209)：ResNet18-D 测试准确率92.68%，VGG16-C测试准确率91.35%。组员下载对应ZIP并解压到`runs/`即可使用，无需重新训练。

协作方式：组长统一训练与发布，组员下载同版本权重即可使用。第一次运行请按[组员使用教程（Windows，从零开始）](docs/组员使用教程.md)操作；发布流程参见[统一训练与模型发布](docs/统一训练与模型发布.md)。本地演示页面只用于模型选择、图片上传与识别结果。讲解、网络结构、超参数、训练曲线和实验对比放在独立的[Notebook最终展示内容详细版](docs/Notebook最终展示内容_详细版.md)中；共享和发布不放在演示页面中。

将已训练项目放到AI Studio并公开时，先按[AI Studio项目运行与发布](docs/AI-Studio项目发布.md)使用根目录的`AI_Studio_运行.ipynb`，可加载最终权重直接预测，无需重训。需要GPU训练时，按[AI Studio GPU训练](docs/AI-Studio-GPU训练.md)迁移代码和固定划分数据；不要用项目CPU版依赖覆盖平台GPU版飞桨。

本机有NVIDIA显卡时也可按[本机GPU训练](docs/本机GPU训练.md)创建独立`.venv-gpu`环境，通过短测估算耗时，保留原CPU环境用于页面演示。

同一指南提供12组串行对比与早停：每组最多20轮，验证准确率连续4轮未明显提升则提前结束；自动记录实际轮数、最佳权重及各组状态。已有5轮基线与新实验分目录保留，实验选择只使用验证集。

## 1 代码和数据放在哪里

本机代码：`E:\人工智能\chinese-zodiac-classification`

本机已整理的数据：`E:\人工智能\zodiac_dataset_clean`

训练7076张、验证638张、测试601张，共8315张。数据已有固定划分，**不用重新随机划分，也不用复制到仓库**。完整数据ZIP通过[数据集Release](https://github.com/sunchao213/chinese-zodiac-classification/releases/tag/dataset-clean-8315-v1)共享，下载、校验与解压步骤见[数据集下载与复现](docs/数据集下载与复现.md)。图片、权重、运行环境和下载缓存已加入忽略规则，大文件通过Release附件提供，`git clone`或`git pull`不会自动下载。

```text
chinese-zodiac-classification/
  zodiac/                数据加载、模型、训练、指标、预测
  configs/               两种模型的基础配置
  scripts/               安装、生成12组实验、汇总结果
  tests/                 标签、泄漏、指标和模型检查
  app.py                 本地图片上传预测页面
  classes.json           十二生肖的标准编号
  requirements.txt
  runs/                  训练后自动生成，不提交Git
```

## 2 安装环境

建议Python **3.12**。在项目目录的PowerShell中运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

国内网络可指定镜像，本机已用该镜像完成安装：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -IndexUrl https://mirrors.aliyun.com/pypi/simple
```

Python 3.12不再默认附带setuptools，飞桨3.2.2加载时仍需要它；本项目已将兼容版本加入依赖，不必另行手动补装。

或者手动创建环境：

```powershell
py -3.12 -m venv .venv
$env:TEMP = "$PWD\.cache\tmp"
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

运行环境和缓存都放在项目目录中。本项目设置Paddle模型下载缓存为 `.cache/paddle/`。使用现有Python安装只读取解释器，不把项目环境放到C盘。以后调用项目内的 `.venv\Scripts\python.exe`，无需激活环境。

本依赖文件安装CPU版，先用CPU跑通流程。正式训练可使用AI Studio GPU；GPU版Paddle须按飞桨官方安装说明匹配CUDA与驱动，不能只在CPU版上加 `--device gpu:0`。AI Studio中直接运行 `python -m zodiac ...`，把数据路径换成云端实际目录。

## 3 先检查数据

```powershell
.\.venv\Scripts\python.exe -m zodiac check-data --data-root ..\zodiac_dataset_clean --check-images
```

检查12类标签、清单对应关系、解码和跨集合文件级重复，结果写入 `runs/data_check.json`。不能替代全量人工检查错标和同源变体。每位组员审核两个类别，保持客观一致规则，不因为模型预测失败就删除测试图片。

原目录 `ratt` 已整理为 `rat`。数字标签沿用鼠0、牛1、虎2、兔3、龙4、蛇5、马6、羊7、猴8、鸡9、狗10、猪11。加载器使用数据目录内的 `classes.json` 和 `train.txt/valid.txt/test.txt`，不按文件夹字母排序编号。

## 4 跑一次小规模流程检查

```powershell
.\.venv\Scripts\python.exe -m zodiac train --data-root ..\zodiac_dataset_clean --config configs/resnet18.json --output runs/smoke_resnet18 --epochs 1 --batch-size 4 --image-size 64 --limit-per-class 2 --no-pretrained
```

每类只用2张训练和验证图片，从随机权重跑1轮；只确认训练、保存和加载可用。这个模型会标记为 `smoke_only`，**不代表正式准确率，也不计入正式调参实验**。输出目录非空时程序会拒绝覆盖，请使用新的实验名称。

## 5 正式训练两种模型

```powershell
.\.venv\Scripts\python.exe -m zodiac train --data-root ..\zodiac_dataset_clean --config configs/resnet18.json --output runs/resnet18_A
.\.venv\Scripts\python.exe -m zodiac train --data-root ..\zodiac_dataset_clean --config configs/vgg16.json --output runs/vgg16_A
```

默认224×224输入、Adam、学习率0.0001、批大小16、20轮、种子42、预训练微调。第一次会下载官方预训练权重；下载失败会明确报错，不会悄悄切换成随机初始化。离线可显式传 `--no-pretrained`，但报告必须注明；不要把不同预训练条件的成绩直接归因于网络结构。

预处理保留完整图像，以白边等比例补齐到输入尺寸，按ImageNet均值和标准差归一化。训练可增强；验证、测试和单图预测采用一致的固定预处理。所有层参与微调。

**VGG16结构调整**：保留官方VGG16的13个卷积层，用全局平均池化和 `512 → 128 → 12` 轻量分类头代替原始大分类头，使用ReLU和Dropout。它是“VGG16卷积主干加轻量分类头”，报告必须如实写明修改，不能声称完全未修改的标准VGG16。ResNet18保留原骨干，将输出改为12类。损失函数为交叉熵。

每个实验目录包含：

- `best.pdparams`：按验证准确率选择的权重；
- `metadata.json`：类别、预处理、数据指纹、配置、参数量、最佳轮次和耗时；
- `history.csv`、`learning_curves.png`：每轮训练和验证记录；
- `best_validation/`：最佳模型的验证指标、每类指标和混淆矩阵。

训练只读取train和valid，不读取test。固定种子有助于比较，但不保证不同设备完全一致。数据指纹含训练/验证图片内容，可发现训练后数据被修改。

## 6 十二组对比实验

先生成配置和空白记录，不自动启动12次训练：

```powershell
.\.venv\Scripts\python.exe scripts/run_experiments.py --data-root ..\zodiac_dataset_clean
```

每个模型六组：A基础；B学习率0.0003；C学习率0.00003；D为SGD动量0.9、学习率0.001；E关闭增强；F增加轻微旋转和颜色扰动。共12次真实训练后可完成课程要求。D同时改变学习率与优化器，只能比较整体配置效果。

生成后可由两名模型负责人各执行6份配置。确认设备和时间后也可一次运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_experiments.py --data-root ..\zodiac_dataset_clean --run
.\.venv\Scripts\python.exe scripts/summarize_runs.py --runs runs --output runs/comparison.csv
```

脚本失败即停，不跳过非空目录，也不自动覆盖；需要继续时单独运行尚未完成的配置。汇总只包含正式完整运行的验证结果，排除smoke模型；两种数据指纹不同的实验不能当作同条件比较。

## 7 最终评估和单张预测

各模型通过验证集选好配置后，才评估测试集：

```powershell
.\.venv\Scripts\python.exe -m zodiac evaluate --data-root ..\zodiac_dataset_clean --checkpoint runs/resnet18_A --split test
```

输出Accuracy、Macro Precision/Recall/F1、每类precision/recall/F1、混淆矩阵、逐张预测和错误案例清单。默认评估valid，测试必须显式指定。smoke模型默认禁止作为测试模型。

```powershell
.\.venv\Scripts\python.exe -m zodiac predict --checkpoint runs/resnet18_A --image "E:\待识别图片.jpg"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

演示界面只监听本机地址。上传图片不会发送到第三方服务。预测随模型加载同一套类别顺序和预处理，显示最高3类分数；softmax分数不是校准后的正确概率。

页面默认优先使用`resnet18_D`和`vgg16_C`，同时支持`runs/`下独立模型目录和本机`runs/experiments_gpu_20261208/`中的最终模型。需要查看其他模型时可开启“显示其他实验模型”；`env_check`、`tracking_check`、`swanlab_check`不能作为正式识别结果。切换模型或图片后重新点击“开始识别”，无需停止服务。讲解材料中的训练曲线及成绩读取实际保存记录，不填充虚构成绩。

若旧版本页面提示“只有在动态图模式下才能调用numpy”，更新代码后停止并重新运行上述Streamlit命令，清除进程内缓存。模型加载和预测现已显式使用动态图上下文，无需重新训练或下载权重。

## 组员下载训练权重

模型下载入口：[两个最终模型和测试结果](https://github.com/sunchao213/chinese-zodiac-classification/releases/tag/models-final-20261209)。下载两个模型ZIP后，把其中完整模型目录解压到`runs/`，形成`runs/resnet18_D`和`runs/vgg16_C`，无需重新训练即可预测。权重与metadata.json必须配套。旧5轮基线Release仅作历史记录。

详细步骤与发布状态见[组员下载模型](docs/组员下载模型.md)。Git克隆不会带上Release附件，后续训练也不会自动上传新权重。

## 云端共享训练进度

W&B访问受限时可以改用[SwanLab共享训练](docs/SwanLab共享训练.md)，本机已安装组件并验证离线记录。新训练用`--swanlab`，已有训练用`share_existing_run.py --provider swanlab --follow`。

已支持W&B实验看板。添加`--wandb --wandb-entity 你的团队标识`即可在新训练中同步指标；已开始的训练可用`scripts/share_existing_run.py --follow`另开终端共享，无需重启。组件在本机已安装，但还需要你自己的W&B账号登录、项目权限和entity才能在线接通。

具体登录、运行命令和组员访问方式见[云端共享训练进度](docs/云端共享训练进度.md)。默认只同步数值指标和参数，图片与权重留在本地。

## 8 数据局限与报告

现有数据混合实拍、卡通、玩具、雕塑与卡牌，龙类含中西方龙。可以按现有标签做“十二生肖相关图像分类”，在报告说明画风、背景和水印可能产生分类捷径，不声称模型具备纯粹的动物形态识别能力。数据年份不完整，不按文件名编造早中晚时期。

原始数据来源平台为AI Studio，具体下载页面、作者与许可仍需补充；数据Release不改变原图片的许可，也不将第三方图片声明为项目自有作品。报告建议包括数据统计与清洗、网络结构、预处理、12组实验、最终测试、混淆矩阵及错误原因。每位成员撰写本人模块，组长统一结论。

## 9 代码检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

无需额外测试框架。缺少Paddle时，数据与指标检查仍可执行，模型与训练检查会明确标为跳过；不能把跳过当作模型验证成功。

测试数据和临时模型固定生成在项目内的`.cache/test-tmp/`，测试结束自动清理，不使用Windows默认的C盘临时目录。测试中故意构造一组重复图片以验证检查器能拒绝它，因此出现`cross-split duplicate groups=1`后跟`ok`属于预期结果；极小合成数据训练的0%准确率不代表正式模型效果。

参考框架：[PaddlePaddle](https://github.com/PaddlePaddle/Paddle)、[PaddleClas](https://github.com/PaddlePaddle/PaddleClas)。本仓库直接使用PaddlePaddle内置视觉模型，不需要额外克隆整个PaddleClas。
