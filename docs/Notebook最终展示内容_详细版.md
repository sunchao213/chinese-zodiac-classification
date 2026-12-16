# 十二生肖图像分类：Notebook最终展示内容

按下列顺序新建Notebook单元格。标为“正文格”的内容复制到正文/Markdown格；标为“代码格”的内容复制到Python代码格，不要复制外围的三个反引号。安装、上传、下载、令牌和排错过程放在展示内容之后，答辩时收起。现有数据划分、权重及实验记录保持一致，不需要为展示重新训练。

六人讲述建议：成员1讲第1—4格；成员2讲第5—6格；成员3讲第7—8格；成员4讲第9—11格；成员5讲第12—15格；成员6讲第16—18格。每人160—180秒，陈述约18分钟，另留5分钟问答。一台电脑连续展示，第一位展示全部类别数量与模型名，最后一位对临时指定图现场预测。


## 老师八项要求的覆盖说明

现有正文按八项顺序覆盖项目思路、数据规模与划分、结构、超参数、训练、修改、对比与运行。补充内容见下方各对应单元格，不能只展示历史成绩代替现场临时图预测。项目网页只用于上传图片、选择模型与查看结果；讲解材料留在本文和Notebook。AI Studio公开运行、报告PDF、仓库运行说明、数据来源追溯、成员贡献与AI使用声明属于另外的提交与核验要求，不能凭此文档自动视为完成。

## 第1格：正文格——项目介绍

# 十二生肖图像分类
## 基于ResNet18与改进VGG16的对比实验

本项目使用PaddlePaddle完成十二生肖相关图像的分类。输入一张图片，模型输出预测的生肖类别及前三个候选分数。

分类对象包括鼠、牛、虎、兔、龙、蛇、马、羊、猴、鸡、狗、猪，共12类。数据包含实拍动物、卡通、玩具、雕塑等不同表现形式。

项目流程为：**数据清洗与固定划分 → 图像预处理 → 预训练模型微调 → 验证集调参 → 测试集评估 → 单张图片预测**。

项目重点是比较不同网络和训练配置的效果，并分析预测错误。

## 第2格：代码格——展示准备

此格在讲解前运行，路径和辅助函数不必作为答辩讲述内容。如果升级包解压在其他目录，只修改ASSET_ROOT；DATA_ROOT使用实际通过校验的数据目录。

```python
from pathlib import Path
import json
import csv
import html

from PIL import Image
from IPython.display import display, HTML, Image as DisplayImage

PROJECT_ROOT = Path('/home/aistudio/work/chinese-zodiac-classification')
ASSET_ROOT = Path('/home/aistudio/work/zodiac_workflow_upgrade/workflow_assets')
DATA_ROOT = Path('/home/aistudio/work/zodiac_remote_download/zodiac_dataset_clean')

if not (ASSET_ROOT / 'data_summary.json').is_file():
    raise FileNotFoundError('请先解压流程升级包，并将ASSET_ROOT设为实际workflow_assets目录。')

CHECKPOINTS = {}
for name in ['resnet18_D', 'vgg16_C']:
    candidates = [
        PROJECT_ROOT / 'runs' / name,
        PROJECT_ROOT / 'runs/experiments_gpu_20261208' / name,
    ]
    checkpoint = next(
        (p for p in candidates
         if (p / 'best.pdparams').is_file()
         and (p / 'metadata.json').is_file()),
        None,
    )
    if checkpoint is None:
        raise FileNotFoundError(f'未找到最终模型：{name}')
    CHECKPOINTS[name] = checkpoint

def show_table(headers, rows):
    def cell(value):
        return html.escape(str(value))

    content = (
        '<table style="border-collapse:collapse;width:100%;'
        'font-size:15px;text-align:center;">'
        '<thead><tr>'
    )
    for header in headers:
        content += (
            '<th style="padding:10px;border-bottom:2px solid #334155;'
            f'background:#eef2ff;">{cell(header)}</th>'
        )
    content += '</tr></thead><tbody>'

    for row in rows:
        content += '<tr>'
        for value in row:
            content += (
                '<td style="padding:8px;border-bottom:1px solid #e2e8f0;">'
                f'{cell(value)}</td>'
            )
        content += '</tr>'

    display(HTML(content + '</tbody></table>'))

print('展示文件准备完成：ResNet18-D、VGG16-C')
```

## 第3格：正文格——数据集与清洗

## 数据集规模与样本划分

本项目最终使用**8315张图片**，训练集7076张、验证集638张、测试集601张，保留原清单中的划分，不重新随机划分。

训练集用于更新模型参数，验证集用于选择超参数、最佳模型和早停，测试集用于最终评估，不参与训练和调参。

原压缩包包含8460个图片文件，其中124张未出现在原始划分清单中，未自动加入实验。对清单中的图片进一步整理，排除17张确认重复或同源变体、1张解码像素完全相同的图片、3张空白或近空白图片，最终保留8315张。

数据整理包含文件名和类别目录规范化、RGB转换，以及过大图片的等比例缩小。数据检查覆盖清单、标签、图片解码及跨集合文件级精确重复，但不能替代对错标和近似重复的人工审核。图片年代信息不足以支持可靠的时间划分。

## 第4格：代码格——十二类样本数量

```python
summary = json.loads(
    (ASSET_ROOT / 'data_summary.json').read_text(encoding='utf-8')
)

rows = []
for name, counts in summary['counts'].items():
    rows.append([
        name,
        counts['train'],
        counts['valid'],
        counts['test'],
        sum(counts.values()),
    ])

rows.append(['合计', 7076, 638, 601, 8315])
show_table(['类别', '训练集', '验证集', '测试集', '总数'], rows)
print('上表读取已保存的数据清洗统计，不代替本次云端文件完整性检查。')
```

## 第5格：正文格——网络结构

## 两种卷积神经网络

本项目选择**ResNet18与VGG16卷积骨干**进行对比，两种模型均使用ImageNet预训练参数初始化，并对全部网络参数进行微调。

ResNet18通过残差连接传递信息，主路径包含17个卷积层，另有3个用于通道或尺寸匹配的1×1投影卷积。网络使用ReLU激活和批量归一化，经过全局平均池化后，由512维特征映射到12类输出。

VGG16卷积骨干包含13个3×3卷积层，按2、2、3、3、3层组织，通道数依次为64、128、256、512、512。各组使用2×2最大池化。我们在卷积骨干后加入全局平均池化和轻量分类头。

两模型均输出12维logits，训练使用交叉熵损失；预测时通过softmax获得候选类别分数。

## 第6格：代码格——网络结构对照表

```python
show_table(
    ['结构项目', 'ResNet18', '改进VGG16'],
    [
        ['输入', '3×224×224', '3×224×224'],
        ['主路径卷积层数', '17层', '13层'],
        ['其他卷积', '3层1×1捷径投影', '无'],
        ['卷积核', '首层7×7，后续主要为3×3', '全部3×3'],
        ['主要通道数', '64→128→256→512', '64→128→256→512→512'],
        ['激活函数', 'ReLU', 'ReLU'],
        ['批量归一化', '有', '无'],
        ['池化', '最大池化＋全局平均池化', '5次最大池化＋全局平均池化'],
        ['分类头', '512→12', '512→128→12'],
        ['Dropout', '无', '0.5'],
        ['输出类别', '12', '12'],
        ['损失函数', '交叉熵', '交叉熵'],
        ['参数量', '11,192,268', '14,781,900'],
    ],
)
```


### 补充正文格 各阶段网络配置

表中s为步长，p为填充，输出不含批维度。每层卷积核数量等于输出通道数；一个卷积核的深度覆盖输入通道，不能把通道数与层数混为一谈。

ResNet18各阶段：

|阶段|卷积或运算配置|捷径|输出形状|
|---|---|---|---|
|输入|RGB图像|—|3×224×224|
|起始卷积|1层，64个7×7卷积核；s=2，p=3；BN＋ReLU|—|64×112×112|
|最大池化|3×3；s=2，p=1|—|64×56×56|
|残差阶段1|2块×2层；每层64个3×3卷积核；s=1，p=1|恒等捷径|64×56×56|
|残差阶段2|2块×2层；每层128个3×3卷积核；首层s=2，其余s=1；p=1|首块：128个1×1投影，s=2|128×28×28|
|残差阶段3|2块×2层；每层256个3×3卷积核；首层s=2，其余s=1；p=1|首块：256个1×1投影，s=2|256×14×14|
|残差阶段4|2块×2层；每层512个3×3卷积核；首层s=2，其余s=1；p=1|首块：512个1×1投影，s=2|512×7×7|
|全局平均池化|每通道空间均值|—|512×1×1|
|全连接输出|512→12，输出logits|—|12|

每个BasicBlock先Conv→BN→ReLU，再Conv→BN，与捷径相加后ReLU。主路径17卷积＋1FC对应标准名18；另有3个1×1投影，实际20个Conv2D模块。

改进VGG16各阶段：

|阶段|卷积或运算配置|池化或说明|输出形状|
|---|---|---|---|
|输入|RGB图像|—|3×224×224|
|卷积组1|2层；每层64个3×3卷积核；ReLU|2×2最大池化，s=2|64×112×112|
|卷积组2|2层；每层128个3×3卷积核；ReLU|2×2最大池化，s=2|128×56×56|
|卷积组3|3层；每层256个3×3卷积核；ReLU|2×2最大池化，s=2|256×28×28|
|卷积组4|3层；每层512个3×3卷积核；ReLU|2×2最大池化，s=2|512×14×14|
|卷积组5|3层；每层512个3×3卷积核；ReLU|2×2最大池化，s=2|512×7×7|
|全局平均池化|每通道空间均值|新增的轻量头前处理|512×1×1|
|分类头|展平→Linear(512,128)→ReLU→Dropout(0.5)→Linear(128,12)|12类logits|12|

VGG卷积均s=1、p=1；最大池化s=2，无BN。修改后13卷积＋2全连接，共15个可训练权重层；VGG16名称指采用的标准卷积骨干，不将修改后的模型说成完整标准VGG16。

## 第7格：正文格——超参数设置

## 超参数设置与调参方案

两种模型各进行了6组实验，共12组。每种模型以A组为基线，再比较不同学习率、优化配置及增强策略。

|实验组|优化器|学习率|增强|
|---|---|---:|---|
|A|Adam|0.0001|基础增强|
|B|Adam|0.0003|基础增强|
|C|Adam|0.00003|基础增强|
|D|Momentum SGD，动量0.9|0.001|基础增强|
|E|Adam|0.0001|关闭增强|
|F|Adam|0.0001|加强增强|

固定设置包括批大小16、输入224×224、随机种子42、权重衰减0、最多训练20轮。设置早停耐心值4，最小改善阈值0.001。

图像按比例缩放并补白至224×224，使用ImageNet均值与标准差归一化。基础增强使用随机水平翻转；加强增强进一步加入轻微旋转和亮度、颜色扰动。增强只用于训练集，验证、测试和预测使用一致的固定预处理。

D组同时改变优化器和学习率，因此比较的是整体配置，不能单独把结果归因于优化器。


### 补充正文格 关键超参数个数与设置依据

按下面口径列12项关键训练和结构设置，条件项按模型注明；超参数个数没有脱离统计口径的唯一答案，不等于模型可训练参数量。实际比较的因素为学习率、优化配置与增强，不声称所有设置都做过独立调参。

|关键设置|ResNet18-D|VGG16-C|设置或比较依据|
|---|---|---|---|
|1 学习率|0.001|0.00003|分别从A—F组验证结果选出；微调从较小学习率开始比较|
|2 优化器|Momentum SGD|Adam|比较配置；D组同时改变学习率和优化器|
|3 批大小|16|16|兼顾8GB显存与训练吞吐；未独立调参|
|4 最大轮数|20|20|给定训练预算；允许早停|
|5 输入尺寸|224×224|224×224|与所用预训练网络的常用输入一致|
|6 增强策略|basic|basic|比较none/basic/strong；最终两组均为水平翻转|
|7 随机种子|42|42|固定随机性帮助比较；未做多种子重复|
|8 权重衰减|0|0|本次固定，不宣称已经调优|
|9 早停patience|4|4|连续4轮未明显改善时结束|
|10 早停min_delta|0.001|0.001|验证准确率需提升超过0.1个百分点以重置计数|
|11 优化器动量|0.9|不适用|只在SGD配置中生效；非Adam的momentum|
|12 分类头Dropout|无|0.5|VGG结构设置；未开展独立消融|

学习率在各实验中恒定，没有调度器。Adam的beta1=0.9、beta2=0.999、epsilon=1e-8，使用框架默认值。ImageNet预训练并全层微调是固定初始化策略，设备是环境设置，不混入上述12项。strong增强含±10°旋转及0.85—1.15倍亮度、颜色变化；basic水平翻转概率0.5。

## 第8格：代码格——十二组真实实验记录

```python
experiments = json.loads(
    (ASSET_ROOT / 'experiments.json').read_text(encoding='utf-8')
)

rows = []
for item in experiments:
    rows.append([
        item['run'],
        item['optimizer'],
        f"{item['learning_rate']:g}",
        item['augmentation'],
        item['completed_epochs'],
        item['best_epoch'],
        f"{item['validation_accuracy']:.2%}",
    ])

show_table(
    ['实验', '优化器', '学习率', '增强', '实际轮数', '最佳轮', '验证准确率'],
    rows,
)
print('配置选择依据验证集；上表为已完成的本机实验记录。')
```

## 第9格：正文格——训练过程与时长

## 训练过程

每轮训练使用训练集完成前向计算、交叉熵损失计算、反向传播和参数更新，随后在验证集上评估模型表现。

训练过程中记录损失、准确率和Macro F1，并根据验证准确率保存最佳权重。当验证准确率连续4轮未达到设定的明显改善幅度时，提前结束训练。

最终选中的ResNet18-D实际训练15轮，最佳权重来自第11轮，耗时约19.20分钟。

最终选中的VGG16-C实际训练13轮，最佳权重来自第9轮，耗时约20.91分钟。

上述时间来自本机RTX 4060 Laptop GPU上的训练记录。当前AI Studio展示加载这些已训练权重，不将本机耗时写成云端训练耗时。

## 第10格：代码格——真实训练曲线

```python
for name in ['resnet18_D', 'vgg16_C']:
    metadata = json.loads(
        (ASSET_ROOT / name / 'metadata.json').read_text(encoding='utf-8')
    )

    print(
        name,
        '实际训练：', metadata['completed_epochs'], '轮；',
        '最佳轮：', metadata['best_epoch'], '；',
        '训练耗时：', f"{metadata['training_seconds'] / 60:.2f}分钟",
    )

    display(
        DisplayImage(
            filename=str(ASSET_ROOT / name / 'learning_curves.png'),
            width=900,
        )
    )
```


### 补充正文格 环境与训练细节

原实验环境：Windows，RTX4060 Laptop GPU 8GB，Python3.12，PaddlePaddle GPU3.2.2、CUDA11.8构建。当前网页使用CPU加载已训练权重，训练时间仍引用原本机环境。

保存最佳权重：验证准确率只要严格高于之前最佳就保存。早停：相对早停锚点提升超过0.001才重置计数；连续4轮未满足就停止。两个规则不能简单混为同一阈值。每轮训练模式更新权重，验证在eval/no_grad下进行，不更新参数；BN均值方差和Dropout行为随模式改变。

真实日志片段 resnet18_D：

```text
epoch=1 step=20/443 train_loss=2.4489
epoch=1 step=40/443 train_loss=1.9213
epoch=1 step=60/443 train_loss=1.5995
…（中间日志省略）…
epoch=15 step=380/443 train_loss=0.0117
epoch=15 step=400/443 train_loss=0.0125
epoch=15 step=420/443 train_loss=0.0124
epoch=15 step=440/443 train_loss=0.0121
epoch=15 train_acc=0.9973 valid_acc=0.9044 valid_f1=0.9042
Early stopping at epoch=15: validation accuracy did not improve by more than 0.001 for 4 epochs; best checkpoint retained
Saved best checkpoint: E:\人工智能\chinese-zodiac-classification\runs\experiments_gpu_20261208\resnet18_D; test set was not evaluated
```

真实日志片段 vgg16_C：

```text
epoch=1 step=20/443 train_loss=4.1369
epoch=1 step=40/443 train_loss=3.3055
epoch=1 step=60/443 train_loss=3.0093
…（中间日志省略）…
epoch=13 step=380/443 train_loss=0.0730
epoch=13 step=400/443 train_loss=0.0736
epoch=13 step=420/443 train_loss=0.0725
epoch=13 step=440/443 train_loss=0.0723
epoch=13 train_acc=0.9812 valid_acc=0.9091 valid_f1=0.9097
Early stopping at epoch=13: validation accuracy did not improve by more than 0.001 for 4 epochs; best checkpoint retained
Saved best checkpoint: E:\人工智能\chinese-zodiac-classification\runs\experiments_gpu_20261208\vgg16_C; test set was not evaluated
```

## 第11格：正文格——网络结构修改

## 我们对网络结构做了哪些修改

ResNet18保留原卷积骨干和残差结构，将原来的分类输出层替换为512→12的全连接层，使输出类别与十二生肖任务一致。

VGG16保留13层卷积骨干，将原来的大规模全连接分类头替换为全局平均池化与512→128→12的轻量分类头，中间使用ReLU和Dropout 0.5。

修改目的是适配12类任务，减少分类头参数量及计算、存储开销，便于在学生设备上训练和演示。

本项目未设置“原始VGG分类头与轻量分类头”的独立对照实验，因此不能仅凭现有结果断言分类头修改提高了准确率。

## 第12格：正文格——模型比较与结论

## 最终模型对比

两种网络分别根据验证集表现选择最终配置，再使用同一固定测试集的601张图片进行评估。

- ResNet18-D预测正确557张，测试准确率92.68%。
- VGG16-C预测正确549张，测试准确率91.35%。

在本次实验的数据划分、训练配置和随机种子下，ResNet18-D的测试准确率和Macro F1更高。VGG16-C的验证准确率略高，说明验证集与测试集上的模型排序可能不同。

本项目未开展多随机种子重复实验，因此结论限于本次实验，不能推出ResNet18在所有任务上都优于VGG16。

## 第13格：代码格——测试指标与混淆矩阵

```python
rows = []
for name in ['resnet18_D', 'vgg16_C']:
    metrics = json.loads(
        (ASSET_ROOT / name / 'evaluation_test/metrics.json')
        .read_text(encoding='utf-8')
    )

    rows.append([
        name,
        metrics['samples'],
        f"{metrics['accuracy']:.2%}",
        f"{metrics['macro_precision']:.4f}",
        f"{metrics['macro_recall']:.4f}",
        f"{metrics['macro_f1']:.4f}",
    ])

show_table(
    ['模型', '测试样本', '准确率', 'Macro Precision', 'Macro Recall', 'Macro F1'],
    rows,
)

for name in ['resnet18_D', 'vgg16_C']:
    print(name, '测试集混淆矩阵')
    display(
        DisplayImage(
            filename=str(ASSET_ROOT / name / 'evaluation_test/confusion_matrix.png'),
            width=700,
        )
    )

print('上述指标读取已保存的原测试结果，本单元格不重新评估模型。')
```


### 补充正文格 基线改善与未奏效尝试

ResNet18-A验证准确率89.97%，D为91.85%，提高1.88个百分点；VGG16-A为89.18%，C为92.32%，提高3.13个百分点。2组基线＋10组配置调整共12组训练，满足调参次数展示口径，不等于12种不同网络。

失败尝试：VGG16-B使用Adam 3e-4，验证准确率72.10%，比A下降17.08个百分点。可以提出较大学习率不适合本次微调的假设，不能把该解释写成已验证机制。

增强对照：ResNet18的none/basic/strong为90.28%/89.97%/90.44%；VGG16为88.09%/89.18%/90.44%。各配置早停轮数不完全相同且只跑一个种子，结论不外推为普遍因果。

Accuracy=正确数/总数；每类P=TP/(TP+FP)、R=TP/(TP+FN)、F1=2PR/(P+R)，Macro按12类等权平均，分母为0按0计。ResNet18-D测试比VGG16-C多正确8张，差约1.33个百分点，未检验统计显著性。

## 第14格：正文格——错误案例与局限

## 错误案例分析

通过检查混淆矩阵和实际错误图片，我们发现模型仍可能混淆不同生肖。画风差异、目标较小、背景干扰、局部形态相似等因素，都可能影响预测，但具体原因仍需要进一步验证。

高候选分数也可能对应错误预测，因此不能把softmax分数直接解释为模型一定正确的概率。

当前模型只包含12个生肖类别，没有“其他”类别。输入非生肖图片时，模型仍可能输出某个生肖。后续可以增加非生肖样本和拒识机制，并开展更充分的标签与同源图片审核。

## 第15格：代码格——三张真实错误图片

完整数据下载并校验后运行。

```python
with (ASSET_ROOT / 'resnet18_D/evaluation_test/errors.csv').open(
    encoding='utf-8-sig'
) as file:
    errors = list(csv.DictReader(file))

examples = [
    'test/rat/lab139_c19e2914e1.jpg',
    'test/rat/lab267_3e350b7393.jpg',
    'test/ox/00000038_62e8c8d760.jpg',
]

for relative in examples:
    row = next(item for item in errors if item['path'] == relative)
    image_path = DATA_ROOT / relative

    print(
        '真实类别：', row['true_name'],
        '；预测类别：', row['predicted_name'],
        '；候选分数：', f"{float(row['score']):.2%}",
    )

    if not image_path.is_file():
        print('该图片尚未下载完成，请完成数据下载后重新运行。')
        continue

    with Image.open(image_path) as image:
        preview = image.copy()

    preview.thumbnail((500, 320))
    display(preview)
```

## 第16格：正文格——现场运行演示

## 现场图片识别

本环节加载ResNet18-D和VGG16-C最终权重，对同一张现场提供的图片分别预测。

展示内容包括原始图片、两模型的预测类别及前三个候选分数。通过更换图片，观察两模型预测的一致性与差异。

演示使用已训练权重直接推理，不需要重新训练，也不依赖完整训练数据集。

## 第17格：代码格——提前加载最终模型

在正式答辩开始前运行，避免现场等待。

```python
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from zodiac.inference import Predictor

predictors = {}
for name, checkpoint in CHECKPOINTS.items():
    predictors[name] = Predictor(checkpoint, device='cpu')
    print(name, '加载成功')

print('可以开始现场图片预测。')
```

## 第18格：代码格——临时图片现场预测

将第一行修改为实际上传图片的路径。每换一张图片，修改路径并重新运行本格。例子中的文件不会自动生成。

```python
IMAGE_PATH = Path('/home/aistudio/demo_input.jpg')

if not IMAGE_PATH.is_file():
    print('请先上传图片，并将IMAGE_PATH改成实际图片路径。')
else:
    with Image.open(IMAGE_PATH) as image:
        preview = image.copy()

    preview.thumbnail((700, 450))
    display(preview)

    rows = []
    for name, predictor in predictors.items():
        predictions = predictor.predict(IMAGE_PATH, top_k=3)
        for rank, item in enumerate(predictions, 1):
            rows.append([
                name,
                rank,
                item['name_zh'],
                f"{item['score']:.2%}",
            ])

    show_table(['模型', '候选排名', '预测类别', '候选分数'], rows)
```

## 附：展示准备与来源说明

本文件读取既有项目、流程升级包图表与真实训练记录，不会触发训练、上传、数据下载或重跑测试。若目录与实际不符，统一修改第2格中的三个路径。数据文件应经过SHA256与check-data检查；单纯看到文件名或行数不代表数据完整。

展示借鉴参考项目的流程组织，继续使用本组代码、清洗数据与配套权重。参考项目：[RivecEL，十二生肖识别](https://aistudio.baidu.com/projectdetail/6310652)。其关联[signs数据集221817](https://aistudio.baidu.com/datasetdetail/221817)页面标注CC0，但尚未确认它与本机原signs.zip完全一致；不要直接据此认定本机所有图片许可已核实。

本项目：[AI Studio](https://aistudio.baidu.com/projectdetail/10990837)、[GitHub代码](https://github.com/sunchao213/chinese-zodiac-classification)。最终模型、实验图表来自已保存的本机实验；现场预测在实际运行的AI Studio环境执行，二者需区分。引用与AI辅助声明保留在报告或项目说明中；不在最终预测界面加入模型共享功能。

## 现场网页展示操作

讲解材料独立展示，最终网页仅用于识别结果。启动网页后选择ResNet18-D，上传老师临时指定图片，点击开始识别；观察原图、首选类别和前三候选分数，再选择VGG16-C并重新识别同一图片。更换模型或图片后不能沿用旧结果。

```powershell
cd E:\人工智能\chinese-zodiac-classification
.\.venv\Scripts\python.exe -m streamlit run app.py
```

现场地址 http://127.0.0.1:8501 。这是本机地址，不能当作远程组员可访问的公开地址。网页不呈现分工、网络讲稿、训练图表或模型共享。
