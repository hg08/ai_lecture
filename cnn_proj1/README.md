# CNN 课后项目：PyTorch 与 torchvision 环境配置

本指南用于配置 MNIST 手写数字识别项目的 Python 环境。以下命令在终端（Windows 可使用 Anaconda Prompt）中执行。假设已经安装 Conda。

## 1. 激活或创建环境

如果已经建立 `torch-study` 环境，直接执行：

```bash
conda activate torch-study
```

如果尚未创建环境，可以执行：

```bash
conda create -n torch-study python=3.12 pip -y
conda activate torch-study
```

如果尚未安装 PyTorch，请根据操作系统及 CPU/GPU 类型，使用 [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/) 给出的命令安装 PyTorch 和 torchvision。已经能正常使用 PyTorch 的同学不必重新安装它。

## 2. 检查当前 PyTorch 版本

```bash
python --version
python -c "import torch; print(torch.__version__)"
python -m pip show torch
```

PyTorch 与 torchvision 需要使用兼容的版本。请参考 [torchvision 官方版本兼容说明](https://github.com/pytorch/vision#installation)，同时注意 CPU/CUDA 构建类型是否匹配。

## 3. 安装 torchvision

以下沿用课堂示例环境（Python 3.12、PyTorch 2.15.0）的候选版本 torchvision 0.29.1。其他 PyTorch 版本的同学不要直接照搬版本号，应先查看官方兼容说明。

首先预演安装，不实际修改环境：

```bash
python -m pip install torchvision==0.29.1 --dry-run
```

检查输出。如果版本可用、依赖兼容，而且不会替换现有 PyTorch，再执行：

```bash
python -m pip install torchvision==0.29.1
```

如果提示找不到版本、依赖冲突或需要替换 PyTorch，请停止安装并依据官方说明选择匹配版本及软件包来源。不要盲目升级 PyTorch 或使用 `--no-deps` 绕过冲突。

安装后检查依赖：

```bash
python -m pip check
```

## 4. 验证安装

```bash
python -c "import torch; import torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__)"
```

如果能够正常输出两个版本号且没有报错，说明两个模块可以正常导入。

习题绘图还需要 matplotlib：

```bash
python -m pip install matplotlib
```

## 5. 测试 MNIST 数据集

新建 `check_mnist.py`，写入以下代码：

```python
import torch
import torchvision
from torchvision import datasets, transforms

print('PyTorch version:', torch.__version__)
print('Torchvision version:', torchvision.__version__)

dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

image, label = dataset[0]

print('Dataset size:', len(dataset))
print('Image shape:', image.shape)
print('Image dtype:', image.dtype)
print('Label:', label)
```

在项目目录运行：

```bash
python check_mnist.py
```

首次运行需要联网下载数据集。预期输出类似下面的：

```text
Dataset size: 60000
Image shape: torch.Size([1, 28, 28])
Image dtype: torch.float32
Label: 5
```

`ToTensor()` 将 MNIST 灰度图像转换为浮点张量，并将像素值缩放到 `[0, 1]`。

## 6. 运行 CNN 项目

`main.py` 已提供完整训练程序。在项目目录执行：

```bash
conda activate torch-study
python main.py
```

程序默认训练 10 轮，将原训练集划分为 50,000 张训练图像和 10,000 张验证图像，最后评估独立的 10,000 张测试图像。训练历史保存在 `results/training_history.csv`，模型保存在 `results/mnist_cnn.pth`，配置和测试指标也保存在 `results/`。再次运行会覆盖这些结果，比较不同参数时请分别保存。

代码默认随机种子为 `2`；实验报告中请记录实际使用的种子。习题 1 的类别统计以原始 60,000 张训练图像为准。其余绘图和对照实验需按习题要求自行扩展代码。

如果使用 Jupyter Notebook，请选择 `torch-study` 对应的内核。若尚未注册内核，可在该环境中执行：

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name torch-study --display-name "Python (torch-study)"
```

## 7. 保存环境配置（可选）

```bash
conda env export --no-builds > environment.yml
python -m pip freeze > requirements.txt
```

这些文件记录当前环境的依赖，但可能包含平台相关的软件包和本机路径。随附的 `environment.yml` 和 `requirements.txt` 仅供参考，请勿直接用于恢复环境；按上述步骤安装本项目所需依赖即可。

## 8. 注意事项

- 请在 `torch-study` 环境中安装和运行代码，避免污染其他环境。
- 使用 `python -m pip`，以确保 pip 对应当前 Python 解释器。
- 如果出现OpenMP 冲突、导入失败或 Jupyter 内核崩溃，不要盲目重装或升级所有依赖。
- 初学者可以使用CPU完成 MNIST项目，无须配置CUDA。
