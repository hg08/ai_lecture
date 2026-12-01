import torch
import torchvision

from torchvision import datasets, transforms

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

image, label = dataset[0]

print("Dataset size:", len(dataset))
print("Image shape:", image.shape)
print("Image dtype:", image.dtype)
print("Label:", label)
