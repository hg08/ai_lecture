"""例2: 从高斯噪声生成 MNIST 风格的手写数字 9。

依赖 torch、torchvision、matplotlib。首次运行会下载 MNIST。
运行命令为 python flow_matching_mnist9.py
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST


def load_nines(data_dir, batch_size):
    dataset = MNIST(data_dir, train=True, download=True)
    nines = dataset.data[dataset.targets == 9]
    # [N, 28, 28] -> [N, 1, 28, 28]，并将灰度映射到 [-1, 1]。
    images = nines.unsqueeze(1).float() / 127.5 - 1.0
    print(f"Training images of digit 9: {len(images)}")
    return DataLoader(images, batch_size=batch_size, shuffle=True)


class VelocityNet(nn.Module):
    """小型卷积编码器–解码器，输入图像和时间，输出逐像素速度。"""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
        )
        self.low_resolution = nn.Sequential(
            nn.Conv2d(24, 48, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1), nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(48, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )

    def forward(self, images, time):
        time_channel = time.expand_as(images)
        details = self.encoder(torch.cat((images, time_channel), dim=1))
        context = self.low_resolution(details)
        return self.decoder(torch.cat((details, context), dim=1))


def train(model, loader, epochs, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for x1 in loader:
            x1 = x1.to(device)
            x0 = torch.randn_like(x1)
            time = torch.rand(len(x1), 1, 1, 1, device=device)

            # 与二维圆环示例相同：独立配对，沿直线路径监督速度。
            xt = (1 - time) * x0 + time * x1
            target_velocity = x1 - x0
            loss = F.mse_loss(model(xt, time), target_velocity)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(x1)

        print(f"Epoch {epoch:02d}/{epochs}: MSE = {loss_sum / len(loader.dataset):.4f}",
              flush=True)


@torch.no_grad()
def generate(model, device, count=16, steps=60, seed=2026):
    """从新噪声开始，以显式中点法求解 dx/dt = v(x,t)。"""
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(count, 1, 28, 28, generator=generator).to(device)
    dt = 1.0 / steps
    snapshots = [(0.0, images.cpu())]

    for step in range(steps):
        time = images.new_full((count, 1, 1, 1), step * dt)
        midpoint = images + 0.5 * dt * model(images, time)
        images = images + dt * model(midpoint, time + 0.5 * dt)
        if step + 1 in {steps // 3, 2 * steps // 3, steps}:
            snapshots.append(((step + 1) * dt, images.cpu()))
    return snapshots


def save_figure(snapshots, output_path):
    fig, axes = plt.subplots(5, 8, figsize=(10, 6.6), layout="constrained")
    final_time, final_images = snapshots[-1]
    rows = [
        (f"t = {time:.2f}", images[:8])
        for time, images in snapshots
    ]
    rows.append((f"t = {final_time:.2f}\nMore samples", final_images[8:]))
    for row_axes, (label, images) in zip(axes, rows):
        for ax, image in zip(row_axes, images):
            # 只在绘图时限制灰度范围，常微分方程的积分使用原始浮点值。
            ax.imshow(image[0].clamp(-1, 1).numpy(), cmap="gray", vmin=-1, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(label, rotation=0, labelpad=42, va="center")
    fig.suptitle("Flow Matching: from Gaussian noise to handwritten 9s", fontsize=14)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("flow_matching_mnist9.png"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    torch.manual_seed(42)
    if args.device == "cpu":
        torch.set_num_threads(4)
    device = torch.device(args.device)
    loader = load_nines(args.data_dir, args.batch_size)
    model = VelocityNet().to(device)
    train(model, loader, args.epochs, device)

    snapshots = generate(model, device)
    save_figure(snapshots, args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
