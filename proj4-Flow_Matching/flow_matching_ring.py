"""用 Flow Matching 将二维标准高斯变成带噪声的圆环。

运行: python flow_matching_ring.py
依赖: torch, matplotlib
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F


def sample_ring(count):
    """对角度均匀采样，再给半径加入少量高斯噪声。"""
    angle = 2 * torch.pi * torch.rand(count)
    radius = 2.0 + 0.12 * torch.randn(count)
    return radius[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)


def velocity(model, points, time):
    """把二维坐标和时间拼接成三维输入，预测二维速度。"""
    return model(torch.cat((points, time), dim=1))


def train(train_points, steps=1800, batch_size=256):
    model = nn.Sequential(
        nn.Linear(3, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    model.train()

    for step in range(1, steps + 1):
        indices = torch.randint(len(train_points), (batch_size,))
        x1 = train_points[indices]
        x0 = torch.randn_like(x1)
        t = torch.rand(batch_size, 1)

        # 独立配对。每对样本的直线轨迹及其速度都有解析表达式。
        xt = (1 - t) * x0 + t * x1
        target_velocity = x1 - x0
        loss = F.mse_loss(velocity(model, xt, t), target_velocity)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 300 == 0:
            print(f"Step {step:4d}/{steps}: MSE = {loss.item():.4f}")

    return model


@torch.no_grad() # 关闭自动梯度计算
def generate(model, count=2500, steps=100):
    """用显式中点法积分常微分方程，返回四个时间截面的点云。"""
    model.eval()
    points = torch.randn(count, 2)
    dt = 1.0 / steps
    save_steps = {steps // 3, 2 * steps // 3, steps}
    snapshots = [(0.0, points)]

    for step in range(steps):
        time = points.new_full((count, 1), step * dt)
        slope = velocity(model, points, time)
        midpoint = points + 0.5 * dt * slope
        points = points + dt * velocity(model, midpoint, time + 0.5 * dt)
        if step + 1 in save_steps:
            snapshots.append(((step + 1) * dt, points))

    return snapshots


def plot_result(snapshots, reference, output_path):
    """使用相同坐标范围比较演化过程与独立目标样本。"""
    panels = [(f"t = {time:.2f}", points) for time, points in snapshots]
    panels.append(("Target samples", reference))
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 3), layout="constrained")
    for ax, (title, points) in zip(axes, panels):
        color = "#bf571f" if title == "Target samples" else "#23669c"
        ax.scatter(*points.T.numpy(), s=3, alpha=0.45, color=color, linewidths=0)
        ax.set(title=title, xlim=(-4, 4), ylim=(-4, 4))
        ax.set_aspect("equal")
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
    axes[0].set_ylabel(r"$x_2$")
    fig.supxlabel(r"$x_1$")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    torch.manual_seed(2)
    torch.set_num_threads(1)

    train_points = sample_ring(8192)
    model = train(train_points)
    snapshots = generate(model)
    target = sample_ring(2500)

    for label, points in [
        ("Gaussian", snapshots[0][1]),
        ("Generated", snapshots[-1][1]),
        ("Target", target),
    ]:
        radius = points.norm(dim=1)
        print(f"{label:9s}: radius mean={radius.mean():.3f}, std={radius.std():.3f}")

    output_path = Path(__file__).with_suffix(".png")
    plot_result(snapshots, target, output_path)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
