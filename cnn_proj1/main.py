# The modules: torch, torchvision, etc
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

class SimpleCNN(nn.Module):
    '''Define CNN structure.'''
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3,
                      stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def load_data(batch_size=64, seed=42):
    '''The function for loading data.'''
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )
    train_subset, val_subset = random_split(
        train_dataset, [50000, 10000],
        generator=torch.Generator().manual_seed(seed)
    )
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def train(model, train_loader, criterion, optimizer):
    '''Training function.'''
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        # 1. Clear previous gradients
        optimizer.zero_grad()
        # 2. Forward propagation
        outputs = model(images)
        # 3. Calculate loss
        loss = criterion(outputs, labels)
        # 4. Backward propagation
        loss.backward()
        # 5. Update parameters
        optimizer.step()

        # Record loss and accuracy
        total_loss += loss.item() * labels.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
    average_loss = total_loss / total
    accuracy = correct / total
    return average_loss, accuracy

def test(model, test_loader, criterion):
    '''Test function.'''
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    average_loss = total_loss / total
    accuracy = correct / total
    return average_loss, accuracy



if __name__ == "__main__":
    seed = 2
    torch.manual_seed(seed)
    batch_size = 64
    learning_rate = 0.001
    epochs = 10

    # Separate output directory preserves the previous mnist_cnn.pth.
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    train_loader, val_loader, test_loader = load_data(batch_size, seed)
    print("Dataset sizes: train=50000, validation=10000, test=10000")
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    config = dict(seed=seed, batch_size=batch_size,
                  learning_rate=learning_rate, epochs=epochs,
                  train_size=50000, val_size=10000, test_size=10000,
                  optimizer="Adam", torch_version=torch.__version__,
                  train_metrics="accumulated during parameter updates")
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Write after each epoch so completed history survives an interruption.
    with (output_dir / "training_history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy",
                         "val_loss", "val_accuracy"])
        file.flush()
        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train(model, train_loader, criterion, optimizer)
            val_loss, val_acc = test(model, val_loader, criterion)
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])
            file.flush()
            print(f"Epoch [{epoch}/{epochs}] "
                  f"Train Loss: {train_loss:.4f} Accuracy: {train_acc:.2%} "
                  f"Val Loss: {val_loss:.4f} Accuracy: {val_acc:.2%}")

    # Fixed final epoch model; test set is evaluated only after training.
    torch.save(model.state_dict(), output_dir / "mnist_cnn.pth")
    test_loss, test_acc = test(model, test_loader, criterion)
    (output_dir / "test_metrics.json").write_text(json.dumps(
        dict(test_loss=test_loss, test_accuracy=test_acc), indent=2))
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")
