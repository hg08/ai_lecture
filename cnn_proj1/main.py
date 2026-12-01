# The modules: torch, torchvision, etc
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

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

def load_data(batch_size=64):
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
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    return train_loader, test_loader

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
    torch.manual_seed(2)

    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 5

    # Load dataset
    train_loader, test_loader = load_data(batch_size)

    # Initialize model
    model = SimpleCNN()

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Training
    for epoch in range(epochs):

        train_loss, train_acc = train(
            model,
            train_loader,
            criterion,
            optimizer
        )

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {train_loss:.4f} "
            f"Accuracy: {train_acc*100:.2f}%"
        )

    # Final evaluation
    test_loss, test_acc = test(
        model,
        test_loader,
        criterion
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")

    # Save the trained model
    torch.save(
        model.state_dict(),
        "mnist_cnn.pth"
    )

