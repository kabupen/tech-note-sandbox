# train.py
import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from dataset import get_train_loader, get_test_loader


# ---------- CNN モデル --------------------------------
class SimpleCNN(nn.Module):
    """
    2 つの Conv + ReLU + MaxPool を経て
    2 つの Linear を結合したシンプルな CNN
    """

    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 28x28 → 28x28
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28 → 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 14x14 → 14x14
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14 → 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------- 学習ループ --------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if batch_idx % 100 == 0:
            print(
                f"Epoch [{epoch}] Batch [{batch_idx}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    print(f"==> Epoch [{epoch}] Train Loss: {epoch_loss:.4f} " f"Acc: {epoch_acc:.2f}%")
    writer.add_scalar("Loss/train", epoch_loss, epoch)
    writer.add_scalar("Accuracy/train", epoch_acc, epoch)


def validate(model, loader, criterion, device, epoch, writer):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    print(f"==> Epoch [{epoch}] Val  Loss: {epoch_loss:.4f} " f"Acc: {epoch_acc:.2f}%")
    writer.add_scalar("Loss/val", epoch_loss, epoch)
    writer.add_scalar("Accuracy/val", epoch_acc, epoch)
    return epoch_acc


# ---------- main --------------------------------------
def main(args):
    # デバイス設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # データローダー
    train_loader = get_train_loader(
        batch_size=args.batch_size, num_workers=args.workers
    )
    val_loader = get_test_loader(batch_size=args.batch_size, num_workers=args.workers)

    # モデル
    model = SimpleCNN(num_classes=10).to(device)

    # 損失関数 & オプティマイザ
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 学習記録
    writer = SummaryWriter(log_dir=args.log_dir)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer
        )
        acc = validate(model, val_loader, criterion, device, epoch, writer)

        # 最良モデルを保存
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), args.model_path)
            print(f"  ==> Saved best model (Acc={best_acc:.2f}%)")

    writer.close()
    print("Training finished. Best Acc:", best_acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST CNN training")
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument(
        "--workers", type=int, default=2, help="Number of data loading workers"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.pth",
        help="Path to save the best model",
    )
    parser.add_argument(
        "--log-dir", type=str, default="runs", help="TensorBoard log directory"
    )
    args = parser.parse_args()
    main(args)
