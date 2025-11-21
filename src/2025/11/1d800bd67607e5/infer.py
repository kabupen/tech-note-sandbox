# infer.py
import argparse
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image


# ---------- モデルクラスは train.py と同じ ----------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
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


# ---------- 推論 ----------------------------------
def infer_image(model, device, img_path):
    # 画像を 28×28 グレースケールで読み込み
    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    image = Image.open(img_path).convert("L")
    input_tensor = transform(image).unsqueeze(0).to(device)  # バッチ次元付与

    with torch.no_grad():
        logits = model(input_tensor)
        prob = torch.softmax(logits, dim=1)
        pred = prob.argmax(dim=1).item()
        confidence = prob.max().item()

    return pred, confidence


# ---------- main ----------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # モデルロード
    model = SimpleCNN(num_classes=10).to(device)
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    if args.image:
        pred, conf = infer_image(model, device, args.image)
        print(f"Image: {args.image}")
        print(f"Prediction: {pred} (confidence={conf:.4f})")
    else:
        # テストセット全体を推論＆精度計算
        from torchvision.datasets import MNIST
        from torch.utils.data import DataLoader

        test_set = MNIST(
            root="data",
            train=False,
            download=True,
            transform=transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
            ),
        )
        loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

        correct = 0
        total = 0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        acc = 100.0 * correct / total
        print(f"Full test set accuracy: {acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST inference")
    parser.add_argument(
        "--model-path",
        type=str,
        default="model.pth",
        help="Path to the trained model file",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a single image (grayscale or color)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for full test set inference",
    )
    args = parser.parse_args()
    main(args)
