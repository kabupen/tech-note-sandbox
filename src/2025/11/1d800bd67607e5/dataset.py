# dataset.py
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader

# ---------- 変換 ---------------------------------
# 画像を 0-1 の FloatTensor に変換し、標準化
train_transform = transforms.Compose(
    [
        transforms.ToTensor(),  # Tensor 化 (0〜1)
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST の平均・標準偏差で標準化
    ]
)

test_transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)


# ---------- データローダー取得関数 ----------------
def get_train_loader(batch_size=64, shuffle=True, num_workers=2):
    """MNIST のトレーニングセットの DataLoader を返す"""
    dataset = datasets.MNIST(
        root="data", train=True, download=True, transform=train_transform
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    return loader


def get_test_loader(batch_size=1000, shuffle=False, num_workers=2):
    """MNIST のテストセットの DataLoader を返す"""
    dataset = datasets.MNIST(
        root="data", train=False, download=True, transform=test_transform
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers
    )
    return loader
