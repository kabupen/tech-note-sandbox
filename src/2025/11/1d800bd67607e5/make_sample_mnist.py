# make_sample_mnist.py
"""
MNIST 風の 28×28 画像を作るスクリプト
Mac 標準フォントを探して使えないときは Pillow のデフォルトフォントにフォールバック
"""

import os
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = (28, 28)  # MNIST の画像サイズ
FONT_SIZE = 24  # ちょうど良い大きさになるよう調整


# -------------------------------------------------------------
def find_system_font() -> str | None:
    """
    Mac で一般的に入っているフォントを順に探す
    いずれかが見つかったらそのパスを返す。見つからない場合は None。
    """
    candidates = [
        "/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Menlo-Regular.ttf",
        "/Library/Fonts/Courier New.ttf",
        "/Library/Fonts/Helvetica.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            return fp
    return None


# -------------------------------------------------------------
def create_digit(digit: str = "7", filename: str = "sample.png") -> None:
    # 1️⃣ 黒背景（0）で空の画像を作る
    img = Image.new("L", IMG_SIZE, color=0)
    draw = ImageDraw.Draw(img)

    # 2️⃣ フォント取得
    font_path = find_system_font()
    if font_path is not None:
        try:
            font = ImageFont.truetype(font_path, FONT_SIZE)
            print(f"✓ 使用フォント: {font_path}")
        except Exception:
            # なんらかの理由でロードできなかったら
            font = ImageFont.load_default()
            print("⚠︎ フォントロード失敗 → デフォルトフォントにフォールバック")
    else:
        # フォントが見つからなければデフォルトフォント
        font = ImageFont.load_default()
        print("⚠︎ システムフォントが見つからず、デフォルトフォントを使用")

    # 3️⃣ 文字サイズ取得（Pillow 10+ の `textbbox` もサポート）
    try:
        w, h = draw.textsize(digit, font=font)
    except AttributeError:
        bbox = draw.textbbox((0, 0), digit, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]

    # 4️⃣ 画像の中心に配置
    pos = ((IMG_SIZE[0] - w) // 2, (IMG_SIZE[1] - h) // 2)
    draw.text(pos, digit, fill=255, font=font)

    # 5️⃣ 画像保存
    img.save(filename)
    print(f"✓ 画像を保存しました: {filename}")


# -------------------------------------------------------------
if __name__ == "__main__":
    create_digit(digit="7", filename="sample.png")
