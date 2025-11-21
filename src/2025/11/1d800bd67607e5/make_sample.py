# make_sample.py
"""
簡易的に MNIST 風の 28×28 画像を作成するスクリプト
"""

import os
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = (28, 28)


def create_sample_digit(
    digit: str = "7", filename: str = "sample.png", fontsize: int = 24
):
    """
    digit: 画像に描く数字 (文字列)
    filename: 保存先
    fontsize: フォントサイズ (整数)
    """
    # 1. 黒背景（0）で空のグレースケール画像を作成
    img = Image.new("L", IMG_SIZE, color=0)  # 0 = 黒
    draw = ImageDraw.Draw(img)

    # 2. フォントを取得
    try:
        font = ImageFont.truetype("arial.ttf", fontsize)
    except Exception:
        # 何かエラーならデフォルトフォントへフォールバック
        font = ImageFont.load_default()

    # 3. 文字のサイズを取得（textsize が使えない場合は代替策）
    try:
        # Pillow 10.0 以前
        w, h = draw.textsize(digit, font=font)
    except AttributeError:
        try:
            # Pillow 10.0 以降
            bbox = draw.textbbox((0, 0), digit, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except AttributeError:
            # それでも失敗したら getsize を使う
            w, h = font.getsize(digit)

    # 4. 画像の中心に文字を配置
    position = ((IMG_SIZE[0] - w) // 2, (IMG_SIZE[1] - h) // 2)

    # 5. 白文字（255）で描画
    draw.text(position, digit, fill=255, font=font)

    # 6. 画像を保存
    img.save(filename)
    print(f"Saved sample image as {filename}")


if __name__ == "__main__":
    # 例: 7 を描く
    create_sample_digit(digit="7", filename="sample.png", fontsize=24)
