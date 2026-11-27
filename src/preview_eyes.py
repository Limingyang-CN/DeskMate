# -*- coding: utf-8 -*-
"""在电脑上预览眼部形态，不需要 OLED 硬件。

两种视图：
  detail —— 4 倍硬边放大，用于检查形状与像素对齐
  oled   —— 3 倍双线性放大 + 光晕，接近 0.96 寸屏上的真实观感

用法：python preview_eyes.py [输出路径] [detail|oled]
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from eye import EyeRenderer, DEMO_STATES, W, H  # noqa: E402

LABEL_H = 22
PAD = 10


def font(size=14):
    from PIL import ImageFont
    for p in (r"C:/Windows/Fonts/simsun.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def to_view(img, mode):
    """把 1-bit 图转成用于预览的 RGB 图。"""
    if mode == "detail":
        return img.convert("RGB").resize((W * 4, H * 4), Image.NEAREST)
    # oled：双线性放大模拟光点扩散，再叠一层高斯光晕
    base = img.convert("L").resize((W * 3, H * 3), Image.BILINEAR)
    glow = base.filter(ImageFilter.GaussianBlur(2.2))
    blended = Image.blend(base, glow, 0.45)
    return blended.convert("RGB")


def build(out_path, mode="oled"):
    r = EyeRenderer()
    tiles = []
    for name, op, dx, dy, brow in DEMO_STATES:
        tiles.append((name, to_view(r.render(op, dx, dy, brow=brow), mode)))
    tiles.append(("眨眼瞬间", to_view(r.render(0.04, 0.0, 0.0, brow="none"), mode)))

    tw = tiles[0][1].size[0]
    th = tiles[0][1].size[1] + LABEL_H
    cols = 2
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + PAD) + PAD, rows * (th + PAD) + PAD), (32, 32, 36))
    d = ImageDraw.Draw(sheet)
    f = font(15)
    for k, (name, im) in enumerate(tiles):
        c, rr = k % cols, k // cols
        x = PAD + c * (tw + PAD)
        y = PAD + rr * (th + PAD)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + th - LABEL_H + 3), name, fill=(205, 205, 210), font=f)
    sheet.save(out_path)
    print("已生成：%s  (%dx%d)  mode=%s" % (out_path, sheet.size[0], sheet.size[1], mode))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "preview_eyes.png"
    mode = sys.argv[2] if len(sys.argv) > 2 else "oled"
    build(out, mode)
