# -*- coding: utf-8 -*-
"""生成新旧造型对比图，用于说明改动。

旧版：单只 104x46 细长椭圆 + 小瞳孔 + 单高光（被反馈为"诡异"）
新版：双眼 + 杏仁眼廓 + 大虹膜 + 双高光 + 眉毛
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from eye import EyeRenderer  # noqa: E402

W, H = 128, 64
SCALE = 3
LABEL_H = 26


def font(size=15):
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


def old_eye(openness=0.9, dx=0.0, dy=0.0):
    """旧版造型：单只细长椭圆眼，小瞳孔，单高光。"""
    EYE_W, EYE_H = 104, 46
    CX, CY = W // 2, H // 2 - 3
    PUPIL_R = 11.5

    img = Image.new("1", (W, H), 0)
    d = ImageDraw.Draw(img)
    eye_h = max(3.0, EYE_H * openness)
    box = [CX - EYE_W // 2, CY - eye_h / 2, CX + EYE_W // 2, CY + eye_h / 2]
    d.ellipse(box, fill=1)
    r = PUPIL_R * (0.55 + 0.45 * openness)
    r = min(r, eye_h / 2.0 - 1.2)
    if r < 1.5:
        r = 1.5
    max_rx = EYE_W / 2 - r - 2
    max_ry = max(0.0, eye_h / 2 - r - 1)
    px = CX + dx * max_rx
    py = CY + dy * max_ry
    d.ellipse([px - r, py - r, px + r, py + r], fill=0)
    d.ellipse([px - r, py - r, px + r, py + r], outline=1, width=1)
    if openness > 0.35:
        hr = max(1.5, r * 0.28)
        d.ellipse([px - r * 0.35 - hr, py - r * 0.35 - hr,
                   px + r * 0.35 + hr, py + r * 0.35 + hr], fill=1)
    return img


def to_view(img):
    base = img.convert("L").resize((W * SCALE, H * SCALE), Image.BILINEAR)
    glow = base.filter(ImageFilter.GaussianBlur(2.0))
    return Image.blend(base, glow, 0.45).convert("RGB")


def build(out_path):
    r = EyeRenderer()
    pairs = [
        ("旧版 · 单只大眼", old_eye(0.92, 0.25, 0.0)),
        ("新版 · 双眼", r.render(0.92, 0.30, 0.05, brow="normal")),
        ("旧版 · 眯眼", old_eye(0.46, -0.6, 0.0)),
        ("新版 · 担心", r.render(0.70, -0.50, -0.45, brow="worry")),
    ]
    tiles = [(t, to_view(i)) for t, i in pairs]
    tw, th = W * SCALE, H * SCALE + LABEL_H
    sheet = Image.new("RGB", (2 * (tw + 10) + 10, 2 * (th + 10) + 10), (34, 34, 38))
    d = ImageDraw.Draw(sheet)
    f = font(16)
    for k, (title, im) in enumerate(tiles):
        c, rr = k % 2, k // 2
        x = 10 + c * (tw + 10)
        y = 10 + rr * (th + 10)
        sheet.paste(im, (x, y))
        color = (150, 150, 155) if title.startswith("旧") else (120, 205, 150)
        d.text((x + 2, y + th - LABEL_H + 4), title, fill=color, font=f)
    sheet.save(out_path)
    print("已生成对比图：%s (%dx%d)" % (out_path, sheet.size[0], sheet.size[1]))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "compare.png"
    build(out)
