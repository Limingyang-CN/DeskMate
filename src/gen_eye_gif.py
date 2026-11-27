# -*- coding: utf-8 -*-
"""生成眼睛动画 GIF，不需要 OLED 硬件。

按真实的状态机时间轴走一遍：睡眠 → 醒来 → 陪伴 → 担心 → 寻找 → 打盹 → 睡眠，
含随机眨眼与高光游移。

用法：python gen_eye_gif.py [输出路径]
"""

import math
import os
import sys

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from eye import BROW_OF, Blink, EyeRenderer  # noqa: E402

FPS = 12
SCALE = 2

# (持续秒数, 状态名, 目标睁眼度)
TIMELINE = [
    (3.0, "SLEEP", 0.00),
    (2.0, "WAKE", 0.45),
    (6.0, "ACCOMPANY", 0.92),
    (5.0, "CARE", 0.70),
    (4.0, "SEEK", 0.88),
    (4.0, "DOZE", 0.28),
    (2.0, "SLEEP", 0.00),
]


def ease(cur, target, dt, tau):
    return cur + (target - cur) * (1.0 - math.exp(-dt / tau))


def soften(img):
    base = img.convert("L").resize((128 * SCALE, 64 * SCALE), Image.BILINEAR)
    glow = base.filter(ImageFilter.GaussianBlur(1.6))
    return Image.blend(base, glow, 0.45).convert("RGB")


def build(out_path):
    r = EyeRenderer()
    blink = Blink(seed=7)
    dt = 1.0 / FPS

    op = 0.0
    px = py = 0.0
    frames = []
    t_anim = 0.0

    for dur, state, target_op in TIMELINE:
        n = int(dur * FPS)
        brow = BROW_OF.get(state, "normal")
        for _ in range(n):
            t_anim += dt
            if state == "ACCOMPANY":
                dx = 0.22 * math.sin(t_anim * 0.7)
                dy = 0.10 * math.sin(t_anim * 0.43 + 1.1)
            elif state == "SEEK":
                dx = 0.55 * math.sin(t_anim * 3.4)
                dy = 0.06 * math.sin(t_anim * 2.1)
            elif state == "CARE":
                dx = -0.45 + 0.08 * math.sin(t_anim * 0.9)
                dy = -0.35
            elif state in ("SLEEP", "DOZE"):
                dx, dy = 0.0, -0.25
            else:
                dx = dy = 0.0

            b = blink.update(dt)
            op = ease(op, target_op * (1.0 - b), dt, 0.20)
            px = ease(px, dx, dt, 0.12)
            py = ease(py, dy, dt, 0.12)

            img = r.render(op, px, py, brow=brow)
            frames.append(soften(img))

    # GIF 每帧 83 ms，循环播放
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / FPS), loop=0, optimize=True)
    print("已生成：%s  帧数 %d  尺寸 %s" % (out_path, len(frames), frames[0].size))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "eye_demo.gif"
    build(out)
