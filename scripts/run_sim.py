# -*- coding: utf-8 -*-
"""无硬件仿真：不接摄像头、不接 OLED、不接 LED，也能完整验证状态机与眼睛动画。

原理：把摄像头本该给出的检测结果，按预设时间轴"喂"给状态机；
      每帧渲染成 PNG 存盘，最后拼成 GIF。
      因此本脚本只依赖 PIL，不需要 TensorRT、pycuda、Jetson.GPIO、smbus。

用法：
    python3 sim.py            # 存 PNG
    python3 sim.py --gif      # 存 PNG 并拼 GIF

输出目录：./sim_out/
"""

import argparse
import math
import os
import random

from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from eye import Blink, EyeRenderer

FPS = 20
DURATION = 40.0
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_out")

# 仿真用压缩时间参数：为了在 40 秒内看完整循环，
# 把实际运行时的 8 s / 52 s 压缩为 4 s / 8 s。
CFG = {
    "care_ratio": 0.55,
    "care_hold": 3.0,
    "care_release": 2.0,
    "wake_hold": 2.0,
    "seek_hold": 4.0,
    "doze_hold": 8.0,
    "tau_pupil": 0.12,
    "tau_lid": 0.20,
    "tau_light": 0.30,
}

# 必须与 src/state.py 的 ST_TARGET 保持一致。
# 曾经这里留着旧值（CARE 0.46 / DOZE 0.30），眼睛重做后没同步，
# 导致仿真图与真机表现不符。
ST_TARGET = {
    "SLEEP": (0.00, 0.00),
    "WAKE": (0.45, 0.50),
    "ACCOMPANY": (0.92, 0.50),
    "CARE": (0.70, 0.35),
    "SEEK": (0.88, 0.25),
    "DOZE": (0.28, 0.10),
}


def scenario(t):
    """返回 (h_rel, cx, cy)；None 表示画面中无人。"""
    if t < 3:
        return None
    if t < 6:
        return (0.30, 0.50, 0.56)
    if t < 14:
        return (0.33, 0.48, 0.56)
    if t < 24:                      # 身体前倾，凑近并保持
        return (0.64, 0.50, 0.60)
    return None                     # 24 s 后离开


def ease(cur, target, dt, tau):
    return cur + (target - cur) * (1.0 - math.exp(-dt / tau))


FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "C:/Windows/Fonts/simsun.ttc",
]


def load_cjk_font(size=14):
    """找一个支持中文的字体；找不到就用默认字体并降级为英文标签。"""
    from PIL import ImageFont
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size), True
            except Exception:
                continue
    return ImageFont.load_default(), False


def log(msg):
    print(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true", help="额外生成 GIF")
    ap.add_argument("--no-png", action="store_true", help="不保存单帧 PNG")
    ap.add_argument("--sheet", action="store_true", help="生成六种状态的对比图")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    renderer = EyeRenderer()
    rnd = random.Random(20261029)
    blink = Blink(seed=20261029)

    state = "SLEEP"
    t_state = 0.0
    t_close = 0.0
    t_far = 0.0

    openness = 0.0
    px = py = 0.0
    bright = 0.0
    t_anim = 0.0

    dt = 1.0 / FPS
    total = int(DURATION * FPS)
    frames = []
    last_log = ""

    for i in range(total):
        t = i * dt
        t_anim += dt
        det = scenario(t)
        has = det is not None
        h_rel, cx, cy = (det if has else (0.0, 0.5, 0.5))
        tgt_dx = (cx - 0.5) * 2.0
        tgt_dy = (cy - 0.5) * 2.0

        # ---------------- 状态机（与 main.py 逻辑一致） ----------------
        if state == "SLEEP":
            if has:
                state, t_state = "WAKE", t
        elif state == "WAKE":
            if not has:
                state, t_state = "SEEK", t
            elif t - t_state >= CFG["wake_hold"]:
                state, t_state = "ACCOMPANY", t
        elif state == "ACCOMPANY":
            if not has:
                state, t_state = "SEEK", t
            elif h_rel > CFG["care_ratio"]:
                if t - t_close >= CFG["care_hold"]:
                    state, t_state = "CARE", t
            else:
                t_close = t
        elif state == "CARE":
            if not has:
                state, t_state = "SEEK", t
            elif h_rel < CFG["care_ratio"]:
                if t - t_far >= CFG["care_release"]:
                    state, t_state = "ACCOMPANY", t
            else:
                t_far = t
        elif state == "SEEK":
            if has:
                state, t_state = "ACCOMPANY", t
            elif t - t_state >= CFG["seek_hold"]:
                state, t_state = "DOZE", t
        elif state == "DOZE":
            if has:
                state, t_state = "WAKE", t
            elif t - t_state >= CFG["doze_hold"]:
                state, t_state = "SLEEP", t

        if state != last_log:
            log("  %5.2f s  →  %s" % (t, state))
            last_log = state

        # ---------------- 目标值 ----------------
        base_open, base_bright = ST_TARGET[state]
        if state == "ACCOMPANY":
            base_bright = 0.5 + 0.10 * math.sin(t_anim * 1.6)
            tgt_dx += 0.10 * math.sin(t_anim * 0.7)
            tgt_dy += 0.06 * math.sin(t_anim * 0.43 + 1.1)
        elif state == "CARE":
            tgt_dx = -0.62 + 0.12 * math.sin(t_anim * 0.9)
            tgt_dy = -0.15
        elif state == "SEEK":
            tgt_dx = 0.95 * math.sin(t_anim * 4.0)
            tgt_dy = 0.05 * math.sin(t_anim * 3.1)
        elif state in ("SLEEP", "DOZE"):
            tgt_dx, tgt_dy = 0.0, -0.4

        # ---------------- 缓动 ----------------
        px = ease(px, tgt_dx, dt, CFG["tau_pupil"])
        py = ease(py, tgt_dy, dt, CFG["tau_pupil"])
        b = blink.update(dt)
        openness = ease(openness, base_open * (1.0 - b), dt, CFG["tau_lid"])
        bright = ease(bright, base_bright, dt, CFG["tau_light"])

        img = renderer.render(openness, px, py)

        # 左下角一盏亮度条，代替真实 LED，便于观察灯光变化
        from PIL import ImageDraw
        d = ImageDraw.Draw(img)
        bar_w = int(20 * bright)
        if bar_w > 0:
            d.rectangle([2, 58, 2 + bar_w, 62], fill=1)

        if not args.no_png:
            img.save(os.path.join(OUT_DIR, "f%04d.png" % i))
        frames.append(img)

    log("共 %d 帧，已写入 %s" % (len(frames), OUT_DIR))

    if args.gif:
        gif_frames = []
        step = 2
        for im in frames[::step]:
            gif_frames.append(im.convert("L").resize((384, 192), Image.NEAREST))
        path = os.path.join(OUT_DIR, "deskmate_sim.gif")
        gif_frames[0].save(path, save_all=True, append_images=gif_frames[1:],
                           duration=int(1000 * step / FPS), loop=0)
        log("GIF 已生成：%s（%d 帧）" % (path, len(gif_frames)))

    if args.sheet:
        from PIL import ImageDraw, ImageFont
        font, cjk_ok = load_cjk_font(14)
        picks = [(1.2, "睡眠 SLEEP", "SLEEP"), (4.0, "醒来 WAKE", "WAKE"),
                 (10.0, "陪伴 ACCOMPANY", "ACCOMPANY"), (20.0, "担心 CARE", "CARE"),
                 (26.0, "寻找 SEEK", "SEEK"), (32.0, "打盹 DOZE", "DOZE")]
        tiles = []
        for ts, name, key in picks:
            fi = min(int(ts * FPS), len(frames) - 1)
            im = frames[fi].convert("L").resize((320, 160), Image.NEAREST).convert("RGB")
            d = ImageDraw.Draw(im)
            d.text((6, 4), name if cjk_ok else key, fill=(120, 120, 120), font=font)
            tiles.append(im)
        tw, th = tiles[0].size
        cols, rows = 2, 3
        sheet = Image.new("RGB", (cols * tw + 8, rows * th + 16), (255, 255, 255))
        for k, im in enumerate(tiles):
            c, r = k % cols, k // cols
            sheet.paste(im, (c * (tw + 8), r * (th + 8)))
        path = os.path.join(OUT_DIR, "states_sheet.png")
        sheet.save(path)
        log("状态对比图已生成：%s" % path)

    log("左下角白色小条代表 LED 亮度，非真实显示内容。")


if __name__ == "__main__":
    log("=== DeskMate 无硬件仿真 ===")
    log("状态机时间轴：0-3 s 无人 / 3-6 s 出现 / 6-14 s 在座 / 14-24 s 凑近 / 24 s 后离开")
    log("预期状态序列：SLEEP → WAKE → ACCOMPANY → CARE → SEEK → DOZE → SLEEP")
    log("")
    main()
