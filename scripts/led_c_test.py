#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 C 守护进程驱动呼吸灯。

与 led_breathe.py 的区别：
  那个用 Python 线程翻身引脚，受 GIL 影响会卡；
  这个只往 /dev/shm/led_duty 写一个数，翻转由 ledpwm 进程完成。

前置条件：
  sudo ~/deskmate/ledpwm 79 100 &     # 守护进程已在跑

用法：
    python3 scripts/led_c_test.py
    python3 scripts/led_c_test.py --hold 20 --period 4
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from ssd1306 import SSD1306  # noqa: E402

DUTY_FILE = "/dev/shm/led_duty"


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def write_duty(v):
    """原子写入：先写临时文件再 rename，避免守护进程读到半个数字。

    若 rename 被拒（文件属主不是当前用户、或目录带 sticky bit），
    退回直接覆盖写——有极小概率被读到中间状态，但不至于完全不能工作。
    """
    v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
    tmp = DUTY_FILE + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write("%.4f" % v)
        os.rename(tmp, DUTY_FILE)
    except OSError:
        with open(DUTY_FILE, "w") as f:
            f.write("%.4f" % v)


def draw(oled, level, duty, phase, tag):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), tag, font=load_font(11), fill=1)
    d.line([0, 16, 127, 16], fill=1)

    d.text((6, 18), "%3d" % int(level * 100), font=load_font(26), fill=1)
    d.text((56, 30), "level", font=load_font(9), fill=1)
    d.text((78, 20), "duty", font=load_font(9), fill=1)
    d.text((78, 31), "%3d%%" % int(round(duty * 100)), font=load_font(11), fill=1)

    d.rectangle([4, 49, 124, 58], outline=1)
    w = int(118 * level)
    if w > 0:
        d.rectangle([5, 50, 5 + w, 57], fill=1)

    px = 4 + int(118 * phase)
    d.line([px, 47, px, 60], fill=1)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", type=float, default=1.5)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--floor", type=float, default=0.04)
    ap.add_argument("--period", type=float, default=4.0)
    ap.add_argument("--hold", type=float, default=20.0)
    args = ap.parse_args()

    if not os.path.exists("/dev/shm/led_duty"):
        print("找不到 /dev/shm/led_duty，说明 ledpwm 还没启动")
        print("先跑：sudo ~/deskmate/ledpwm 79 100 &")
        raise SystemExit(2)

    oled = SSD1306()
    tag = "C daemon / curve %.1f" % args.curve

    print("呼吸 %.0f 秒，周期 %.1f 秒" % (args.hold, args.period))
    print("")

    try:
        t0 = time.perf_counter()
        last = -1.0
        while True:
            t = time.perf_counter() - t0
            if t >= args.hold:
                break

            phase = (t % args.period) / args.period
            raw = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
            level = raw ** args.curve
            if level < args.floor:
                level = 0.0

            duty = level ** args.gamma
            write_duty(duty)

            if t - last >= 0.12:
                last = t
                draw(oled, level, duty, phase, tag)

            time.sleep(0.008)

        write_duty(0.0)
        time.sleep(0.3)

        img = Image.new("1", (128, 64), 0)
        d = ImageDraw.Draw(img)
        d.text((4, 6), "C 方案结束", font=load_font(18), fill=1)
        d.line([0, 28, 127, 28], fill=1)
        d.text((4, 33), "还卡吗？", font=load_font(13), fill=1)
        oled.display(img)

        print("完成。关键问题：还卡吗？")

    finally:
        try:
            write_duty(0.0)
        except Exception:
            pass


if __name__ == "__main__":
    main()
