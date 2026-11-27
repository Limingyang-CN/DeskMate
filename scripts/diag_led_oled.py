#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""灯带极性诊断（OLED 同步提示版）。

屏幕上显示当前输出的是低电平还是高电平，同时切换 GPIO。
用户只需对照"屏幕写什么"和"灯亮不亮"，不必记时间。

用法：
    python3 scripts/diag_led_oled.py
    python3 scripts/diag_led_oled.py --rounds 3 --hold 4
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import Jetson.GPIO as GPIO  # noqa: E402
from ssd1306 import SSD1306  # noqa: E402


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_state(oled, title, cn, en, idx, total, big=22):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.text((4, 1), title, font=load_font(12), fill=1)
    d.line([0, 17, 127, 17], fill=1)
    d.text((8, 21), cn, font=load_font(big), fill=1)
    d.text((8, 47), en, font=load_font(14), fill=1)
    d.text((100, 49), "%d/%d" % (idx, total), font=load_font(12), fill=1)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--hold", type=float, default=4.0)
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(args.pin, GPIO.OUT)

    oled = SSD1306()
    total = args.rounds * 2
    idx = 0

    try:
        print("开始。屏幕会显示当前电平，请注意灯的状态。")
        print("重点看：屏幕写「低电平 LOW」时灯亮不亮？写「高电平 HIGH」时亮不亮？")
        print("")

        for r in range(args.rounds):
            # ---- 低电平 ----
            idx += 1
            GPIO.output(args.pin, GPIO.LOW)
            draw_state(oled, "LED 极性诊断", "低电平", "LOW", idx, total)
            print("  [%d/%d] 低电平 —— 请观察灯" % (idx, total))
            time.sleep(args.hold)

            # ---- 高电平 ----
            idx += 1
            GPIO.output(args.pin, GPIO.HIGH)
            draw_state(oled, "LED 极性诊断", "高电平", "HIGH", idx, total)
            print("  [%d/%d] 高电平 —— 请观察灯" % (idx, total))
            time.sleep(args.hold)

        # ---- 收尾：回到低电平并提示 ----
        GPIO.output(args.pin, GPIO.LOW)
        img = Image.new("1", (128, 64), 0)
        d = ImageDraw.Draw(img)
        d.text((6, 4), "实验结束", font=load_font(18), fill=1)
        d.line([0, 26, 127, 26], fill=1)
        d.text((6, 30), "低电平时：？", font=load_font(13), fill=1)
        d.text((6, 46), "高电平时：？", font=load_font(13), fill=1)
        oled.display(img)

        print("")
        print("结束。请告诉我：")
        print("  屏幕写「低电平 LOW」的那几段，灯是亮还是灭？")
        print("  屏幕写「高电平 HIGH」的那几段，灯是亮还是灭？")

    finally:
        # 不 cleanup 引脚，保持低电平，避免引脚浮空导致 MOS 误导通
        try:
            GPIO.output(args.pin, GPIO.LOW)
        except Exception:
            pass


if __name__ == "__main__":
    main()
