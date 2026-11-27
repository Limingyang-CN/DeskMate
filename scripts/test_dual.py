#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""双屏 + 蜂鸣器 联合自检（不接摄像头也能跑）。

依次把六种状态的眼睛推到两块屏上，每种停 2 秒，最后测蜂鸣器。
用来确认：分屏渲染方向对不对、哪块屏是左眼、刷新率多少、蜂鸣器响不响。

用法：python3 scripts/test_dual.py
      python3 scripts/test_dual.py --no-buzz
"""

import os
import sys
import time

sys.path.insert(0, "/home/jetson/deskmate/src")

from buzzer import Buzzer                    # noqa: E402
from eye_single import SingleEyeRenderer     # noqa: E402
from oled_pair import OledPair               # noqa: E402

STATES = [
    ("ACCOMPANY 陪伴", 0.92, 0.30, 0.05, "normal"),
    ("CARE 担心", 0.70, -0.50, -0.45, "worry"),
    ("DOZE 打盹", 0.28, 0.10, -0.50, "sleepy"),
    ("SEEK 寻找", 0.88, 1.00, 0.02, "normal"),
    ("SLEEP 睡眠", 0.00, 0.00, 0.00, "none"),
    ("WAKE 醒来", 0.45, 0.00, 0.00, "normal"),
]


def main():
    pair = OledPair()
    left = SingleEyeRenderer("L")
    right = SingleEyeRenderer("R")

    for name, op, dx, dy, brow in STATES:
        print("→", name)
        t_end = time.time() + 2.0
        while time.time() < t_end:
            pair.submit(left.render(op, dx, dy, brow=brow),
                        right.render(op, dx, dy, brow=brow))
            time.sleep(0.04)

    print("\n落盘状态：")
    for nm, ok, ms, err, hz in pair.status():
        print("  %s  %s  单帧 %.0f ms  %s  总刷新 %.1f Hz"
              % (nm, "在线" if ok else "离线", ms, err, hz))

    if "--no-buzz" not in sys.argv:
        print("\n蜂鸣器：正常节奏 3 秒")
        b = Buzzer()
        b.start_warn(1.0)
        time.sleep(3.0)
        print("蜂鸣器：急促节奏 3 秒")
        b.start_warn(0.35)
        time.sleep(3.0)
        b.stop_warn()
        b.close()

    pair.shutdown()
    print("自检结束")


if __name__ == "__main__":
    main()
