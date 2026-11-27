#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""灯带最小验证。

分两步，每步对应一个可能的问题：
  1. 闪烁三次 —— 验证接线对不对、极性有没有接反
  2. 呼吸渐变 —— 验证 PWM 调光是否真的在调，而不是只有亮/灭两档

用法：
    python3 scripts/test_led.py
    python3 scripts/test_led.py --pin 12 --hold 8
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

try:
    import Jetson.GPIO as GPIO
except Exception as exc:                                  # noqa: BLE001
    print("导入 Jetson.GPIO 失败: %s" % exc)
    raise SystemExit(1)

from software_pwm import SoftwarePWM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=12, help="BOARD 编号，默认 Pin 12 = GPIO79")
    ap.add_argument("--hold", type=float, default=6.0, help="呼吸渐变的秒数")
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)

    try:
        pwm = SoftwarePWM(GPIO, args.pin, freq=200, initial=0.0)
    except Exception as exc:                              # noqa: BLE001
        print("初始化 PWM 失败: %s" % exc)
        print("检查 /dev/gpiochip0 权限是否为 root:gpio 0660")
        GPIO.cleanup()
        raise SystemExit(2)

    print("[1/2] 闪烁三次，验证接线与极性")
    for i in range(3):
        print("      第 %d 次：亮" % (i + 1))
        pwm.set(1.0)
        time.sleep(0.6)
        pwm.set(0.0)
        time.sleep(0.5)

    print("[2/2] 呼吸渐变 %.0f 秒，验证 PWM 调光" % args.hold)
    print("      亮度应连续变化，不是只有亮/灭两档")
    t0 = time.time()
    peak = 0.0
    while time.time() - t0 < args.hold:
        t = time.time() - t0
        # 1.5 秒一个完整呼吸周期
        v = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 1.5)
        v = max(0.0, min(1.0, v))
        pwm.set(v)
        if v > peak:
            peak = v
        time.sleep(0.01)

    pwm.set(0.0)
    pwm.stop()
    GPIO.cleanup()

    print("完成。峰值占空比 %.0f %%" % (peak * 100))
    print("如果灯全灭：检查 VIN+ 是否接 Pin 4（5V）、灯带红黑是否接反")
    print("如果只有亮灭两档：检查 MOS 的 SIG 是否接到 Pin 12")


if __name__ == "__main__":
    main()
