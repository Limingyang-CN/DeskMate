#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""灯带极性诊断：固定输出低/高电平各若干秒，看灯跟随还是不跟随。

结论对照：
  低电平时灭、高电平时亮  -> 高电平触发，逻辑正常（问题在别处）
  低电平时亮、高电平时灭  -> 低电平触发，需要反转输出
  两段都一直亮            -> 信号没到模块（SIG/VCC 接错）或模块常通
  两段都一直灭            -> 供电或回路断了
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import Jetson.GPIO as GPIO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=12)
    ap.add_argument("--hold", type=float, default=5.0)
    args = ap.parse_args()

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BOARD)
    GPIO.setup(args.pin, GPIO.OUT)

    try:
        print("")
        print("=" * 46)
        print("  第 1 段：输出【低电平】%.0f 秒" % args.hold)
        print("  请盯着灯：现在是亮还是灭？")
        print("=" * 46)
        GPIO.output(args.pin, GPIO.LOW)
        time.sleep(args.hold)

        print("")
        print("=" * 46)
        print("  第 2 段：输出【高电平】%.0f 秒" % args.hold)
        print("  请盯着灯：现在是亮还是灭？")
        print("=" * 46)
        GPIO.output(args.pin, GPIO.HIGH)
        time.sleep(args.hold)

        print("")
        print("=" * 46)
        print("  第 3 段：恢复【低电平】，保持 3 秒")
        print("=" * 46)
        GPIO.output(args.pin, GPIO.LOW)
        time.sleep(3.0)
    finally:
        GPIO.output(args.pin, GPIO.LOW)
        GPIO.cleanup()

    print("")
    print("实验结束。请回答：")
    print("  第 1 段（低电平）时，灯是  A.亮  B.灭")
    print("  第 2 段（高电平）时，灯是  A.亮  B.灭")
    print("")
    print("  A/B  -> 高电平触发，逻辑正常")
    print("  B/A  -> 低电平触发，需要反转输出")
    print("  A/A  -> 信号没到模块，查 SIG 与 VCC")
    print("  B/B  -> 供电或回路断开，查 VIN+ 与灯带红黑")


if __name__ == "__main__":
    main()
