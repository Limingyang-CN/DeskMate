#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""外设接线自检：接完线跑一次，逐项报 OK / FAIL。

检查项：
  1. I2C 总线 0~5 全扫，报告每颗 OLED 出现在哪条总线、什么地址
  2. 蜂鸣器（GPIO 194 / Pin 15）响三声
  3. 灯带（GPIO 79 / Pin 12）亮-灭一次

用法：python3 scripts/test_periph.py
      python3 scripts/test_periph.py --no-buzz   只扫 I2C
"""

import os
import subprocess
import sys
import time

BUZZ_GPIO = 194      # Pin 15
LED_GPIO = 79        # Pin 12
OLED_ADDRS = (0x3C, 0x3D)


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    out = p.communicate()[0].decode("utf-8", "replace")
    return p.returncode, out


def scan_i2c():
    print("=" * 56)
    print("1) I2C 扫描")
    print("=" * 56)
    found = []
    for bus in range(6):
        path = "/dev/i2c-%d" % bus
        if not os.path.exists(path):
            continue
        # 必须加 timeout：某些总线（如 DDC/电源总线）无设备时会一直卡住
        rc, out = sh("timeout 3 i2cdetect -y -r %d 2>&1" % bus)
        if rc != 0 or "UU" == out.strip():
            print("  总线 %d : 跳过（打不开或超时）" % bus)
            continue
        hits = []
        for line in out.splitlines():
            parts = line.split(":")
            if len(parts) < 2:
                continue
            for i, cell in enumerate(parts[1].split()):
                if cell not in ("--",) and len(cell) == 2:
                    try:
                        hits.append(int(cell, 16))
                    except ValueError:
                        pass
        if hits:
            print("  总线 %d : %s" % (bus, "  ".join("0x%02X" % h for h in hits)))
            for h in hits:
                if h in OLED_ADDRS:
                    found.append((bus, h))
        else:
            print("  总线 %d : 空" % bus)

    print()
    if not found:
        print("  ✗ 没扫到任何 OLED（0x3C/0x3D）。查 VCC/GND、SDA/SCL 是否插反。")
    else:
        for bus, addr in found:
            print("  ✓ 发现 OLED：/dev/i2c-%d  地址 0x%02X" % (bus, addr))
        if len(found) == 1:
            print("  · 只发现 1 块。第二块可能没接好，或地址还是 0x3C 撞车了。")
        elif len(found) == 2:
            print("  ✓ 两块都在，地址不冲突。")
        else:
            print("  ! 发现 %d 个，数量不对劲，检查是否同一块被重复报。" % len(found))
    print()
    return found


def gpio_write(num, val):
    base = "/sys/class/gpio/gpio%d" % num
    if not os.path.exists(base):
        with open("/sys/class/gpio/export", "w") as f:
            f.write(str(num))
        time.sleep(0.15)
    with open(base + "/direction", "w") as f:
        f.write("out")
    with open(base + "/value", "w") as f:
        f.write("1" if val else "0")


def gpio_release(num):
    base = "/sys/class/gpio/gpio%d" % num
    try:
        if os.path.exists(base):
            with open("/sys/class/gpio/unexport", "w") as f:
                f.write(str(num))
    except Exception:
        pass


def test_buzz():
    print("=" * 56)
    print("2) 蜂鸣器（Pin 15 / GPIO 194）")
    print("=" * 56)
    try:
        gpio_write(BUZZ_GPIO, 0)
        for i in range(3):
            gpio_write(BUZZ_GPIO, 1)
            time.sleep(0.12)
            gpio_write(BUZZ_GPIO, 0)
            time.sleep(0.18)
        print("  ✓ 已输出 3 声脉冲。听到了就是对的；没声音查 VCC/GND。")
    except Exception as e:
        print("  ✗ 失败：%s" % e)
        print("    多半是 GPIO 权限问题，见 udev 规则。")
    finally:
        gpio_release(BUZZ_GPIO)
    print()


def test_led():
    print("=" * 56)
    print("3) 灯带（Pin 12 / GPIO 79）")
    print("=" * 56)
    try:
        gpio_write(LED_GPIO, 1)
        time.sleep(0.6)
        gpio_write(LED_GPIO, 0)
        print("  ✓ 已亮 0.6 秒后熄灭。")
    except Exception as e:
        print("  ✗ 失败：%s" % e)
    print()


if __name__ == "__main__":
    scan_i2c()
    if "--no-buzz" not in sys.argv:
        test_buzz()
        test_led()
    print("自检结束。")
