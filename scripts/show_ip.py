#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在 OLED 上显示本机 IP，供开机自启时当"工牌"用。

为什么需要它：校园网只给动态 IP，且禁止静态 IP 与 mDNS，
断电重启后地址会变。把 IP 打在屏上，抬眼就能看到，不必再扫描网段。

用法：
    python3 scripts/show_ip.py            # 等网络就绪后显示 IP（开机自启用这个）
    python3 scripts/show_ip.py --no-wait  # 不等网络，立刻显示当前值
    python3 scripts/show_ip.py --test     # 画测试图案，检查屏幕有没有缺行缺列
"""
import argparse
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

try:
    from ssd1306 import SSD1306
except Exception as exc:                                  # noqa: BLE001
    print("OLED 驱动导入失败: %s" % exc)
    raise SystemExit(1)


def local_ip(ifname="wlan0"):
    """优先取指定网卡的 IPv4，取不到再退回默认路由出口。"""
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", ifname],
            universal_newlines=True)
        for tok in out.split():
            if "/" in tok and tok.count(".") == 3:
                return tok.split("/")[0]
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("223.5.5.5", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return ""


def is_usable(ip):
    """排除空值、0.0.0.0 和 169.254 自协商地址。"""
    if not ip:
        return False
    if ip == "0.0.0.0":
        return False
    if ip.startswith("169.254."):
        return False
    return ip.count(".") == 3


def wait_for_ip(ifname, timeout=60):
    """开机时 WiFi 要几秒才连上，这里轮询等待，避免把 0.0.0.0 打到屏上。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        ip = local_ip(ifname)
        if is_usable(ip):
            return ip
        time.sleep(1.5)
    return local_ip(ifname)


def open_oled(retries=6, delay=1.5):
    """打开 OLED，失败重试。

    开机时有两个时序问题：
      1. /dev/i2c-1 的节点由 udev 创建，可能比本服务晚出现
      2. OLED 模块自身需要上电稳定期，太快发初始化命令会被忽略
    服务以 oneshot 运行，只跑一次，因此必须自己重试，不能指望 systemd 拉起来。
    """
    last = None
    for i in range(retries):
        try:
            return SSD1306()
        except Exception as exc:                          # noqa: BLE001
            last = exc
            if i < retries - 1:
                print("打开 OLED 失败（第 %d 次），%.1fs 后重试: %s"
                      % (i + 1, delay, type(exc).__name__))
                time.sleep(delay)
    print("打开 OLED 失败（地址 0x3C）: %s" % last)
    print("先跑 sudo i2cdetect -y -r 1 确认屏幕在线")
    raise SystemExit(2)


def load_font(size):
    for path in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_ip(oled, ip):
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)

    d.text((4, 2), "DeskMate", font=load_font(14), fill=1)
    d.line([0, 20, 127, 20], fill=1, width=1)

    if is_usable(ip):
        parts = ip.split(".")
        d.text((4, 23), "%s.%s." % (parts[0], parts[1]), font=load_font(17), fill=1)
        d.text((4, 41), "%s.%s" % (parts[2], parts[3]), font=load_font(17), fill=1)
    else:
        # 网络还没起来：给出明确提示，而不是显示 0.0.0.0
        d.text((4, 24), "等待网络", font=load_font(16), fill=1)
        d.text((4, 45), "connecting...", font=load_font(11), fill=1)

    oled.display(img)


def draw_test(oled):
    """测试图案：边框 + 对角线 + 四角方块，用来判断有没有缺行缺列。"""
    img = Image.new("1", (128, 64), 0)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 127, 63], outline=1)
    d.line([0, 0, 127, 63], fill=1)
    d.line([127, 0, 0, 63], fill=1)
    for x, y in ((0, 0), (122, 0), (0, 58), (122, 58)):
        d.rectangle([x, y, x + 5, y + 5], fill=1)
    d.text((44, 26), "TEST", font=load_font(16), fill=0)
    oled.display(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="显示测试图案")
    ap.add_argument("--iface", default="wlan0", help="取哪个网卡的 IP")
    ap.add_argument("--no-wait", action="store_true", help="不等网络，立刻显示")
    ap.add_argument("--timeout", type=int, default=60, help="等网络的上限秒数")
    args = ap.parse_args()

    oled = open_oled()

    if args.test:
        draw_test(oled)
        print("已显示测试图案。检查屏幕：")
        print("  - 外框四条边是否完整（缺边 = 列偏移）")
        print("  - 对角线是否从左上角到右下角（错位 = 行映射错误）")
        print("  - 四个角的小方块是否都在")
        return

    # 先画一帧"等待网络"，避免开机后屏幕空白几秒让人以为没通电
    draw_ip(oled, "")

    if args.no_wait:
        ip = local_ip(args.iface)
    else:
        ip = wait_for_ip(args.iface, args.timeout)

    draw_ip(oled, ip)

    if is_usable(ip):
        print("屏幕已显示 IP: %s" % ip)
        print("网页监视器: http://%s:8080" % ip)
    else:
        print("网络未就绪，屏幕显示等待提示（最近一次地址: %s）" % (ip or "无"))


if __name__ == "__main__":
    main()
