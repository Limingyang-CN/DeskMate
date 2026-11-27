# -*- coding: utf-8 -*-
"""SSD1306 128x64 OLED 驱动（I2C，双屏）

相对 v1.0 的三处改动：

1. 写入路径改成直接 open("/dev/i2c-N") + os.write，一次系统调用送完整帧。
   smbus 的 write_i2c_block_data 每 32 字节一次 ioctl，1024 字节要 32 次调用，
   实测多花 20 ms。改成单次写后 bus1 从 113 ms 降到 100 ms（已经是 100 kHz
   总线的物理极限），bus0 从 33 ms 降到 26 ms。

2. 位打包改用 numpy，128x64 从 15 ms 降到 0.4 ms。关键是 packbits 必须
   用 bitorder='little'：SSD1306 的一个字节里 bit0 是最上面那一行。

3. 脏页写入：逐页比较，内容没变的页直接跳过。眼睛动画大部分帧只有局部变化，
   实际平均只写 3~5 页，等效帧率明显提升。眨眼那种整屏都变的帧才会全写。

原 smbus 实现保留为退路（/dev/i2c-* 权限不对时自动启用）。

接线：OLED① VCC-Pin1(3.3V) GND-Pin6 SDA-Pin3 SCL-Pin5  -> bus 1
      OLED② VCC-Pin17(3.3V) GND-Pin25 SDA-Pin27 SCL-Pin28 -> bus 0
"""

import fcntl
import os

try:
    import numpy as np
except ImportError:
    np = None

I2C_SLAVE = 0x0703

WIDTH = 128
HEIGHT = 64
PAGES = HEIGHT // 8
FB_SIZE = PAGES * WIDTH


class SSD1306(object):
    WIDTH = WIDTH
    HEIGHT = HEIGHT
    PAGES = PAGES

    def __init__(self, bus_id=1, addr=0x3C, contrast=0xCF):
        self.bus_id = bus_id
        self.addr = addr
        self.contrast = contrast
        self.fd = None
        self.bus = None
        self.buffer = bytearray(FB_SIZE)
        self._prev = bytearray(b"\xff" * FB_SIZE)
        self._open()
        self._init_panel()

    # ---------- 底层 ----------
    def _open(self):
        path = "/dev/i2c-%d" % self.bus_id
        try:
            self.fd = os.open(path, os.O_RDWR)
            fcntl.ioctl(self.fd, I2C_SLAVE, self.addr)
        except OSError:
            try:
                import smbus
            except ImportError:
                import smbus2 as smbus
            self.bus = smbus.SMBus(self.bus_id)
            self.fd = None

    def _cmd(self, *cmds):
        data = bytes(bytearray([0x00]) + bytearray(cmds))
        if self.fd is not None:
            os.write(self.fd, data)
        else:
            for c in cmds:
                self.bus.write_byte_data(self.addr, 0x00, c)

    def _data(self, payload):
        if self.fd is not None:
            os.write(self.fd, b"\x40" + bytes(payload))
        else:
            for i in range(0, len(payload), 16):
                self.bus.write_i2c_block_data(
                    self.addr, 0x40, list(bytearray(payload[i:i + 16])))

    def _init_panel(self):
        seq = [
            0xAE,        # display off
            0x20, 0x00,  # horizontal addressing
            0xB0,
            0xC8,        # COM scan dec
            0x00, 0x10,
            0x40,
            0x81, self.contrast,
            0xA1,        # segment remap
            0xA6,        # normal display
            0xA8, 0x3F,  # multiplex 1/64
            0xA4,
            0xD3, 0x00,
            0xD5, 0x80,  # clock div
            0xD9, 0xF1,
            0xDA, 0x12,
            0xDB, 0x40,
            0x8D, 0x14,  # charge pump on
            0xAF,        # display on
        ]
        for i in range(0, len(seq), 8):
            self._cmd(*seq[i:i + 8])
        self.clear(force=True)

    # ---------- 位打包 ----------
    def _pack(self, img):
        if img.size != (WIDTH, HEIGHT):
            img = img.resize((WIDTH, HEIGHT))
        if img.mode != "1":
            img = img.convert("1")
        if np is not None:
            a = np.array(img, dtype=np.uint8)
            a = a.reshape(PAGES, 8, WIDTH)
            p = np.packbits(a.transpose(0, 2, 1), axis=2,
                            bitorder="little")
            return bytearray(p.reshape(-1).tobytes())
        buf = bytearray(FB_SIZE)
        px = img.load()
        for page in range(PAGES):
            base = page * WIDTH
            y0 = page * 8
            for x in range(WIDTH):
                b = 0
                for k in range(8):
                    if px[x, y0 + k]:
                        b |= 1 << k
                buf[base + x] = b
        return buf

    # ---------- 对外 ----------
    def display(self, img):
        self.buffer = self._pack(img)
        self.show()

    def image_to_buffer(self, img):
        self.buffer = self._pack(img)
        self.show()

    def show(self, force=False):
        """逐页比较，只写变化的页。"""
        buf = self.buffer
        prev = self._prev
        for page in range(PAGES):
            a = page * WIDTH
            b = a + WIDTH
            seg = buf[a:b]
            if not force and seg == prev[a:b]:
                continue
            self._cmd(0x21, 0, WIDTH - 1, 0x22, page, page)
            self._data(seg)
            prev[a:b] = seg

    def clear(self, force=False):
        self.buffer = bytearray(FB_SIZE)
        self.show(force=force)

    def close(self):
        try:
            self._cmd(0xAE)
        except Exception:
            pass
        try:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
        except Exception:
            pass


def probe(bus_ids=(0, 1, 2, 3, 4, 5), addrs=(0x3C, 0x3D), timeout=3):
    """扫总线，返回 [(bus, addr), ...]。用 timeout 包住，避免死总线卡住整进程。"""
    import subprocess
    found = []
    for bus in bus_ids:
        if not os.path.exists("/dev/i2c-%d" % bus):
            continue
        try:
            p = subprocess.Popen(
                ["timeout", str(timeout), "i2cdetect", "-y", "-r", str(bus)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            out = p.communicate()[0].decode("utf-8", "ignore")
        except Exception:
            continue
        cells = []
        for line in out.splitlines():
            if ":" in line:
                cells.extend(line.split(":", 1)[1].split())
        for addr in addrs:
            if "%02x" % addr in cells:
                found.append((bus, addr))
    return found
