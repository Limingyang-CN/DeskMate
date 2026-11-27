# -*- coding: utf-8 -*-
"""拟人化眼部渲染（可爱卡通风格）。

造型依据儿童卡通角色的"婴儿图式"（baby schema），六条硬约束：

1. 双眼而非单眼 —— 单只占满屏幕的大眼会产生"被窥视"的压迫感
2. 虹膜横向几乎占满眼宽 —— 眼白只在上下留一条弧形，四周留白会读成"靶心"
3. 虹膜顶部贴住上眼睑 —— 上方只留 1.5 px，下方留白多，才像被眼皮包着的眼睛
4. 双高光（一大一小）—— 单高光呆板，双高光是"水润有神"的关键
5. 杏仁形眼廓 —— 有尖角（眼角），虹膜偏移时露的白是三角形而不是月牙
6. 眉毛跟随眼顶 —— 眼睛眯起时眉毛跟着下移，否则会飘在额头上

单色屏没有灰度，"睁眼程度"靠上眼睑高度表达，不靠透明度。

运行 demo：python3 eye.py --demo
"""

import argparse
import math
import time

from PIL import Image, ImageDraw

W, H = 128, 64

EYE_W = 38.0          # 单眼宽度（略小于高，接近圆而不显呆）
EYE_UP = 23.0         # 上眼睑弧高（全睁）
EYE_DN = 17.0         # 下眼睑弧高（全睁）
EYE_H = EYE_UP + EYE_DN
LX, RX = 31.0, 97.0   # 左右眼中心 x（眼距 66，眼距宽 = 幼态）
CY = 36.0             # 眼中心 y
IRIS_RX = 19.5        # 虹膜横向半径：几乎占满眼宽，左右只留 1.5 px
IRIS_RY = 15.5        # 虹膜纵向半径
BROW_GAP = 3.0        # 眉毛底边距眼顶的距离

# 状态 -> 眉毛形态
BROW_OF = {
    "SLEEP": "none",
    "WAKE": "normal",
    "ACCOMPANY": "normal",
    "CARE": "worry",
    "SEEK": "normal",
    "DOZE": "sleepy",
}


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _shape(cx, cy, up, dn, w):
    """杏仁形轮廓：上下两条弧交于左右两个尖角。

    椭圆轮廓没有眼角，虹膜一偏移就露出一大片弧形白边，读起来是"翻白眼"。
    虹膜复用同一形状按比例缩小，两者贴合，边缘不会露出奇怪的三角形。
    """
    N = 32
    pts = []
    for i in range(N + 1):                      # 上弧：左尖 -> 顶部 -> 右尖
        th = math.pi * i / N
        pts.append((cx - w * math.cos(th), cy - up * math.sin(th)))
    for i in range(N + 1):                      # 下弧：右尖 -> 底部 -> 左尖
        th = math.pi * i / N
        pts.append((cx + w * math.cos(th), cy + dn * math.sin(th)))
    return pts


def _lid_heights(openness):
    """返回当前的上、下眼睑弧高。上眼睑随睁眼度下降，下眼睑只轻微收缩。"""
    up = max(2.0, EYE_UP * openness)
    dn = max(2.5, EYE_DN * (0.58 + 0.42 * openness))
    return up, dn


IRIS_K = 0.84        # 虹膜相对眼廓的缩放比


def _draw_eye(d, cx, openness, dx, dy, highlight):
    up, dn = _lid_heights(openness)
    half = EYE_W / 2.0
    d.polygon(_shape(cx, CY, up, dn, half), fill=1)

    # 虹膜：与眼廓同形状，按 IRIS_K 缩小。形状一致才会各处贴合，
    # 用椭圆会导致杏仁形的四个角落露出三角形白斑。
    iw = half * IRIS_K
    iup = up * IRIS_K
    idn = dn * IRIS_K

    # 虹膜顶部略低于上眼睑：上方留 2 px，下方留白更多（上贴下留才是眼睛）
    iy = CY - up + 2.0 + iup

    # 横向只放少量余量：眼宽 42、虹膜宽 37，本来空间就小。
    # 视线感主要靠高光位移承担 —— 人眼对高光位置比对虹膜位置敏感得多。
    travel_x = max(0.0, half - iw) * 0.7
    slack_y = max(0.0, CY + dn - (iy + idn))
    ix = cx + dx * travel_x
    iy = iy + dy * slack_y * 0.6

    d.polygon(_shape(ix, iy, iup, idn, iw), fill=0)

    if highlight and (up + dn) > 12.0:
        m = min(iw, (iup + idn) / 2.0)
        # 主高光：左上方，占虹膜 24 %，太大就会把虹膜切成月牙
        r1 = max(1.5, m * 0.22)
        hx1 = ix - iw * 0.40 + dx * 2.6
        hy1 = iy - iup * 0.45 + dy * 1.6
        d.ellipse([hx1 - r1, hy1 - r1, hx1 + r1, hy1 + r1], fill=1)
        # 次高光：右下方的小亮点，与主高光对角呼应
        r2 = max(0.9, m * 0.10)
        hx2 = ix + iw * 0.34 + dx * 2.6
        hy2 = iy + idn * 0.45 + dy * 1.6
        d.ellipse([hx2 - r2, hy2 - r2, hx2 + r2, hy2 + r2], fill=1)


def _draw_closed(d, cx):
    """闭眼：上下眼睑各一条弧，中间留一条暗缝，读作"合拢的眼"而不是"一道眉"。"""
    d.arc([cx - 13, CY - 6, cx + 13, CY + 5], 192, 348, fill=1, width=2)
    d.arc([cx - 12, CY - 1, cx + 12, CY + 9], 192, 348, fill=1, width=2)


def _draw_brow(d, cx, kind, eye_top):
    """眉毛。y 跟随眼顶，避免眼睛眯起时眉毛飘在额头上。"""
    if kind == "none":
        return
    y = max(1.0, eye_top - 9.0)
    if kind == "worry":
        # 八字眉：内端高、外端低，读作"关切"而不是"凶狠"
        inner = 7.0 if cx < W / 2.0 else -7.0
        outer = -11.0 if cx < W / 2.0 else 11.0
        d.line([cx + outer, y + 5, cx + inner, y], fill=1, width=2)
    elif kind == "sleepy":
        d.line([cx - 10, y + 4, cx + 10, y + 4], fill=1, width=2)
    else:
        # 平缓微弯的短眉，两端略下垂、中间轻抬
        d.arc([cx - 11, y, cx + 11, y + 7], 208, 332, fill=1, width=2)


class EyeRenderer(object):
    """纯函数式渲染器：给定状态参数，返回一张 128x64 的单色图。"""

    def render(self, openness=0.9, dx=0.0, dy=0.0, highlight=True, brow="auto"):
        """
        openness : 0.0 全闭 ~ 1.0 全睁
        dx, dy   : 虹膜偏移，归一化到 [-1, 1]
        brow     : none / normal / worry / sleepy，auto 时按睁眼度推断
        """
        openness = _clamp(float(openness), 0.0, 1.0)
        img = Image.new("1", (W, H), 0)
        d = ImageDraw.Draw(img)

        if brow == "auto":
            brow = "normal" if openness > 0.55 else "sleepy"

        if openness < 0.07:
            _draw_closed(d, LX)
            _draw_closed(d, RX)
            return img

        _draw_eye(d, LX, openness, dx, dy, highlight)
        _draw_eye(d, RX, openness, dx, dy, highlight)
        up, _ = _lid_heights(openness)
        _draw_brow(d, LX, brow, CY - up)
        _draw_brow(d, RX, brow, CY - up)
        return img


class Blink:
    """眨眼时序：2~6 秒随机间隔，闭 80 ms 开 120 ms，偶发连眨。"""

    def __init__(self, seed=None):
        import random
        self.rnd = random.Random(seed)
        self.t = 0.0
        self.next_at = self._interval()
        self.phase = 0.0
        self.active = False

    def _interval(self):
        return self.rnd.uniform(2.0, 6.0)

    def update(self, dt):
        """返回本帧的眨眼压下量 0~1（1 表示完全闭）。"""
        if not self.active:
            self.t += dt
            if self.t >= self.next_at:
                self.active = True
                self.t = 0.0
                self.phase = 0.0
                self.double = self.rnd.random() < 0.18
            return 0.0

        self.phase += dt
        if self.phase < 0.08:
            return self.phase / 0.08
        if self.phase < 0.20:
            return 1.0 - (self.phase - 0.08) / 0.12
        self.active = False
        self.t = 0.0
        self.next_at = 0.18 if getattr(self, "double", False) else self._interval()
        return 0.0


DEMO_STATES = [
    ("SLEEP", 0.00, 0.0, 0.0, "none"),
    ("WAKE", 0.45, 0.0, 0.0, "normal"),
    ("ACCOMPANY", 0.92, 0.30, 0.05, "normal"),
    ("CARE", 0.70, -0.50, -0.45, "worry"),
    ("SEEK", 0.88, 1.00, 0.02, "normal"),
    ("DOZE", 0.28, 0.10, -0.55, "sleepy"),
]


def run_demo():
    from ssd1306 import SSD1306

    oled = SSD1306()
    r = EyeRenderer()
    for name, op, dx, dy, brow in DEMO_STATES:
        print("显示状态:", name)
        oled.display(r.render(op, dx, dy, brow=brow))
        time.sleep(2.0)
    oled.clear()
    print("演示结束。若六种形态肉眼可区分，说明渲染正常。")


def run_live():
    """只用屏幕做动画，不接摄像头，用来单独调参数。"""
    from ssd1306 import SSD1306

    oled = SSD1306()
    r = EyeRenderer()
    blink = Blink()
    t = 0.0
    last = time.time()
    print("实时预览中，Ctrl+C 退出")
    try:
        while True:
            now = time.time()
            dt = now - last
            last = now
            t += dt
            dx = 0.55 * math.sin(t * 0.7)
            dy = 0.25 * math.sin(t * 0.43 + 1.1)
            b = blink.update(dt)
            op = 0.92 * (1.0 - b)
            oled.display(r.render(op, dx, dy))
    except KeyboardInterrupt:
        oled.clear()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="依次显示六种状态")
    args = ap.parse_args()
    if args.demo:
        run_demo()
    else:
        run_live()
