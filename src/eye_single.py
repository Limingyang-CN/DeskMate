# -*- coding: utf-8 -*-
"""单眼渲染器：一只眼睛铺满整块 128x64 OLED。

原来一对眼睛挤在一块屏里，单眼只有 38 px 宽；拆成两块屏后单眼 86 px 宽，
面积大约 4.6 倍，瞳孔、高光、眉毛都看得清。

沿用 eye.py 的造型规则（婴儿图式），只把几何参数放大：

1. 虹膜横向几乎占满眼宽，四周不留白 —— 留白会被读成"靶心"
2. 虹膜顶部贴住上眼睑，下方留白多 —— 像被眼皮包着
3. 双高光（一大一小）—— 水润感的关键
4. 杏仁形眼廓（有眼角）—— 虹膜偏移时露的白是三角形，不是月牙
5. 眉毛跟随眼顶下移

左右两块屏分别传 side="L" / side="R"，只影响"担心"时八字眉的倾斜方向：
内端高、外端低，两只眼睛的眉毛才会像同一张脸。

单色屏没有灰度，"睁眼程度"靠上眼睑高度表达。
"""

import math

from PIL import Image, ImageDraw

W, H = 128, 64

# ---- 几何（比 eye.py 的双眼版放大一倍左右）----
CX = 64.0
CY = 36.0
EYE_W = 86.0        # 眼宽
EYE_UP = 24.0       # 上眼睑弧高（全睁）
EYE_DN = 17.0       # 下眼睑弧高（全睁）
IRIS_K = 0.84       # 虹膜相对眼廓的缩放比


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _shape(cx, cy, up, dn, half):
    """杏仁形轮廓：上下两弧交于左右两个尖角。"""
    N = 40
    pts = []
    for i in range(N + 1):
        th = math.pi * i / N
        pts.append((cx - half * math.cos(th), cy - up * math.sin(th)))
    for i in range(N + 1):
        th = math.pi * i / N
        pts.append((cx + half * math.cos(th), cy + dn * math.sin(th)))
    return pts


def _lid(openness):
    up = max(2.0, EYE_UP * openness)
    dn = max(2.5, EYE_DN * (0.58 + 0.42 * openness))
    return up, dn


class SingleEyeRenderer(object):
    def __init__(self, side="L", cx=CX, cy=CY):
        self.side = side
        self.cx = cx
        self.cy = cy

    def render(self, openness=0.9, dx=0.0, dy=0.0, highlight=True, brow="auto"):
        openness = _clamp(float(openness), 0.0, 1.0)
        img = Image.new("1", (W, H), 0)
        d = ImageDraw.Draw(img)

        if brow == "auto":
            brow = "normal" if openness > 0.55 else "sleepy"

        if openness < 0.07:
            self._closed(d)
            return img

        up, dn = _lid(openness)
        self._eye(d, up, dn, dx, dy, highlight)
        self._brow(d, brow, self.cy - up)
        return img

    # ---------- 部件 ----------
    def _eye(self, d, up, dn, dx, dy, highlight):
        half = EYE_W / 2.0
        cx, cy = self.cx, self.cy
        d.polygon(_shape(cx, cy, up, dn, half), fill=1)

        iw = half * IRIS_K
        iup = up * IRIS_K
        idn = dn * IRIS_K

        iy = cy - up + 2.5 + iup

        travel_x = max(0.0, half - iw) * 0.72
        slack_y = max(0.0, cy + dn - (iy + idn))
        ix = cx + dx * travel_x
        iy = iy + dy * slack_y * 0.7

        d.polygon(_shape(ix, iy, iup, idn, iw), fill=0)

        if highlight and (up + dn) > 12.0:
            m = min(iw, (iup + idn) / 2.0)
            r1 = max(2.2, m * 0.22)
            hx1 = ix - iw * 0.40 + dx * 3.4
            hy1 = iy - iup * 0.45 + dy * 2.2
            d.ellipse([hx1 - r1, hy1 - r1, hx1 + r1, hy1 + r1], fill=1)
            r2 = max(1.2, m * 0.10)
            hx2 = ix + iw * 0.34 + dx * 3.4
            hy2 = iy + idn * 0.45 + dy * 2.2
            d.ellipse([hx2 - r2, hy2 - r2, hx2 + r2, hy2 + r2], fill=1)

    def _closed(self, d):
        """闭眼：上下眼睑各一条弧，中间留暗缝。"""
        cx, cy = self.cx, self.cy
        d.arc([cx - 32, cy - 12, cx + 32, cy + 9], 192, 348, fill=1, width=3)
        d.arc([cx - 30, cy - 2, cx + 30, cy + 17], 192, 348, fill=1, width=3)

    def _brow(self, d, kind, eye_top):
        if kind == "none":
            return
        cx = self.cx
        y = max(1.0, eye_top - 10.0)
        bw = EYE_W * 0.30           # 半宽
        if kind == "worry":
            # 八字眉：内端高、外端低。左眼内侧在右边，右眼内侧在左边。
            s = 1.0 if self.side == "L" else -1.0
            d.line([cx - s * bw, y + 7, cx + s * bw * 0.55, y],
                   fill=1, width=3)
        elif kind == "sleepy":
            d.line([cx - bw, y + 6, cx + bw, y + 6], fill=1, width=3)
        else:
            d.arc([cx - bw, y, cx + bw, y + 10], 208, 332, fill=1, width=3)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from ssd1306 import SSD1306

    r = SingleEyeRenderer("L")
    for name, op, dx, dy, brow in [("SLEEP", 0.0, 0, 0, "none"),
                                   ("ACCOMPANY", 0.92, 0.3, 0.05, "normal"),
                                   ("CARE", 0.70, -0.5, -0.45, "worry"),
                                   ("DOZE", 0.28, 0.1, -0.5, "sleepy")]:
        print(name)
        try:
            SSD1306(bus_id=1).display(r.render(op, dx, dy, brow=brow))
        except Exception as e:
            print("  (无屏幕: %s)" % e)
        r.render(op, dx, dy, brow=brow).show()
