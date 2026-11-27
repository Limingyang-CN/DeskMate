#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测两路画面的重叠宽度。

用相位相关（phaseCorrelate）求整体水平位移，比 ORB 匹配稳、快。
得到的位移 d 就是「同一物体在右图比左图偏移多少像素」，
拼接时右图应从 x = W + d 处开始贴，重影才会消失。
"""
import sys

sys.path.insert(0, "/home/jetson/deskmate/src")

import cv2
import numpy as np

from camera import Camera

W, H = 640, 360

c0 = Camera("csi0", W, H)
c1 = Camera("csi1", W, H)
for _ in range(25):
    c0.read()
    c1.read()

pairs = []
for _ in range(5):
    L = c0.read()
    R = c1.read()
    if L is not None and R is not None:
        pairs.append((L, R))

if not pairs:
    print("取帧失败")
    raise SystemExit(1)

shifts = []
for L, R in pairs:
    gl = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(gl, gr, win)
    shifts.append((sx, sy, resp))
    print("  位移 dx=%8.2f  dy=%6.2f  置信度=%.3f" % (sx, sy, resp))

dx = float(np.median([s[0] for s in shifts]))
dy = float(np.median([s[1] for s in shifts]))

print("")
print("画面 %dx%d" % (W, H))
print("中位水平位移 dx = %.1f px（负值表示右图内容整体偏左）" % dx)
print("中位垂直位移 dy = %.1f px" % dy)
print("")

need = W + dx
print("消除重影：右图应从 x = %.0f 处开始贴" % need)
print("拼接后总宽 = %.0f px（单图 %d，净增 %.0f px = %.0f%%）"
      % (need + W, W, W + dx, (W + dx) * 100.0 / W))
print("")

if dx > -60:
    print("判断：两路几乎完全重叠，拼接无法扩大视野。")
    print("      需要把两个镜头掰开夹角（左右各偏 20-30°）才能真正变广。")
elif dx > -300:
    print("判断：有部分重叠，可裁掉 %.0f px 后拼接。" % need)
else:
    print("判断：重叠很少，可以拼成宽画幅。")

c0.release()
c1.release()
