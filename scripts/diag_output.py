# -*- coding: utf-8 -*-
"""诊断：打印 yolov5 模型的真实输出结构，定位"有人却检出 0"的原因。"""

import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/jetson/yolov5")

W = "/home/jetson/yolov5/yolov5s.pt"
IMG = "/home/jetson/deskmate/output/vision_1210_172515/frame_0016.jpg"

print("=" * 60)
ckpt = torch.load(W, map_location="cpu")
print("ckpt 类型 :", type(ckpt))
if isinstance(ckpt, dict):
    print("ckpt 键   :", list(ckpt.keys())[:10])

model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
print("model 类型:", type(model).__name__)
if hasattr(model, "nc"):
    print("类别数 nc :", model.nc)
if hasattr(model, "names"):
    names = model.names
    print("前 3 类名 :", [names[i] for i in range(min(3, len(names)))] if not isinstance(names, dict) else list(names.items())[:3])
if hasattr(model, "stride"):
    print("stride    :", model.stride)

model = model.float().eval()

print("-" * 60)
img0 = cv2.imread(IMG)
print("读图      :", None if img0 is None else img0.shape)
if img0 is None:
    sys.exit("图片读不到，换成别的路径")

img = cv2.resize(img0, (416, 416))
img = img[:, :, ::-1].transpose(2, 0, 1)
img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
x = torch.from_numpy(img).unsqueeze(0)

with torch.no_grad():
    out = model(x)

print("out 类型  :", type(out))
if isinstance(out, (list, tuple)):
    print("out 长度  :", len(out))
    for i, o in enumerate(out):
        print("   项%d: %s %s" % (i, type(o).__name__, getattr(o, "shape", None)))
    out = out[0]
print("取出的形状:", getattr(out, "shape", None))

t = out
if t.dim() == 4:
    print(">>> 注意：输出是 4 维（可能是 3 个尺度分开），需要拼接")
    print("    形状:", t.shape)
elif t.dim() == 3:
    print(">>> 3 维输出，形状 (bs, N, 85?) =", t.shape)
    p = t[0]
    print("    前 5 行的前 8 个数：")
    print(p[:5, :8].numpy())
    if p.shape[1] >= 6:
        obj = p[:, 4]
        cls = p[:, 5:]
        sc, ci = cls.max(dim=1)
        total = obj * sc
        print("    obj 最大值 :", float(obj.max()))
        print("    cls 最大值 :", float(sc.max()))
        print("    综合最大分 :", float(total.max()), " 对应类别:", int(ci[total.argmax()]))
        top = total.topk(5)
        print("    top5 分数  :", [round(float(v), 3) for v in top.values])
        print("    top5 类别  :", [int(c) for c in top.indices])
print("=" * 60)
