# -*- coding: utf-8 -*-
"""把 yolov5s 转成 TensorRT，并测速对比。

torch2trt 直接在 Python 内转换，省掉 ONNX 中转与 trtexec 编译。
yolov5 v5.0 的模型在 eval 模式下返回 tuple，需要包一层只输出推理张量。
"""

import os
import sys
import time

import torch
import torch.nn as nn
import torch2trt

sys.path.insert(0, "/home/jetson/yolov5")

W = "/home/jetson/yolov5/yolov5s.pt"
OUT = "/home/jetson/deskmate/models/yolov5s_trt.pth"
IMG = 320


class Wrapper(nn.Module):
    """只返回推理张量，丢掉训练分支的输出。"""

    def __init__(self, m):
        super(Wrapper, self).__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


print("=" * 56)
ckpt = torch.load(W, map_location="cuda:0")
model = ckpt["model"].float().cuda().eval()
wrapped = Wrapper(model).eval()

x = torch.randn(1, 3, IMG, IMG).cuda()

# 先测原始 PyTorch 速度
print("[1/3] 测 PyTorch 基线 ...")
with torch.no_grad():
    for _ in range(2):
        wrapped(x)
    torch.cuda.synchronize()
    t0 = time.time()
    N = 10
    for _ in range(N):
        wrapped(x)
    torch.cuda.synchronize()
    pt_ms = (time.time() - t0) / N * 1000
print("      PyTorch: %.1f ms/帧  (%.1f FPS)" % (pt_ms, 1000.0 / pt_ms))

print("[2/3] 转 TensorRT（约 2~5 分钟）...")
t1 = time.time()
model_trt = torch2trt.torch2trt(wrapped, [x], fp16_mode=True, max_workspace_size=1 << 26)
print("      转换耗时 %.1f s" % (time.time() - t1))

x2 = torch.randn(1, 3, IMG, IMG).cuda()
with torch.no_grad():
    for _ in range(2):
        model_trt(x2)
    torch.cuda.synchronize()
    t2 = time.time()
    for _ in range(N):
        model_trt(x2)
    torch.cuda.synchronize()
    trt_ms = (time.time() - t2) / N * 1000
print("[3/3] TensorRT: %.1f ms/帧  (%.1f FPS)" % (trt_ms, 1000.0 / trt_ms))
print("      提速 %.2f 倍" % (pt_ms / trt_ms))

torch.save(model_trt.state_dict(), OUT)
print("已保存:", OUT)

# 校验两者输出是否接近
with torch.no_grad():
    a = wrapped(x2)
    b = model_trt(x2)
    if isinstance(b, (tuple, list)):
        b = b[0]
    diff = float((a.float() - b.float()).abs().max())
print("输出最大偏差: %.5f（越小越好，<0.5 视为一致）" % diff)
