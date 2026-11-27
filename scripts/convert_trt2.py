#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 yolov5s 转成 TensorRT（修正版）。

为什么不能直接用 scripts/convert_trt.py：

yolov5 v5.0 的 Detect.forward 里有这两行
    y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + self.grid[i]) * self.stride[i]
    y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * self.anchor_grid[i]
这是"原地切片赋值"。torch.jit.trace（torch2trt 内部用的）对这类就地操作
会静默丢弃，于是引擎只输出到 sigmoid 就结束了：
    - 形状还是 [1, 6300, 85]，看不出来
    - 但 xy 停在 0~1（正确应为 0~320），wh 也是原始比例
    - NMS 拿不到有效框，结果就是"画面里有人却稳定检出 0"
当时 convert_trt.py 报的"输出最大偏差 325"就是这个坐标尺度差（320 vs 1）。

修法：把这两行改成等价的 out-of-place 拼接
    out = torch.cat([xy, wh, s[..., 4:]], dim=4)
语义完全一致，但 trace 能正确记录。其余部分一个字没动。

用法：
    python3 scripts/convert_trt2.py                 # 320x320，FP16
    python3 scripts/convert_trt2.py --imgsz 256
"""

import argparse
import os
import sys
import time
import types

import torch
import torch.nn as nn

sys.path.insert(0, "/home/jetson/yolov5")

SRC = "/home/jetson/yolov5/yolov5s.pt"
OUT_DIR = "/home/jetson/deskmate/models"


def functional_detect_forward(self, x):
    """与 v5.0 原版等价，仅把两处原地切片赋值改成 cat 拼接。"""
    z = []
    for i in range(self.nl):
        fi = self.m[i](x[i])
        bs, _, ny, nx = fi.shape
        t = fi.view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        if self.grid[i].shape[2:4] != t.shape[2:4]:
            self.grid[i] = self._make_grid(nx, ny).to(t.device)

        s = t.sigmoid()
        xy = (s[..., 0:2] * 2.0 - 0.5 + self.grid[i]) * self.stride[i]
        wh = (s[..., 2:4] * 2.0) ** 2 * self.anchor_grid[i]
        z.append(torch.cat([xy, wh, s[..., 4:]], 4).view(bs, -1, self.no))

    return torch.cat(z, 1), x


class Wrapper(nn.Module):
    """只返回推理张量，丢掉训练分支。"""

    def __init__(self, m):
        super(Wrapper, self).__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()

    out_path = args.out or os.path.join(
        OUT_DIR, "yolov5s_trt_%d%s.pth" % (args.imgsz, "" if args.fp32 else "_fp16"))

    print("=" * 56)
    print("载入 %s（%d x %d）" % (SRC, args.imgsz, args.imgsz))

    ckpt = torch.load(SRC, map_location="cuda:0")
    model = ckpt["model"].float().cuda().eval()

    det = model.model[-1]
    det.forward = types.MethodType(functional_detect_forward, det)
    print("已替换 Detect.forward（原地赋值 -> cat 拼接）")

    wrapped = Wrapper(model).eval()

    x = torch.randn(1, 3, args.imgsz, args.imgsz).cuda()
    with torch.no_grad():
        y = wrapped(x)
    print("PyTorch 输出 %s  xy范围 [%.1f, %.1f]  wh范围 [%.1f, %.1f]"
          % (tuple(y.shape),
             float(y[..., 0:2].min()), float(y[..., 0:2].max()),
             float(y[..., 2:4].min()), float(y[..., 2:4].max())))

    from torch2trt import torch2trt

    print("[2/3] 转换中（约 5 分钟）...")
    t1 = time.time()
    model_trt = torch2trt(wrapped, [x], fp16_mode=not args.fp32,
                          max_workspace_size=1 << 26)
    print("      耗时 %.1f s" % (time.time() - t1))

    with torch.no_grad():
        a = wrapped(x).float()
        b = model_trt(x)
        b = b[0].float() if isinstance(b, (tuple, list)) else b.float()
    diff = float((a - b).abs().max())
    print("[3/3] 输出最大偏差 %.3f  （<0.5 判为一致；之前错误版本是 325）" % diff)

    ok_obj = int((a[..., 4] > 0.5).sum())
    tr_obj = int((b[..., 4] > 0.5).sum())
    print("      obj>0.5 的行数：PyTorch %d / TRT %d" % (ok_obj, tr_obj))

    torch.save(model_trt.state_dict(), out_path)
    print("已保存:", out_path)

    if diff > 0.5:
        print("\n[!] 偏差仍然过大，引擎不可用，不要接入主程序。")
        return

    # 真实图片端到端校验
    print("\n端到端校验（真实画面 + NMS）")
    import cv2
    from models.common import non_max_suppression
    from utils.datasets import letterbox as yolo_letterbox
    from utils.general import scale_coords

    frame = cv2.imread("/tmp/frame_person.jpg")
    if frame is None:
        print("      没有 /tmp/frame_person.jpg，跳过")
        return
    img = yolo_letterbox(frame, args.imgsz, stride=32, auto=False)[0]
    import numpy as np
    arr = np.ascontiguousarray(img.transpose((2, 0, 1))[::-1])
    timg = torch.from_numpy(arr).cuda().float() / 255.0
    timg = timg.unsqueeze(0)
    img = timg

    for name, net in (("PyTorch", wrapped), ("TensorRT", model_trt)):
        with torch.no_grad():
            raw = net(img)
        raw = raw[0] if isinstance(raw, (tuple, list)) else raw
        d = non_max_suppression(raw, 0.35, 0.45, classes=[0])[0]
        if d is None or len(d) == 0:
            print("      %-9s 检出 0 人" % name)
            continue
        d[:, :4] = scale_coords(img.shape[2:], d[:, :4], frame.shape).round()
        for row in d.tolist():
            print("      %-9s box=(%d,%d,%d,%d) score=%.3f"
                  % (name, row[0], row[1], row[2], row[3], row[4]))


if __name__ == "__main__":
    main()
