# -*- coding: utf-8 -*-
"""验证 TensorRT 模型的检测结果是否与 PyTorch 一致。"""

import sys

import cv2
import numpy as np
import torch
from torch2trt import TRTModule

sys.path.insert(0, "/home/jetson/yolov5")

from models.common import non_max_suppression  # noqa: E402
from utils.datasets import letterbox              # noqa: E402
from utils.general import scale_coords            # noqa: E402

W = "/home/jetson/yolov5/yolov5s.pt"
TRT_W = "/home/jetson/deskmate/models/yolov5s_trt.pth"
IMG = 320
IMAGES = [
    "/home/jetson/deskmate/output/vision_1210_174306/frame_0020.jpg",
    "/home/jetson/nvcamtest_9588_s00_00000.jpg",
]


def prep(path):
    im0 = cv2.imread(path)
    if im0 is None:
        return None, None
    img = letterbox(im0, IMG, stride=32, auto=False)[0]
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    t = torch.from_numpy(img).cuda().float() / 255.0
    return im0, t.unsqueeze(0)


def infer(model, x, im0, tag):
    with torch.no_grad():
        out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    det = non_max_suppression(out.float(), 0.35, 0.45, classes=[0])[0]
    if det is None or len(det) == 0:
        print("   %-8s -> 0 个框" % tag)
        return
    det[:, :4] = scale_coords(x.shape[2:], det[:, :4], im0.shape).round()
    print("   %-8s -> %d 个框" % (tag, len(det)))
    for row in det.tolist()[:3]:
        print("       box=(%.0f,%.0f,%.0f,%.0f) score=%.3f"
              % (row[0], row[1], row[2], row[3], row[4]))


print("[1/3] 加载 PyTorch 模型 ...")
ckpt = torch.load(W, map_location="cuda:0")
pt_model = ckpt["model"].float().cuda().eval()


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super(Wrapper, self).__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


pt_model = Wrapper(pt_model).eval()

print("[2/3] 加载 TensorRT 模型 ...")
trt_model = TRTModule()
trt_model.load_state_dict(torch.load(TRT_W))

print("[3/3] 对比检测结果")
for p in IMAGES:
    im0, x = prep(p)
    if im0 is None:
        continue
    print("-" * 52)
    print("图:", p.split("/")[-1], im0.shape)
    infer(pt_model, x, im0, "PyTorch")
    infer(trt_model, x, im0, "TensorRT")
