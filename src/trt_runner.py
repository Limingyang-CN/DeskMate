# -*- coding: utf-8 -*-
"""纯 TensorRT 推理：不导入 torch，只用 tensorrt + pycuda + numpy + cv2。

为什么另起一个模块：

用 torch2trt 加载引擎时，进程里仍然要 `import torch`，而 Jetson 上
torch 运行时 + CUDA 上下文本身就要 2.6 GB —— 实测 PyTorch 后端峰值 2745 MB，
torch2trt 后端 2873 MB，等于"转成 TensorRT 省内存"这句话不成立。

    torch2trt 加载 ：速度 2 倍，内存不变
    本模块加载     ：速度 2 倍，内存降到三五百兆

原因是这里只反序列化 18.5 MB 的引擎文件，没有 torch、没有 CUDA 上下文以外的开销。
代价是前后处理要自己用 numpy 写一遍（letterbox / 解码 / NMS），
所以必须和 vision.py 的结果逐项比对过才能用。

用法：
    from trt_runner import PersonDetectorTRT
    d = PersonDetectorTRT("/path/yolov5s_320_fp16.engine", imgsz=320)
    dets = d.detect(frame_bgr)     # 接口与 PersonDetector.detect 一致
"""

import numpy as np

try:
    import pycuda.autoinit                     # noqa: F401  建立 CUDA 上下文
    import pycuda.driver as cuda
except ImportError as e:                        # pragma: no cover
    raise ImportError("需要 pycuda：%s" % e)

import tensorrt as trt
import cv2


class _NMS(object):
    """单类别 NMS，与 yolov5 的 non_max_suppression 同义。"""

    @staticmethod
    def iou(box, boxes):
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_a = (box[2] - box[0]) * (box[3] - box[1])
        area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return inter / np.maximum(area_a + area_b - inter, 1e-9)

    @classmethod
    def run(cls, boxes, scores, thr):
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            ov = cls.iou(boxes[i], boxes[rest])
            order = rest[ov <= thr]
        return np.array(keep, dtype=np.int64)


class PersonDetectorTRT(object):
    def __init__(self, engine_path, imgsz=320, conf=0.35, iou=0.45, verbose=True):
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

        logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f:
            data = f.read()
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(data)
        if self.engine is None:
            raise RuntimeError("引擎反序列化失败：%s" % engine_path)
        self.context = self.engine.create_execution_context()

        self.in_idx = self.out_idx = None
        self.in_shape = self.out_shape = None
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            if self.engine.binding_is_input(i):
                self.in_idx, self.in_shape = i, shape
            else:
                self.out_idx, self.out_shape = i, shape
        if self.in_idx is None or self.out_idx is None:
            raise RuntimeError("引擎缺少输入或输出绑定")

        self.h_in = np.zeros(self.in_shape, np.float32)
        self.h_out = np.zeros(self.out_shape, np.float32)
        self.d_in = cuda.mem_alloc(self.h_in.nbytes)
        self.d_out = cuda.mem_alloc(self.h_out.nbytes)
        self.bindings = [None] * self.engine.num_bindings
        self.bindings[self.in_idx] = int(self.d_in)
        self.bindings[self.out_idx] = int(self.d_out)
        self.stream = cuda.Stream()

        # stride 固定 32（yolov5 的 P3/P4/P5）
        self.stride = 32
        if verbose:
            print("TensorRT 引擎就绪：%s  输入 %s  输出 %s"
                  % (engine_path.split("/")[-1], self.in_shape, self.out_shape))

    # ---------- 预处理 ----------
    def _letterbox(self, img):
        """照抄 yolov5 letterbox(auto=False)：等比缩放 + 居中灰边。"""
        h0, w0 = img.shape[:2]
        r = min(self.imgsz / float(h0), self.imgsz / float(w0))
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        dw = (self.imgsz - nw) / 2.0
        dh = (self.imgsz - nh) / 2.0
        if (nw, nh) != (w0, h0):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, (left, top)

    # ---------- 主流程 ----------
    def detect(self, frame):
        """返回 [{'box': (x1,y1,x2,y2), 'score': float, 'h_rel': float}]"""
        h0, w0 = frame.shape[:2]
        img, gain, pad = self._letterbox(frame)

        x = img.transpose(2, 0, 1)[::-1]                   # BGR->RGB, HWC->CHW
        x = np.ascontiguousarray(x, dtype=np.float32) / 255.0
        np.copyto(self.h_in, x[None])

        cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
        self.stream.synchronize()

        p = self.h_out.reshape(-1, self.h_out.shape[-1])    # (6300, 85)

        # obj * 类别分（只取 person 这一类，索引 5）
        score = p[:, 4] * p[:, 5]
        m = score > self.conf
        if not np.any(m):
            return []
        p = p[m]
        score = score[m]

        # xywh -> xyxy（此时坐标是 320 尺度）
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2.0, cy - h / 2.0,
                          cx + w / 2.0, cy + h / 2.0], axis=1)

        keep = _NMS.run(boxes, score, self.iou)
        if keep.size == 0:
            return []
        boxes = boxes[keep]
        score = score[keep]

        # 还原到原图：先减 padding，再除以缩放比
        boxes[:, [0, 2]] -= pad[0]
        boxes[:, [1, 3]] -= pad[1]
        boxes /= gain

        out = []
        for b, s in zip(boxes, score):
            x1 = int(round(max(0.0, min(w0 - 1.0, b[0]))))
            y1 = int(round(max(0.0, min(h0 - 1.0, b[1]))))
            x2 = int(round(max(0.0, min(w0 - 1.0, b[2]))))
            y2 = int(round(max(0.0, min(h0 - 1.0, b[3]))))
            out.append({"box": (x1, y1, x2, y2),
                        "score": float(s),
                        "h_rel": float((y2 - y1) / float(h0))})
        return out

    def close(self):
        try:
            self.stream.synchronize()
        except Exception:
            pass


if __name__ == "__main__":
    import sys
    import time

    path = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/jetson/deskmate/models/yolov5s_320_fp16.engine"
    img = cv2.imread("/tmp/frame_person.jpg")
    if img is None:
        raise SystemExit("没有 /tmp/frame_person.jpg")

    d = PersonDetectorTRT(path, imgsz=320)
    d.detect(img)
    t0 = time.time()
    for _ in range(20):
        dets = d.detect(img)
    ms = (time.time() - t0) / 20 * 1000
    print("纯 TRT: %.1f ms/帧 (%.1f FPS)  检出 %d 人" % (ms, 1000 / ms, len(dets)))
    for x in dets:
        print("  box=%s score=%.3f h_rel=%.3f" % (x["box"], x["score"], x["h_rel"]))
