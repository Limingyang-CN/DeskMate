# -*- coding: utf-8 -*-
"""视觉识别演示：抓若干帧，画框后存盘，并在终端打印每帧检测结果。

用法：
    python3 scripts/run_vision_demo.py                    # 默认 CSI0，跑 30 帧
    python3 scripts/run_vision_demo.py --frames 60        # 跑 60 帧
    python3 scripts/run_vision_demo.py --camera usb0      # 换 USB 摄像头
    python3 scripts/run_vision_demo.py --imgsz 640        # 换分辨率（更准但更慢）

输出目录：output/vision_<时间戳>/
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2  # noqa: E402

import config  # noqa: E402
from camera import Camera  # noqa: E402
from vision import PersonDetector, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=config.CAMERA, help="csi0 / csi1 / usb0")
    ap.add_argument("--frames", type=int, default=30, help="总共处理多少帧")
    ap.add_argument("--every", type=int, default=10, help="每隔多少帧保存一张图")
    ap.add_argument("--imgsz", type=int, default=config.IMG_SIZE)
    ap.add_argument("--conf", type=float, default=config.CONF_THRES)
    ap.add_argument("--out", default=None)
    ap.add_argument("--grid", action="store_true", help="把保存的帧拼成一张对比图")
    args = ap.parse_args()

    tag = time.strftime("%m%d_%H%M%S")
    out_dir = args.out or os.path.join(config.OUTPUT, "vision_" + tag)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    print("=" * 56)
    print("DeskMate 视觉识别演示")
    print("  摄像头 : %s" % args.camera)
    print("  分辨率 : %d" % args.imgsz)
    print("  输出到 : %s" % out_dir)
    print("=" * 56)

    print("[1/3] 加载 YOLOv5 模型（首次约 10~20 秒）...")
    t0 = time.time()
    det = PersonDetector(weights=config.WEIGHTS, imgsz=args.imgsz, conf=args.conf)
    print("      加载完成，耗时 %.1f s" % (time.time() - t0))

    print("[2/3] 打开摄像头 ...")
    cam = Camera(args.camera)
    print("      已打开")

    print("[3/3] 开始检测（共 %d 帧）" % args.frames)
    print("-" * 56)

    saved = 0
    n_person_total = 0
    t_start = time.time()
    i = 0
    try:
        while i < args.frames:
            frame = cam.read()
            if frame is None:
                print("  取帧失败，跳过")
                continue
            i += 1

            t1 = time.time()
            dets = det.detect(frame)
            infer_ms = (time.time() - t1) * 1000.0

            n_person_total += len(dets)
            print("  帧 %3d | 检出 %d 人 | 推理 %6.1f ms | %s"
                  % (i, len(dets),
                     infer_ms,
                     ", ".join("%.2f(%.2f)" % (d["score"], d["h_rel"]) for d in dets)))

            if i % args.every == 0 or i == args.frames:
                elapsed = time.time() - t_start
                fps = i / elapsed if elapsed > 0 else 0.0
                vis = draw(frame.copy(), dets, fps=fps)
                path = os.path.join(out_dir, "frame_%04d.jpg" % i)
                cv2.imwrite(path, vis)
                saved += 1

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cam.release()

    total = time.time() - t_start
    print("-" * 56)
    print("完成：处理 %d 帧，用时 %.1f s，平均 %.2f FPS" % (i, total, i / total if total else 0))
    print("      保存 %d 张标注图到 %s" % (saved, out_dir))
    if n_person_total == 0:
        print("      注意：全程未检出人体。请确认镜头前有人，或调低 --conf 到 0.25 再试。")

    if args.grid and saved > 0:
        try:
            import glob
            from PIL import Image
            files = sorted(glob.glob(os.path.join(out_dir, "frame_*.jpg")))[-4:]
            if files:
                tiles = [Image.open(f) for f in files]
                tw = 480
                th = int(tiles[0].height * tw / float(tiles[0].width))
                tiles = [im.resize((tw, th)) for im in tiles]
                cols = 2 if len(tiles) > 1 else 1
                rows = (len(tiles) + cols - 1) // cols
                sheet = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
                for k, im in enumerate(tiles):
                    sheet.paste(im, ((k % cols) * tw, (k // cols) * th))
                gp = os.path.join(out_dir, "grid.jpg")
                sheet.save(gp, quality=88)
                print("      拼图已生成：%s" % gp)
        except Exception as exc:
            print("      拼图失败：%s" % exc)


if __name__ == "__main__":
    main()
