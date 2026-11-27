# -*- coding: utf-8 -*-
"""把 run_app 存下的合成图拼成 GIF，便于直观回看运行过程。

用法：
    python3 scripts/make_gif.py output/run_xxx
    python3 scripts/make_gif.py output/run_xxx --step 2 --width 400
"""

import argparse
import glob
import os

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="包含 shot_*.jpg 的目录")
    ap.add_argument("--step", type=int, default=2, help="每隔几张取一张")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--duration", type=int, default=180, help="每帧毫秒数")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.run_dir, "shot_*.jpg")))
    if not files:
        print("没找到 shot_*.jpg，检查目录:", args.run_dir)
        return

    files = files[::max(1, args.step)]
    first = Image.open(files[0])
    ratio = first.height / float(first.width)
    size = (args.width, int(args.width * ratio))

    frames = []
    for f in files:
        im = Image.open(f).convert("RGB").resize(size, Image.BILINEAR)
        # 缩小成 128 色，GIF 体积能小很多
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))

    out = args.out or os.path.join(args.run_dir, "demo.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=args.duration, loop=0, optimize=True)
    kb = os.path.getsize(out) / 1024.0
    print("已生成 %s（%d 帧，%.0f KB）" % (out, len(frames), kb))


if __name__ == "__main__":
    main()
