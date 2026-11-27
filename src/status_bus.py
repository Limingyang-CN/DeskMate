# -*- coding: utf-8 -*-
"""状态总线：工作台写、家长端读。

为什么走文件而不是进程间共享内存 / socket：

工作台是 tkinter 主线程 + 检测子进程，已经够复杂了；家长端要能独立启停，
甚至在工作台没开的时候也能给"离线"状态。用一个 /dev/shm 下的小 JSON 做解耦，
两边完全没有启动顺序依赖，坏了一边也不影响另一边。

/dev/shm 是 tmpfs（内存盘），读写不落盘、不磨损 SD 卡，断电即清 —— 正好。
写入用 tmp + rename 的原子替换，读方永远读不到写了一半的文件。

放在 /dev/shm 也顺带满足隐私要求：状态不落地、不留历史。
"""

import json
import os
import time

PATH = "/dev/shm/deskmate_status.json"
TMP = PATH + ".tmp"


def write(d):
    """原子写入一份状态快照。"""
    d = dict(d)
    d.setdefault("ts", time.time())
    try:
        with open(TMP, "w") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(TMP, PATH)
        return True
    except Exception:
        return False


def read(max_age=8.0):
    """读最新快照。超过 max_age 秒没更新就判定为离线。"""
    try:
        with open(PATH) as f:
            d = json.load(f)
    except Exception:
        return {"online": False, "ts": 0, "state_cn": "未启动"}
    if time.time() - d.get("ts", 0) > max_age:
        d["online"] = False
    return d
