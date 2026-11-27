# -*- coding: utf-8 -*-
"""行为状态机：把检测结果归约为六种离散状态，并输出表现层目标值。

六个状态：SLEEP / WAKE / ACCOMPANY / CARE / SEEK / DOZE
三个目标值：睁眼度、瞳孔偏移(dx, dy)、灯光亮度

设计要点：
- 进入与退出用不同阈值构成滞回，避免边界处反复切换
- 各状态有独立的计时器，不共用一个计数器（否则"离开 5 s 又返回"会误判）
- 输出的是"目标值"，不是最终值；最终值由渲染层用一阶惯性逼近
"""

import math

DEFAULTS = {
    # 高度判据（旧）。人凑近时框变高，但低头写作业时框也会变矮，
    # 两者互相干扰；且摄像头装得低时框高常年贴上限，没有变化空间。
    "care_ratio": 0.55,
    # 面积判据（新，优先）。低头时宽度不变、高度略降，面积变化小；
    # 凑近时宽高同增，面积明显变大。用面积能把两种动作区分开。
    "care_area": 0.55,
    "care_hold": 3.0,
    "care_release": 2.0,
    "wake_hold": 2.0,
    "seek_hold": 8.0,
    "doze_hold": 10.0,
}

# 状态 -> (睁眼度, 灯光)
# 灯光只保留开/关两态，且跟着"正式识别结果"走，不跟着"有没有热源"走：
#   亮：ACCOMPANY / CARE（已确认在陪伴、已确认在担心）
#   灭：SLEEP / DOZE（人已确认离开）
#   保持上一态：SEEK（还在找，别急着灭灯）；WAKE（刚看到人，先确认再开）
# 这样灯不会因为人短暂离开、或刚入画就闪一下，观感更"像有判断"。
ST_TARGET = {
    "SLEEP": (0.00, 0.00),
    "WAKE": (0.45, 0.00),
    "ACCOMPANY": (0.92, 1.00),
    "CARE": (0.70, 1.00),
    "SEEK": (0.88, 1.00),
    "DOZE": (0.28, 0.00),
}

CN_NAME = {
    "SLEEP": "睡眠", "WAKE": "醒来", "ACCOMPANY": "陪伴",
    "CARE": "担心", "SEEK": "寻找", "DOZE": "打盹",
}


class BehaviorStateMachine(object):
    def __init__(self, cfg=None, t0=0.0):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.state = "SLEEP"
        self.prev_state = None
        self.t_state = t0      # 进入当前状态的时刻
        self.t_close = t0      # 最近一次"不靠近"的时刻
        self.t_far = t0        # 最近一次"靠近"的时刻
        self.t_anim = 0.0      # 动画相位，用于呼吸与游移

    def update(self, has_person, h_rel, tgt_dx, tgt_dy, dt, now, area_rel=None):
        """推进一个时间步。

        has_person : 画面中是否有人
        h_rel      : 人体框高度 / 画面高度（旧判据，仅作兜底）
        area_rel   : 人体框面积 / 画面面积（新判据，优先使用）
        tgt_dx/dy  : 由人体位置换算的视线目标（-1~1）
        dt         : 距上一帧的秒数
        now        : 当前时间戳
        返回 (state, openness, dx, dy, brightness)
        """
        c = self.cfg
        self.t_anim += dt

        # 用哪个判据：给了面积就用面积（更稳），否则退回高度
        if area_rel is None:
            closeness = h_rel
            close_limit = c["care_ratio"]
        else:
            closeness = area_rel
            close_limit = c["care_area"]

        # ---------------- 状态迁移 ----------------
        if self.state == "SLEEP":
            if has_person:
                self._go("WAKE", now)
        elif self.state == "WAKE":
            if not has_person:
                self._go("SEEK", now)
            elif now - self.t_state >= c["wake_hold"]:
                self._go("ACCOMPANY", now)
        elif self.state == "ACCOMPANY":
            if not has_person:
                self._go("SEEK", now)
            elif closeness > close_limit:
                if now - self.t_close >= c["care_hold"]:
                    self._go("CARE", now)
            else:
                self.t_close = now
        elif self.state == "CARE":
            if not has_person:
                self._go("SEEK", now)
            elif closeness < close_limit:
                if now - self.t_far >= c["care_release"]:
                    self._go("ACCOMPANY", now)
            else:
                self.t_far = now
        elif self.state == "SEEK":
            if has_person:
                self._go("ACCOMPANY", now)
            elif now - self.t_state >= c["seek_hold"]:
                self._go("DOZE", now)
        elif self.state == "DOZE":
            if has_person:
                self._go("WAKE", now)
            elif now - self.t_state >= c["doze_hold"]:
                self._go("SLEEP", now)

        # ---------------- 目标值 ----------------
        base_open, base_bright = ST_TARGET[self.state]
        dx, dy = tgt_dx, tgt_dy

        if self.state == "ACCOMPANY":
            # 灯光不再呼吸；只保留视线的低频游移，让眼睛看起来"活着"
            dx += 0.10 * math.sin(self.t_anim * 0.7)

            dy += 0.06 * math.sin(self.t_anim * 0.43 + 1.1)
        elif self.state == "CARE":
            dx = -0.62 + 0.12 * math.sin(self.t_anim * 0.9)           # 视线回避
            dy = -0.15
        elif self.state == "SEEK":
            dx = 0.95 * math.sin(self.t_anim * 4.0)                   # 快速扫视
            dy = 0.05 * math.sin(self.t_anim * 3.1)
        elif self.state in ("SLEEP", "DOZE"):
            dx, dy = 0.0, -0.4

        # 目标值限幅
        dx = max(-1.0, min(1.0, dx))
        dy = max(-1.0, min(1.0, dy))
        return self.state, base_open, dx, dy, base_bright

    def _go(self, new_state, now):
        self.prev_state = self.state
        self.state = new_state
        self.t_state = now
        # 进入 CARE 时重置两个计时器，避免沿用旧时间戳
        if new_state in ("CARE", "ACCOMPANY"):
            self.t_close = now
            self.t_far = now

    @property
    def cn(self):
        return CN_NAME.get(self.state, self.state)

    def reset(self, now):
        self.state = "SLEEP"
        self.t_state = self.t_close = self.t_far = now
