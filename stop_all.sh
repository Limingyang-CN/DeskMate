#!/bin/bash
# ============================================================
#  DeskMate 一键停止
#  关闭工作台与家长端，并把灯带、蜂鸣器归零。
#  不动 ledpwm / nvargus-daemon 两个系统守护进程（它们开机就有）。
# ============================================================
set -u

say() { printf '%s\n' "$*"; }

say "停止工作台 ..."
pkill -TERM -f 'tk_desk[.]py' 2>/dev/null
sleep 2

say "停止家长端网关 ..."
pkill -TERM -f 'parent_hub[.]py' 2>/dev/null
sleep 1

# 灯带归零，别留一盏亮着的灯
echo "0" > /dev/shm/led_duty 2>/dev/null

# 蜂鸣器静音
if [ -f /sys/class/gpio/gpio194/value ]; then
    echo "0" > /sys/class/gpio/gpio194/value 2>/dev/null
fi

say "已停止。"
