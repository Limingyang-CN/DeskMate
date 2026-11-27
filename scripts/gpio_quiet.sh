#!/bin/bash
# ============================================================
#  上电静音：把蜂鸣器引脚（GPIO 194 / Pin 15）驱动为低电平
#
#  为什么需要它：
#  这块有源蜂鸣器模块是高电平触发，但引脚在系统起来之前是悬空的（input），
#  模块输入端的偏置会把它拉高，于是从上电到程序启动的这十几秒里一直在响。
#  开机时最吵，也最容易让人以为板子坏了。
#
#  这个脚本由 buzzer-quiet.service 在开机时调用，越早越好地把它拉低。
#  与主程序里的 Buzzer 类不冲突：那边写的也是同样的 out / 0。
# ============================================================
set -u

GPIO=194
BASE=/sys/class/gpio
DIR="$BASE/gpio$GPIO"

# 1) 需要时导出该引脚。已经导出就跳过（主程序可能先导出过）
if [ ! -d "$DIR" ]; then
    echo "$GPIO" > "$BASE/export" 2>/dev/null
fi

# 2) 等 udev 把属主改成 root:gpio 并且可写。
#    开机阶段这里有几百毫秒的窗口，此时写入会 Permission denied —— 必须等。
for i in $(seq 1 60); do
    [ -w "$DIR/direction" ] && break
    sleep 0.05
done

# 3) 设为输出并拉低
echo out > "$DIR/direction" 2>/dev/null
echo 0   > "$DIR/value"     2>/dev/null

# 4) 回读确认，日志里能看出到底成没成
V=$(cat "$DIR/value" 2>/dev/null)
if [ "$V" = "0" ]; then
    echo "蜂鸣器已静音（GPIO$GPIO = 0）"
    exit 0
fi
echo "蜂鸣器静音失败（GPIO$GPIO 当前值：${V:-读不到}）" >&2
exit 1
