#!/bin/bash
# ============================================================
#  DeskMate 一键启动
#  启动顺序：灯带守护 → 摄像头守护 → 工作台（HDMI 全屏）→ 家长端网关
#  用法：bash ~/deskmate/start_all.sh      或双击桌面图标
# ============================================================
set -u

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1

LOG=/tmp/deskmate
mkdir -p "$LOG"

IMGSZ=320          # 必须与 models/yolov5s_<IMGSZ>_fp16.engine 一致
PORT=8080

say() { printf '%s\n' "$*"; }
sep() { printf '%s\n' "------------------------------------------------------------"; }

sep
say " DeskMate 一键启动"
sep

# ---------- 1. 清掉旧实例 ----------
say "[1/5] 清理旧进程"
pkill -TERM -f 'tk_desk[.]py'   2>/dev/null
pkill -TERM -f 'parent_hub[.]py' 2>/dev/null
sleep 2
say "      完成"

# ---------- 2. 灯带守护进程 ----------
say "[2/5] 灯带守护进程"
if ! systemctl is-active --quiet ledpwm; then
    sudo systemctl start ledpwm 2>/dev/null
    sleep 1
fi
if systemctl is-active --quiet ledpwm; then
    say "      ledpwm 运行中"
else
    say "      [!] ledpwm 未运行，灯带不可用（其余功能正常）"
fi

# ---------- 3. 摄像头守护进程 ----------
say "[3/5] 摄像头守护进程"
if ! systemctl is-active --quiet nvargus-daemon; then
    sudo systemctl start nvargus-daemon 2>/dev/null
    sleep 3
fi
if [ -e /dev/video0 ]; then
    say "      /dev/video0 就绪"
else
    say "      [!] 没找到 /dev/video0，工作台会以无画面模式启动"
    say "          多半是 CSI 排线松了，断电重插后再试"
fi

# ---------- 4. 家长端网关（先起，能立刻给出离线状态） ----------
say "[4/5] 家长端网关"
(setsid python3 -u scripts/parent_hub.py --port "$PORT" \
    > "$LOG/hub.log" 2>&1 < /dev/null &)
sleep 2
if pgrep -f 'parent_hub[.]py' > /dev/null; then
    say "      已启动，端口 $PORT"
else
    say "      [!] 启动失败，见 $LOG/hub.log"
fi

# ---------- 5. 工作台 ----------
say "[5/5] 工作台（模型加载约 6 秒，窗口稍后出现）"
export DISPLAY=:0
(setsid env DISPLAY=:0 python3 -u scripts/tk_desk.py --imgsz "$IMGSZ" \
    > "$LOG/desk.log" 2>&1 < /dev/null &)

say "      等待就绪 ..."
READY=0
for i in $(seq 1 45); do
    if [ -f /dev/shm/deskmate_status.json ]; then
        if grep -q '"online": true' /dev/shm/deskmate_status.json 2>/dev/null; then
            READY=1
            break
        fi
    fi
    sleep 1
done

# ---------- 汇总 ----------
# 不能用 hostname -I 的第一个地址：板子上装了 docker，docker0 的 172.17.0.1
# 会排在 wlan0 前面，手机根本连不上。取默认路由的源地址才是真正可达的那个。
IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1); exit}}')
[ -z "${IP:-}" ] && IP=$(hostname -I | tr ' ' '\n' | grep -v '^172\.17\.' | head -1)
sep
if [ "$READY" = "1" ]; then
    say " 启动完成"
else
    say " 工作台尚未输出状态（可能还在加载），稍等或查看 $LOG/desk.log"
fi
sep
say " 工作台      HDMI 显示器全屏，按 Esc 退出"
say " 家长端      http://$IP:$PORT"
say " 日志        $LOG/desk.log   $LOG/hub.log"
say " 停止        bash $DIR/stop_all.sh"
sep
