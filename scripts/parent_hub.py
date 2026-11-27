#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""家长端网关：把板子上的状态推给远端的手机，同时提供局域网页面。

架构（为什么不直接让手机连板子）：

板子在路由器后面只有内网地址，手机在外面根本路由不到它。所以这里做两件事：

1. 板子主动往公共 MQTT broker 发布状态（MQTT 是"客户端连出去"，能穿 Nat）
       Jetson --TCP 1883--> broker.emqx.io --WSS 8084--> 手机浏览器
   手机在 4G 下也能收到，这才是"远程"。

2. 同一个进程在局域网里提供 http://<板子IP>:8080 页面，答辩现场最稳，
   不依赖外网、不依赖 broker。

只传结构化状态（状态名、时长、次数、人数、凑近程度），不传任何画面。
这一条是刻意的：报告里"画面永不出书桌"的论证因此仍然成立。

用法：
    python3 scripts/parent_hub.py                 # 8080 端口 + MQTT 发布
    python3 scripts/parent_hub.py --no-mqtt       # 只做局域网
    python3 scripts/parent_hub.py --port 9000
"""

import argparse
import json
import os
import socket
import sys
import threading
import time

SRC = "/home/jetson/deskmate/src"
sys.path.insert(0, SRC)

import status_bus                                    # noqa: E402

CFG = "/home/jetson/deskmate/config_parent.json"
PAGE = "/home/jetson/deskmate/web/parent.html"

BROKER = "broker.emqx.io"
PORT_TCP = 1883

DEFAULT_DEVICE = "dm7f3a2c"


def load_cfg():
    try:
        with open(CFG) as f:
            return json.load(f)
    except Exception:
        cfg = {"device": DEFAULT_DEVICE, "broker": BROKER, "port": PORT_TCP}
        try:
            with open(CFG, "w") as f:
                json.dump(cfg, f, indent=2)
        except Exception:
            pass
        return cfg


class Publisher(threading.Thread):
    """把状态发布到 MQTT。retain=True 让晚到的订阅者立刻拿到最新一条。"""

    def __init__(self, cfg, topic, verbose=True):
        threading.Thread.__init__(self)
        self.daemon = True
        self.alive = True
        self.topic = topic
        self.cfg = cfg
        self.client = None
        self.connected = False
        self.verbose = verbose

    def run(self):
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            print("未安装 paho-mqtt，跳过 MQTT 发布（局域网页面仍可用）")
            return

        def on_connect(c, u, flags, rc):
            self.connected = (rc == 0)
            if self.verbose:
                print("MQTT %s（rc=%s）%s"
                      % ("已连接" if self.connected else "连接失败", rc, self.topic))

        def on_disconnect(c, u, rc):
            self.connected = False

        c = mqtt.Client(client_id="dm-%s" % self.cfg.get("device", DEFAULT_DEVICE)[:8],
                        clean_session=True)
        c.on_connect = on_connect
        c.on_disconnect = on_disconnect
        try:
            c.connect(self.cfg.get("broker", BROKER),
                      int(self.cfg.get("port", PORT_TCP)), 30)
        except Exception as e:
            print("MQTT 连接失败：%s" % e)
            return
        c.loop_start()
        self.client = c

        last_pub = 0.0
        last_ts = None
        while self.alive:
            d = status_bus.read()
            now = time.time()
            # 状态有变就立刻发，否则 2 秒一次心跳
            if d.get("ts") != last_ts or now - last_pub >= 2.0:
                payload = dict(d)
                payload["device"] = self.cfg.get("device", DEFAULT_DEVICE)
                try:
                    c.publish(self.topic, json.dumps(payload, ensure_ascii=False),
                              qos=0, retain=True)
                    last_ts = d.get("ts")
                    last_pub = now
                except Exception:
                    pass
            time.sleep(0.4)

        try:
            c.loop_stop()
            c.disconnect()
        except Exception:
            pass


def serve(port, topic, verbose=True):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if verbose and args and "code" in str(args[1] if len(args) > 1 else ""):
                pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    with open(PAGE, "rb") as f:
                        html = f.read().decode("utf-8")
                    html = html.replace("__TOPIC__", topic)
                    self._send(200, "text/html; charset=utf-8",
                               html.encode("utf-8"))
                elif path == "/api/status":
                    d = status_bus.read()
                    d["device"] = topic.split("/")[1]
                    self._send(200, "application/json; charset=utf-8",
                               json.dumps(d, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = HTTPServer(("0.0.0.0", port), Handler)
    print("家长端页面： http://%s:%d" % (local_ip(), port))
    httpd.serve_forever()


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-mqtt", action="store_true")
    ap.add_argument("--no-http", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg()
    topic = "deskmate/%s/status" % cfg.get("device", DEFAULT_DEVICE)
    print("设备 %s" % cfg.get("device", DEFAULT_DEVICE))
    print("主题 %s" % topic)

    if not args.no_mqtt:
        Publisher(cfg, topic).start()
    if not args.no_http:
        serve(args.port, topic)
    else:
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
