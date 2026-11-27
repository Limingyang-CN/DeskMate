# -*- coding: utf-8 -*-
"""逐项测试 GPIO 能力：setmode / setup / 电平输出 / PWM，定位到底哪一步失败。"""

import time
import traceback

import Jetson.GPIO as G

PIN = 12

print("Jetson.GPIO 版本:", getattr(G, "__version__", "unknown"))
print("板卡信息:", G.gpio_pin_data.get_data() if hasattr(G, "gpio_pin_data") else "n/a")

steps = [
    ("setwarnings", lambda: G.setwarnings(False)),
    ("setmode(BOARD)", lambda: G.setmode(G.BOARD)),
    ("setup(12, OUT)", lambda: G.setup(PIN, G.OUT, initial=G.LOW)),
    ("output(HIGH)", lambda: G.output(PIN, G.HIGH)),
    ("output(LOW)", lambda: G.output(PIN, G.LOW)),
]

for name, fn in steps:
    try:
        fn()
        print("  [OK]   %s" % name)
    except Exception as e:
        print("  [FAIL] %s -> %s: %s" % (name, type(e).__name__, e))

print("--- PWM ---")
try:
    p = G.PWM(PIN, 2000)
    p.start(30)
    time.sleep(0.4)
    p.ChangeDutyCycle(80)
    time.sleep(0.4)
    p.stop()
    print("  [OK]   PWM 可用")
except Exception as e:
    print("  [FAIL] PWM -> %s: %s" % (type(e).__name__, e))
    traceback.print_exc()

try:
    G.cleanup()
    print("  [OK]   cleanup")
except Exception as e:
    print("  [FAIL] cleanup -> %s" % e)
