import math,os,sys,time
sys.path.insert(0,"/home/jetson/deskmate/src")
os.environ.setdefault("DISPLAY",":0")
import tkinter as tk
from PIL import Image,ImageDraw,ImageFont,ImageTk
from camera import Camera
from eye import BROW_OF,EyeRenderer
from led_client import LedClient
from state import BehaviorStateMachine
from vision import PersonDetector
def ft(s):
    for p in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p,s)
            except Exception:
                pass
    return ImageFont.load_default()
print("[1/4] model ...")
det=PersonDetector(imgsz=320)
print("[2/4] camera ...")
cam=Camera(kind="csi0")
for _ in range(30):
    if cam.read() is not None:
        break
    time.sleep(0.2)
print("[3/4] state ...")
sm=BehaviorStateMachine(t0=time.time())
rd=EyeRenderer()
led=LedClient()
if not led.available:
    print("      ledpwm not running, LED off")
    led=None
print("[4/4] window ...")
root=tk.Tk()
root.title("DeskMate")
root.configure(bg="black")
root.attributes("-fullscreen",True)
root.bind("<Escape>",lambda e:root.destroy())
SW=root.winfo_screenwidth()
SH=root.winfo_screenheight()
print("      screen %dx%d"%(SW,SH))
lb=tk.Label(root,bg="black",bd=0,highlightthickness=0)
lb.pack(expand=True,fill="both")
fb=ft(26)
fs=ft(16)
last=time.time()
fpt,fpn,fps=time.time(),0,0.0
op=dx=dy=br=0.0
def ez(c,t,dt,tau):
    return c+(t-c)*(1.0-math.exp(-dt/tau))
def loop():
    global last,fpt,fpn,fps,op,dx,dy,br
    f=cam.read()
    if f is None:
        root.after(20,loop)
        return
    ds=det.detect(f)
    now=time.time()
    dt=max(0.001,min(0.2,now-last))
    last=now
    hr=tx=ty=0.0
    if ds:
        b=max(ds,key=lambda p:p["box"][3]-p["box"][1])
        x1,y1,x2,y2=b["box"]
        fh,fw=f.shape[:2]
        hr=(y2-y1)/float(fh)
        tx=((x1+x2)/2.0/fw-0.5)*2.0
        ty=((y1+y2)/2.0/fh-0.5)*2.0
    st,to,tx2,ty2,tb=sm.update(len(ds)>0,hr,tx,ty,dt,now)
    op=ez(op,to,dt,0.20)
    dx=ez(dx,tx2,dt,0.12)
    dy=ez(dy,ty2,dt,0.12)
    br=ez(br,tb,dt,0.30)
    if led:
        led.set(br)
    fpn+=1
    if now-fpt>=1.0:
        fps=fpn/(now-fpt)
        fpt,fpn=now,0
    img=Image.fromarray(f[:,:,::-1])
    d=ImageDraw.Draw(img)
    for dd in ds:
        a,b1,c1,d1=dd["box"]
        d.rectangle([a,b1,c1,d1],outline=(0,255,0),width=2)
        d.text((a+2,max(0,b1-20)),"%.2f"%dd.get("score",0.0),font=fs,fill=(0,255,0))
    ey=rd.render(op,dx,dy,brow=BROW_OF.get(st,"normal"))
    ew,eh=192,96
    img.paste(ey.convert("RGB").resize((ew,eh),Image.NEAREST),(img.size[0]-ew-16,img.size[1]-eh-16))
    d.rectangle([0,0,img.size[0],38],fill=(0,0,0))
    d.text((12,5),"%s  person:%d  FPS:%.1f  light:%d%%"%(st,len(ds),fps,int(br*100)),font=fb,fill=(0,255,0))
    img=img.resize((SW,SH),Image.BILINEAR)
    ph=ImageTk.PhotoImage(img)
    lb.config(image=ph)
    lb.image=ph
    root.after(15,loop)
print("running, press Esc to quit")
try:
    root.after(150,loop)
    root.mainloop()
except KeyboardInterrupt:
    pass
finally:
    cam.release()
    if led:
        led.stop()
    print("exited")
