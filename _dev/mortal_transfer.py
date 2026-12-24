"""Mortal 可行性验证：本机下载权重+源码 → SFTP 中转至 sine 服务器。
服务器 HF/GitHub 不通，本机通；权重 AGPL-3.0 社区 checkpoint。
"""
import os
import urllib.request
import paramiko
import time

LOCAL = os.path.join(os.path.dirname(__file__), "_mortal_stage")
os.makedirs(LOCAL, exist_ok=True)

WEIGHT_URL = "https://hf-mirror.com/VoidShine/mortal-298k/resolve/main/mortal_298k.pth"
REPO_URL = "https://cdn.jsdelivr.net/gh/Equim-chan/Mortal@master/archive/master.zip"

print("[1/3] 下载 Mortal 权重 (~125MB)...", flush=True)
wp = os.path.join(LOCAL, "mortal_298k.pth")
if not os.path.exists(wp) or os.path.getsize(wp) < 100_000_000:
    t0 = time.time()
    urllib.request.urlretrieve(WEIGHT_URL, wp)
    print("  下载完成 %.1fMB 用时%.0fs" % (os.path.getsize(wp)/1e6, time.time()-t0), flush=True)
else:
    print("  已存在 %.1fMB" % (os.path.getsize(wp)/1e6), flush=True)

print("[2/3] 下载 Mortal 源码...", flush=True)
rp = os.path.join(LOCAL, "mortal-master.zip")
if not os.path.exists(rp) or os.path.getsize(rp) < 100_000:
    urllib.request.urlretrieve(REPO_URL, rp)
    print("  源码完成 %.1fMB" % (os.path.getsize(rp)/1e6), flush=True)
else:
    print("  已存在 %.1fMB" % (os.path.getsize(rp)/1e6), flush=True)

print("[3/3] SFTP 上传至 sine...", flush=True)
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)
_, out, _ = c.exec_command("mkdir -p /home/sine/mortal-stage", timeout=20)
out.read()
s = c.open_sftp()
for src, dst in [(wp, "/home/sine/mortal-stage/mortal_298k.pth"),
                 (rp, "/home/sine/mortal-stage/mortal-master.zip")]:
    print("  上传", os.path.basename(src), flush=True)
    s.put(src, dst)
s.close()
_, out, err = c.exec_command("ls -lh /home/sine/mortal-stage/", timeout=20)
print(out.read().decode(errors="replace"), flush=True)
c.close()
print("TRANSFER_DONE", flush=True)
