"""A方案第一步：本机下载全部资产 → SFTP 中转 sine 服务器。
资产：Rust 1.85 工具链(cargo/rust-std/rustc) + Mortal权重 + Mortal源码。
服务器外网封闭，工具链必须本机中转；crate 可由服务器直连 USTC。
"""
import os
import time
import urllib.request
import paramiko

LOCAL = os.path.join(os.path.dirname(__file__), "_stage_a")
os.makedirs(LOCAL, exist_ok=True)
REMOTE = "/home/sine/mortal-stage"

BASE = "https://mirrors.ustc.edu.cn/rust-static/dist/2025-02-20/"
ASSETS = [
    ("cargo-1.85.0-x86_64-unknown-linux-gnu.tar.xz", BASE + "cargo-1.85.0-x86_64-unknown-linux-gnu.tar.xz"),
    ("rust-std-1.85.0-x86_64-unknown-linux-gnu.tar.xz", BASE + "rust-std-1.85.0-x86_64-unknown-linux-gnu.tar.xz"),
    ("rustc-1.85.0-x86_64-unknown-linux-gnu.tar.xz", BASE + "rustc-1.85.0-x86_64-unknown-linux-gnu.tar.xz"),
    ("mortal_298k.pth", "https://hf-mirror.com/VoidShine/mortal-298k/resolve/main/mortal_298k.pth"),
    ("mortal-master.zip", "https://ghproxy.net/https://github.com/Equim-chan/Mortal/archive/refs/heads/master.zip"),
]

print("[download] 开始下载 %d 个资产" % len(ASSETS), flush=True)
for name, url in ASSETS:
    dst = os.path.join(LOCAL, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print("  skip %s (%.1fMB)" % (name, os.path.getsize(dst)/1e6), flush=True)
        continue
    t0 = time.time()
    print("  downloading %s ..." % name, flush=True)
    urllib.request.urlretrieve(url, dst)
    print("  done %.1fMB %.0fs" % (os.path.getsize(dst)/1e6, time.time()-t0), flush=True)

print("[upload] SFTP 中转至服务器", flush=True)
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)
_, o, _ = c.exec_command("mkdir -p " + REMOTE, timeout=20)
o.read()
s = c.open_sftp()
for name, _ in ASSETS:
    src = os.path.join(LOCAL, name)
    dst = REMOTE + "/" + name
    print("  uploading %s (%.1fMB)" % (name, os.path.getsize(src)/1e6), flush=True)
    s.put(src, dst)
s.close()
_, o, _ = c.exec_command("ls -lh " + REMOTE + "/", timeout=20)
print(o.read().decode(errors="replace"), flush=True)
c.close()
print("STAGE_DONE", flush=True)
