"""并行启动激进验证实验（后台，不等待 EOF）。"""
import paramiko, time

HOST, PORT, USER, PASS = "10.201.173.0", 22, "sine", "123456"

EXPS = [
    # (TAG, SEARCHW, DEPTH, AB_COUNT, AB_SEED)
    ("search_w15big", 0.15, 1, 2000, 4200000),   # 大样本确认 w15
    ("search_w08",    0.08, 1, 1000, 4300000),   # 更低权重 0.08
    ("search_d2w15",  0.15, 2, 1000, 4400000),   # 更深搜索 depth=2
    ("search_w10",    0.10, 1, 1000, 4500000),   # 更低权重 0.10
]

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, PORT, USER, PASS, timeout=15)

for tag, w, depth, count, seed in EXPS:
    cmd = (
        "cd /home/sine/mortal-run && "
        "AB_DEV=cuda:1 AB_COUNT=%d AB_SEED=%d TAG=%s SEARCHW=%.2f DEPTH=%d TOPK=5 "
        "setsid /home/sine/anaconda3/bin/python -u eval_search.py "
        "> /home/sine/mortal-run/%s.log 2>&1 < /dev/null & echo LAUNCHED_%s"
    ) % (count, seed, tag, w, depth, tag, tag)
    chan = c.get_transport().open_session()
    chan.exec_command(cmd)
    time.sleep(2)
    out = chan.recv(1024).decode("utf-8", "replace").strip()
    chan.close()
    print(tag, "->", out)

c.close()
