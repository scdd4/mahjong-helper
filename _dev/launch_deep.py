"""启动深度搜索验证：depth=2 大样本 + depth=3 探索。"""
import paramiko, time

HOST, PORT, USER, PASS = "10.201.173.0", 22, "sine", "123456"

EXPS = [
    # (TAG, SEARCHW, DEPTH, AB_COUNT, AB_SEED)
    ("search_d2w15big", 0.15, 2, 2000, 4600000),   # depth=2 大样本，目标相对显著
    ("search_d3w15",    0.15, 3, 1000, 4700000),   # depth=3 探索更深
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
