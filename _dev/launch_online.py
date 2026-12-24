import paramiko, time

HOST, PORT, USER, PASS = '10.201.173.0', 22, 'sine', '123456'
BASE = '/home/sine/mortal-stage/Mortal-main/mortal'
PY = '/home/sine/anaconda3/bin/python'
CFG = 'config_online.toml'
LOG = '/home/sine/mortal-online'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, PORT, USER, PASS, timeout=20)

def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    return o.read().decode('utf-8', 'replace')

# 清理旧进程
print('=== cleanup ===')
print(run("pkill -f 'mortal/server.py|mortal/train.py|mortal/client.py' 2>/dev/null; sleep 2; echo cleaned"))

# 1. 启动 server（参数服务器）
print('=== launch server ===')
cmd = (
    f"cd {BASE} && MORTAL_CFG={CFG} setsid {PY} -u server.py "
    f"> {LOG}/server.log 2>&1 < /dev/null & echo SERVER_PID=$!"
)
print(run(cmd))
time.sleep(3)

# 2. 启动 train（在线训练，提交初始参数后阻塞等待对局）
print('=== launch train ===')
cmd = (
    f"cd {BASE} && MORTAL_CFG={CFG} CUDA_VISIBLE_DEVICES=1 setsid {PY} -u train.py "
    f"> {LOG}/train.log 2>&1 < /dev/null & echo TRAIN_PID=$!"
)
print(run(cmd))
time.sleep(8)

# 3. 启动 client（自博弈对局生成）
print('=== launch client ===')
cmd = (
    f"cd {BASE} && MORTAL_CFG={CFG} CUDA_VISIBLE_DEVICES=1 setsid {PY} -u client.py "
    f"> {LOG}/client.log 2>&1 < /dev/null & echo CLIENT_PID=$!"
)
print(run(cmd))
time.sleep(5)

print('=== status ===')
print(run("ps aux | grep -E 'mortal/(server|train|client).py' | grep -v grep | grep sine"))
print('=== logs ===')
for f in ['server.log', 'train.log', 'client.log']:
    print(f'--- {f} ---')
    print(run(f'tail -8 {LOG}/{f} 2>&1'))
print('=== GPU ===')
print(run('nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader'))
c.close()
