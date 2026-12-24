"""后台启动远程命令，不等待通道 EOF（避免 paramiko 超时）。"""
import sys, paramiko, time

HOST, PORT, USER, PASS = "10.201.173.0", 22, "sine", "123456"
cmd = sys.argv[1]
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, PORT, USER, PASS, timeout=15)
chan = c.get_transport().open_session()
chan.exec_command(cmd)
time.sleep(2)
chan.close()
c.close()
print("LAUNCH_SENT")
