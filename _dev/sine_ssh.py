import sys, paramiko

def run(cmd, timeout=60):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("10.201.173.0", port=22, username="sine", password="123456", timeout=15)
    _, out, err = c.exec_command(cmd, timeout=timeout)
    o = out.read().decode(errors="replace")
    e = err.read().decode(errors="replace")
    rc = out.channel.recv_exit_status()
    c.close()
    return rc, o, e

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "echo hi"
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rc, o, e = run(cmd, timeout)
    print(f"[exit {rc}]")
    print(o)
    if e.strip():
        print("[stderr]", e)
