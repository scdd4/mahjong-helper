#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSH ProxyCommand 代理隧道：通过 HTTP 代理 CONNECT 到目标主机。

用法（git core.sshCommand）：
    ssh -o ProxyCommand='python C:/path/_proxy_tunnel.py %h %p' ...
"""
import socket
import sys
import threading

PROXY_HOST = '127.0.0.1'
PROXY_PORT = 54206


def connect_via_proxy(host, port):
    s = socket.create_connection((PROXY_HOST, PROXY_PORT), timeout=20)
    req = ('CONNECT %s:%d HTTP/1.1\r\nHost: %s:%d\r\n\r\n' % (host, port, host, port))
    s.sendall(req.encode('ascii'))
    buf = b''
    while b'\r\n\r\n' not in buf:
        chunk = s.recv(4096)
        if not chunk:
            raise RuntimeError('proxy closed during CONNECT')
        buf += chunk
    head, _, rest = buf.partition(b'\r\n\r\n')
    status_line = head.split(b'\r\n')[0].decode('ascii', 'replace')
    if ' 200 ' not in status_line:
        raise RuntimeError('proxy CONNECT failed: %s' % status_line)
    s.settimeout(None)
    if rest:
        # 代理在响应后附带了数据，需要回灌
        return s, rest
    return s, b''


def pump(src_read, dst_write, dst_close):
    try:
        while True:
            data = src_read(65536)
            if not data:
                break
            dst_write(data)
    except Exception:
        pass
    finally:
        try:
            dst_close()
        except Exception:
            pass


def main():
    host, port = sys.argv[1], int(sys.argv[2])
    sock, pending = connect_via_proxy(host, port)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    # 先回灌代理响应后的预读数据
    if pending:
        try:
            stdout.write(pending)
            stdout.flush()
        except Exception:
            pass

    t1 = threading.Thread(target=pump, args=(stdin.read, stdout.write, stdout.flush), daemon=True)
    t2 = threading.Thread(target=pump, args=(sock.recv, sock.sendall, lambda: sock.shutdown(socket.SHUT_WR)), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()


if __name__ == '__main__':
    main()