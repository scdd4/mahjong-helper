#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地隧道服务：监听 127.0.0.1:PORT，每条连接经 HTTP 代理 CONNECT 到目标主机。

用法：
    python _proxy_tunnel_server.py <listen_port> <target_host> <target_port>
然后 ssh 用：
    ssh -o ProxyCommand='python _proxy_local.py <listen_port>' ...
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
    return s, rest


def pump(src, dst, close_dst=False):
    try:
        while True:
            data = src.recv(65536) if hasattr(src, 'recv') else src.read(65536)
            if not data:
                break
            if hasattr(dst, 'sendall'):
                dst.sendall(data)
            else:
                dst.write(data)
                dst.flush()
    except Exception:
        pass
    finally:
        if close_dst:
            try:
                dst.shutdown(socket.SHUT_WR)
            except Exception:
                pass


def handle(local_sock, target_host, target_port):
    try:
        remote, pending = connect_via_proxy(target_host, target_port)
    except Exception as e:
        sys.stderr.write('connect error: %s\n' % e)
        local_sock.close()
        return
    t1 = threading.Thread(target=pump, args=(local_sock, remote), daemon=True)
    t2 = threading.Thread(target=pump, args=(remote, local_sock, True), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    try:
        local_sock.close()
    except Exception:
        pass


def main():
    listen_port = int(sys.argv[1])
    target_host = sys.argv[2]
    target_port = int(sys.argv[3])
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', listen_port))
    srv.listen(16)
    sys.stderr.write('tunnel server listening on 127.0.0.1:%d -> %s:%d\n'
                     % (listen_port, target_host, target_port))
    while True:
        local, _ = srv.accept()
        threading.Thread(target=handle, args=(local, target_host, target_port), daemon=True).start()


if __name__ == '__main__':
    main()