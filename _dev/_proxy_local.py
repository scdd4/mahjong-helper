#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSH ProxyCommand 客户端：连接本地隧道服务端口并双向转发。

用法：
    ssh -o ProxyCommand='python _proxy_local.py <listen_port>' ...
"""
import socket
import sys
import threading


def pump(src, dst):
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
        try:
            dst.shutdown(socket.SHUT_WR)
        except Exception:
            pass


def main():
    port = int(sys.argv[1])
    sock = socket.create_connection(('127.0.0.1', port), timeout=20)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    t1 = threading.Thread(target=pump, args=(stdin, sock), daemon=True)
    t2 = threading.Thread(target=pump, args=(sock, stdout), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()


if __name__ == '__main__':
    main()