"""进化过程实时看板：适应度曲线 / 四策略参数雷达 / 告警日志 / 当前代牌桌回放。

用法：python _dev/evo_dashboard.py --port 8766
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import paramiko

REMOTE_DIR = '/home/sine/mjtrain/evo'
STATE = {'history': [], 'events': [], 'alerts': [], 'updated_at': 0, 'error': ''}
LOCK = threading.Lock()
PARAM_KEYS = ['attack', 'defense', 'riichi', 'meld', 'big_hand', 'dora', 'risk', 'speed']


def poll_loop(interval):
    ev_cursor = 0
    while True:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect('10.201.173.0', 22, 'sine', '123456', timeout=15)
            _, o, _ = c.exec_command('cat %s/evolution.jsonl 2>/dev/null' % REMOTE_DIR,
                                     timeout=20)
            hist = [json.loads(x) for x in o.read().decode('utf-8', 'ignore').splitlines()
                    if x.strip()]
            # 当前代的事件流
            _, o, _ = c.exec_command(
                'ls -t %s/gen*/games.jsonl.events.jsonl 2>/dev/null | head -1' % REMOTE_DIR,
                timeout=15)
            latest = o.read().decode().strip()
            new_ev = []
            if latest:
                _, o, _ = c.exec_command('cat %s' % latest, timeout=30)
                lines = [x for x in o.read().decode('utf-8', 'ignore').splitlines() if x.strip()]
                if len(lines) < ev_cursor:
                    ev_cursor = 0
                new_ev = [json.loads(x) for x in lines[ev_cursor:]]
                ev_cursor = len(lines)
            c.close()
            with LOCK:
                STATE['history'] = hist
                STATE['events'] = (STATE['events'] + new_ev)[-20000:]
                STATE['alerts'] = [{'gen': h['gen'], 'text': a}
                                   for h in hist for a in h.get('alerts', [])]
                STATE['updated_at'] = time.time()
                STATE['error'] = ''
        except Exception as exc:
            STATE['error'] = repr(exc)[:160]
        time.sleep(interval)


HTML = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>麻将策略进化监控</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--line:#e3e6ea;--txt:#222;--sub:#777}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;background:var(--bg);color:var(--txt)}
header{padding:12px 20px;background:#fff;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center}
h1{font-size:17px;margin:0}
main{max-width:1200px;margin:12px auto;padding:0 14px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card h2{margin:0 0 10px;font-size:14px;color:var(--sub)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:5px 7px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
.agent0{color:#c0392b}.agent1{color:#2471a3}.agent2{color:#1e8449}.agent3{color:#8e44ad}
.alert{font-size:12.5px;padding:4px 8px;margin:3px 0;background:#fff3cd;border-left:3px solid #e0a800;border-radius:3px}
.ok{background:#e8f8ec;border-left-color:#28a745}
#chart{width:100%;height:260px}
#radar{width:100%;height:260px}
.big{font-size:22px;font-weight:700}
.tag{font-size:11px;padding:2px 7px;border-radius:9px;color:#fff}
</style></head><body>
<header><h1>麻将多策略对抗生成 · 进化监控</h1>
<span id="status" style="font-size:12px;color:#888"></span></header>
<main>
<div class="grid">
<div class="card"><h2>适应度进化曲线</h2><canvas id="chart" width="560" height="260"></canvas></div>
<div class="card"><h2>最新一代 · 四策略参数雷达</h2><canvas id="radar" width="560" height="260"></canvas></div>
</div>
<div class="card" style="margin-top:12px"><h2>历代最佳与告警</h2><div id="gens"></div></div>
<div class="card" style="margin-top:12px"><h2>监督告警（自动回滚记录）</h2><div id="alerts"></div></div>
</main>
<script>
const KEYS=['attack','defense','riichi','meld','big_hand','dora','risk','speed'];
const COLORS=['#c0392b','#2471a3','#1e8449','#8e44ad'];
const NAMES=['甲','乙','丙','丁'];
let S={history:[],events:[],alerts:[]};
async function tick(){
  try{const r=await fetch('/state');S=await r.json();
    document.getElementById('status').textContent=(S.history.length?'第 '+S.history.length+' 代':'未开始')+' · 更新 '+new Date(S.updated_at*1000).toLocaleTimeString()+(S.error?' · '+S.error:'');
    drawChart();drawRadar();renderGens();renderAlerts();
  }catch(e){document.getElementById('status').textContent='本地服务未响应';}
}
function drawChart(){
  const c=document.getElementById('chart'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
  if(!S.history.length){x.fillStyle='#999';x.fillText('等待数据',220,130);return;}
  const H=S.history;
  let lo=1e9,hi=-1e9;
  H.forEach(h=>NAMES.forEach(n=>{const v=h.fitness[n];if(v<lo)lo=v;if(v>hi)hi=v;}));
  lo=Math.floor(lo*10)/10;hi=Math.ceil(hi*10)/10;
  const X=i=>42+i*(c.width-62)/Math.max(1,H.length-1);
  const Y=v=>c.height-28-(v-lo)/(hi-lo+0.01)*(c.height-48);
  x.strokeStyle='#e0e0e0';x.beginPath();x.moveTo(40,Y(lo));x.lineTo(c.width-15,Y(lo));x.stroke();
  x.fillStyle='#888';x.font='11px sans-serif';x.fillText(hi.toFixed(2),5,Y(hi)+4);x.fillText(lo.toFixed(2),5,Y(lo)+4);
  NAMES.forEach((n,k)=>{
    x.strokeStyle=COLORS[k];x.lineWidth=2;x.beginPath();
    H.forEach((h,i)=>{const v=h.fitness[n];i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v));});x.stroke();
  });
  H.forEach((h,i)=>x.fillText('G'+h.gen,X(i)-6,c.height-8));
}
function drawRadar(){
  const c=document.getElementById('radar'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
  if(!S.history.length)return;
  const p=S.history[S.history.length-1].profiles;
  const cx=c.width/2,cy=c.height/2+6,R=100;
  // 网格
  for(let ring=1;ring<=4;ring++){
    x.strokeStyle='#e5e5e5';x.beginPath();
    for(let i=0;i<=KEYS.length;i++){const a=i*2*Math.PI/KEYS.length-Math.PI/2;
      const px=cx+Math.cos(a)*R*ring/4,py=cy+Math.sin(a)*R*ring/4;
      i?x.lineTo(px,py):x.moveTo(px,py);}
    x.stroke();
  }
  x.fillStyle='#666';x.font='11px sans-serif';
  KEYS.forEach((k,i)=>{const a=i*2*Math.PI/KEYS.length-Math.PI/2;
    x.fillText(k,cx+Math.cos(a)*(R+16)-12,cy+Math.sin(a)*(R+16)+4);
    x.strokeStyle='#ddd';x.beginPath();x.moveTo(cx,cy);x.lineTo(cx+Math.cos(a)*R,cy+Math.sin(a)*R);x.stroke();});
  NAMES.forEach((n,k)=>{
    x.strokeStyle=COLORS[k];x.fillStyle=COLORS[k]+'22';x.lineWidth=2;x.beginPath();
    KEYS.forEach((key,i)=>{const a=i*2*Math.PI/KEYS.length-Math.PI/2,v=p[n][key];
      const px=cx+Math.cos(a)*R*v,py=cy+Math.sin(a)*R*v;
      i?x.lineTo(px,py):x.moveTo(px,py);});
    x.closePath();x.fill();x.stroke();
  });
}
function renderGens(){
  const H=[...S.history].reverse();
  document.getElementById('gens').innerHTML='<table><tr><th>代</th><th>最佳</th><th>适应度</th><th>多样性</th><th>和牌率(甲/乙/丙/丁)</th><th>净点(甲/乙/丙/丁)</th><th>告警</th></tr>'+
    H.map(h=>'<tr><td>'+h.gen+'</td><td class="agent'+NAMES.indexOf(h.best)+'">'+h.best+'</td><td>'+h.fitness[h.best].toFixed(3)+'</td><td>'+h.diversity.toFixed(3)+'</td><td>'+
      NAMES.map(n=>(100*h.summary[n].win_rate).toFixed(0)+'%').join('/')+'</td><td>'+
      NAMES.map(n=>Math.round(h.summary[n].net_per_hand)).join('/')+'</td><td>'+h.alerts.length+'</td></tr>').join('')+'</table>';
}
function renderAlerts(){
  const A=[...S.alerts].reverse();
  document.getElementById('alerts').innerHTML=A.length?A.map(a=>'<div class="alert">G'+a.gen+' · '+a.text+'</div>').join(''):'<div class="alert ok">暂无告警——进化在红线内运行</div>';
}
tick();setInterval(tick,5000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/' or self.path.startswith('/index'):
            body = HTML.encode('utf-8')
            ctype = 'text/html; charset=utf-8'
        else:
            with LOCK:
                body = json.dumps(STATE, ensure_ascii=False).encode('utf-8')
            ctype = 'application/json'
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8766)
    ap.add_argument('--interval', type=int, default=4)
    args = ap.parse_args()
    threading.Thread(target=poll_loop, kwargs={'interval': args.interval},
                     daemon=True).start()
    print('evolution dashboard on http://127.0.0.1:%d' % args.port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
