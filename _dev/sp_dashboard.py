"""self-play 桌面模拟看板：牌桌实时回放 + 统计。

增量拉取 sine 上的 sp-live.jsonl.events.jsonl，渲染四人麻将桌（牌面图形），
支持播放/暂停/单步/倍速回放；下方保留统计卡。

用法（本机）：python _dev/sp_dashboard.py   → http://127.0.0.1:8765
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import paramiko

REMOTE_DIR = '/home/sine/spbench'
SHARD_GLOB = 'shard*.jsonl'
STATE = {'updated_at': 0, 'error': '', 'events': [], 'rounds': [],
         'cursor': 0, 'finished_rounds': 0, 'total_rounds': 0}
LOCK = threading.Lock()
ARMS = ['merged(真人4B)', 'eff(纯算牌程序)']


def ssh_connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect('10.201.173.0', 22, 'sine', '123456', timeout=15)
    return c


def read_remote_range(sf, path, start):
    """读取远端文件 start 偏移之后的新内容，返回 (text, new_end)。"""
    try:
        size = sf.stat(path).st_size
    except IOError:
        return '', start
    if size < start:      # 文件被重写（新一轮对战开始）
        start = 0
    if size == start:
        return '', start
    with sf.open(path, 'rb') as f:
        f.seek(start)
        data = f.read()
    return data.decode('utf-8', 'ignore'), start + len(data)


def poll_loop(interval):
    cursors = {}    # shard_id -> (events_offset, rounds_offset)
    rounds_count = 0
    while True:
        try:
            c = ssh_connect()
            sf = c.open_sftp()
            # 分片发现
            _, o, _ = c.exec_command("ls %s/%s 2>/dev/null | xargs -n1 basename 2>/dev/null"
                                      % (REMOTE_DIR, SHARD_GLOB))
            names = [x for x in o.read().decode().split()
                     if x.startswith('shard') and x.endswith('.jsonl')
                     and not x.endswith('.events.jsonl')]
            new_ev, new_rounds = [], []
            for name in sorted(names):
                sid = name.replace('.jsonl', '')
                ev_path = '%s/%s.events.jsonl' % (REMOTE_DIR, name)
                rd_path = '%s/%s' % (REMOTE_DIR, name)
                ev_start, rd_start = cursors.get(sid, (0, 0))
                ev_text, ev_start = read_remote_range(sf, ev_path, ev_start)
                rd_text, rd_start = read_remote_range(sf, rd_path, rd_start)
                cursors[sid] = (ev_start, rd_start)
                for line in ev_text.splitlines():
                    if line.strip():
                        item = json.loads(line)
                        item['shard'] = sid
                        new_ev.append(item)
                for line in rd_text.splitlines():
                    if line.strip():
                        item = json.loads(line)
                        item['shard'] = sid
                        new_rounds.append(item)
            sf.close()
            c.close()
            rounds_count += len(new_rounds)
            with LOCK:
                STATE['events'].extend(new_ev)
                if len(STATE['events']) > 60000:
                    del STATE['events'][:len(STATE['events']) - 60000]
                STATE['finished_rounds'] = rounds_count
                STATE['error'] = ''
                STATE['updated_at'] = time.time()
        except Exception as exc:
            STATE['error'] = repr(exc)[:160]
        time.sleep(interval)


def compute_summary(events_upto):
    """由事件流截至位置计算两臂累计统计。"""
    stats = [{'hands': 0, 'wins': 0, 'dealins': 0, 'riichi': 0, 'net': 0, 'places': []}
             for _ in range(2)]
    seen_final_round = {}
    for i, ev in enumerate(events_upto):
        if ev['t'] in ('ron', 'tsumo', 'exhaustive'):
            seen_final_round[(ev.get('shard', ''), ev['round'])] = ev
    # 终局结算从每局最后一个事件快照取 scores
    for rnd, ev in seen_final_round.items():
        seat_arm = ev['seat_arm']
        scores = ev['scores']
        order = sorted(range(4), key=lambda x: -scores[x])
        place = {p: order.index(p) + 1 for p in range(4)}
        for s in range(4):
            a = seat_arm[s]
            if a < 0 or a >= 2:
                continue
            st = stats[a]
            st['hands'] += 1
            st['net'] += scores[s] - 25000
            st['places'].append(place[s])
        if ev['t'] in ('ron', 'tsumo'):
            st = stats[ev['seat_arm'][ev['winner']]]
            st['wins'] += 1
            if ev['t'] == 'ron':
                st2 = stats[ev['seat_arm'][ev.get('from')]]
                st2['dealins'] += 1
    # 立直次数：事件流里 t=riichi（seat 即当前座）
    for ev in events_upto:
        if ev['t'] == 'riichi':
            a = ev['seat_arm'][ev['seat']]
            if 0 <= a < 2:
                stats[a]['riichi'] += 1
    out = []
    for i, st in enumerate(stats):
        h = max(1, st['hands'])
        out.append({'name': ARMS[i], 'hands': st['hands'],
                    'win_rate': st['wins'] / h, 'dealin_rate': st['dealins'] / h,
                    'riichi_rate': st['riichi'] / h,
                    'avg_place': sum(st['places']) / max(1, len(st['places'])),
                    'avg_net': st['net'] / h})
    return out


HTML = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>麻将 AI 对战桌面模拟</title>
<style>
:root{--bg:#1d3b2a;--felt:#2c5940;--line:#e5e7eb;--txt:#222}
*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI','Microsoft YaHei',sans-serif;background:#eef1f4;color:var(--txt)}
header{padding:10px 18px;background:#fff;border-bottom:1px solid #ddd;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:16px;margin:0}
.ctl{display:flex;gap:8px;align-items:center;font-size:13px}
.ctl button{padding:5px 14px;border:1px solid #bbb;border-radius:6px;background:#fafafa;cursor:pointer;font-size:13px}
.ctl button:hover{background:#eee}
.ctl input[type=range]{width:220px}
main{max-width:1180px;margin:10px auto;padding:0 12px}
#table{position:relative;width:100%;max-width:860px;height:620px;margin:0 auto;
  background:radial-gradient(ellipse at center,#356a4c 0%,var(--felt) 55%,#224936 100%);
  border-radius:26px;box-shadow:0 6px 24px rgba(0,0,0,.25)}
.seat{position:absolute;padding:6px;border-radius:12px;background:rgba(0,0,0,.22);color:#fff;font-size:12px}
.seat .who{display:flex;gap:6px;align-items:center;margin-bottom:4px;font-weight:600}
.seat .arm0{color:#ffb4b4}.seat .arm1{color:#9ecbff}
.badge{font-size:10px;padding:1px 6px;border-radius:8px;background:rgba(255,255,255,.18)}
.badge.riichi{background:#e8b400;color:#332}
.score{font-variant-numeric:tabular-nums}
.hand{display:flex;gap:1px}
.tile{width:26px;height:36px;background:#fdfdf6;border:1px solid #888;border-radius:4px;
  display:inline-flex;flex-direction:column;align-items:center;justify-content:center;
  font-size:15px;font-weight:700;line-height:1;box-shadow:0 1px 2px rgba(0,0,0,.35);position:relative}
.tile.small{width:20px;height:28px;font-size:12px}
.tile.back{background:linear-gradient(#3a6b52,#2c5940);border-color:#1e3d2c}
.tile.m{color:#111}.tile.p{color:#065279}.tile.s{color:#0a6b2d}.tile.z{color:#7a1f1f}
.tile .sub{font-size:8px;font-weight:400;opacity:.75}
.tile.turn{outline:2px solid #ffd54d}
.tile.win{outline:2px solid #ff5d5d}
.river{display:grid;grid-template-columns:repeat(6,20px);grid-auto-rows:28px;gap:1px;margin-top:4px}
.melds-row{display:flex;gap:6px;margin-top:3px}
.meld{display:inline-flex;gap:1px;align-items:center;background:rgba(0,0,0,.25);padding:2px 4px;border-radius:5px}
.meld .sub2{font-size:9px;color:#ffe08a;margin-left:2px;white-space:nowrap}
.center{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:300px;
  background:rgba(0,0,0,.25);border-radius:14px;padding:10px 12px;color:#eee;font-size:12.5px;text-align:center}
.center .big{font-size:20px;font-weight:700;margin:2px 0}
.dora{display:inline-flex;gap:4px;align-items:center}
.tiles-row{display:flex;gap:2px;justify-content:center}
#log{max-width:860px;margin:10px auto;background:#fff;border-radius:10px;border:1px solid #ddd;
  max-height:150px;overflow-y:auto;font-size:12.5px;padding:8px 12px;line-height:1.9}
#log b.w0{color:#c0392b}#log b.w1{color:#2471a3}
.stats{max-width:860px;margin:12px auto;display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:12px 14px;font-size:13px}
.card h2{margin:0 0 8px;font-size:13px;color:#666}
.big2{font-size:24px;font-weight:700}
.up{color:#c0392b}.down{color:#1e8449}
#hint{font-size:11.5px;color:#888;text-align:center;margin:6px}
</style></head><body>
<header>
  <h1>麻将 AI 对战桌面模拟 <span id="prog" style="color:#888;font-weight:400"></span></h1>
  <div class="ctl">
    <button id="btnPlay">▶ 播放</button>
    <button id="btnStep">＋1步</button>
    <button id="btnBack">−1步</button>
    <button id="btnLive">⏭ 实时</button>
    <label>速度 <select id="speed"><option value="700">慢</option><option value="350" selected>中</option><option value="140">快</option><option value="40">极速</option></select></label>
    <input type="range" id="scrub" min="0" max="0" value="0">
  </div>
</header>
<main>
<div id="table"></div>
<div id="log"></div>
<div class="stats" id="stats"></div>
<div id="hint">牌桌为事件回放：▶ 播放后自动跟随最新对局；拖动进度条回看任意时刻。事件流 = 引擎真实决策，非演示动画。</div>
</main>
<script>
let EVENTS=[], CUR=0, PLAYING=false, TIMER=null, LIVE=true;
const SEAT_NAME=['自家(南)','右家(西)','对家(北)','左家(东)'];
function tileHtml(code, cls){
  if(!code) return '';
  let num=code.slice(0,-1), suit=code.slice(-1), main=num, sub='';
  if(suit==='m'){sub='万';}
  else if(suit==='p'){sub='筒';}
  else if(suit==='s'){sub='条';}
  else {const Z=['','東','南','西','北','白','發','中'];main=Z[+num]||num;sub='';}
  return `<span class="tile ${suit} ${cls||''}">${main}${sub?`<span class="sub">${sub}</span>`:''}</span>`;
}
function faceDown(n, cls){let s='';for(let i=0;i<n;i++)s+=`<span class="tile back ${cls||''}"></span>`;return s;}
function render(){
  if(!EVENTS.length){document.getElementById('table').innerHTML='<div style="color:#cde;padding:40px;text-align:center">等待事件流…</div>';return;}
  const ev=EVENTS[Math.min(CUR,EVENTS.length-1)];
  const T=document.getElementById('table');
  let html='';
  for(let s=0;s<4;s++){
    const dispSeat=(s - ev.seat + 4) % 4;   // 当前行动者摆到"自家"位
    const pos=[
      'left:50%;bottom:8px;transform:translateX(-50%)',
      'left:8px;top:50%;transform:translateY(-50%)',
      'left:50%;top:8px;transform:translateX(-50%)',
      'right:8px;top:50%;transform:translateY(-50%)'][dispSeat];
    const arm=ev.seat_arm[s];
    const ri=ev.riichi[s];
    const isTurn=(s===ev.seat && CUR<EVENTS.length-1);
    const handTiles=ev.hands[s];
    const melds=ev.melds?ev.melds[s]:[];
    // 牌河：最多显示 18 张（3 巡段）
    const river=ev.rivers[s].slice(-18);
    let riverHtml=river.map(c=>tileHtml(c,'small')).join('');
    let meldHtml=melds.map(m=>`<span class="meld">${m.tiles.map(c=>tileHtml(c,'small')).join('')}<span class="sub2">${m.t==='pon'?'碰':(m.t==='chi'?'吃':'杠')}·${['下家','对面','上家'][((m.from-s+4)%4)-1]||'?'}</span></span>`).join('');
    // 立直后手牌扣置
    let handHtml=ri?faceDown(handTiles.length):handTiles.map(c=>tileHtml(c)).join('');
    if(isTurn&&ev.drawn)handHtml+=tileHtml(ev.drawn,'turn');
    html+=`<div class="seat" style="${pos}">
      <div class="who"><span class="arm${arm}">${SEAT_NAME[dispSeat]}·${arm===0?'真人4B':'算牌程序'}</span>
      ${ri?'<span class="badge riichi">立直</span>':''}
      <span class="score">${ev.scores[s]}</span></div>
      <div class="hand">${handHtml}</div>
      <div class="melds-row">${meldHtml}</div>
      <div class="river">${riverHtml}</div></div>`;
  }
  // 中央信息
  const lastWin=[...EVENTS.slice(0,CUR+1)].reverse().find(e=>e.t==='ron'||e.t==='tsumo');
  let info=`第 ${ev.round+1} 局 · 巡目 ${ev.turn} · 山牌 ${ev.wall} · 供托 ${Math.round(ev.sticks/1000)}棒`;
  info+=`<div class="dora" style="margin-top:6px">宝牌指示 ${tileHtml(ev.dora)}</div>`;
  let evtLine='';
  if(ev.t==='draw')evtLine=`${SEAT_NAME[(ev.seat-ev.seat+4)%4]} 摸 ${ev.tile}`;
  else if(ev.t==='discard')evtLine=`${SEAT_NAME[0]} 打 ${ev.tile}${ev.tsumogiri?'(摸切)':''}`;
  else if(ev.t==='riichi')evtLine=`<b>立直宣言！</b> 等待 ${ev.waits.join(' ')}`;
  else if(ev.t==='tsumo')evtLine=`<b>自摸和了 ${ev.han||''}番</b>`;
  else if(ev.t==='ron')evtLine=`<b>荣和！${ev.han}番${ev.fu}符 · ${ev.win_tile}</b>`;
  else if(ev.t==='exhaustive')evtLine='流局';
  html+=`<div class="center"><div>${info}</div><div class="big">${evtLine}</div></div>`;
  T.innerHTML=html;
  // 日志（最近 12 条关键事件）
  const keys=EVENTS.slice(0,CUR+1).filter(e=>['riichi','ron','tsumo','exhaustive'].includes(e.t)).slice(-12);
  document.getElementById('log').innerHTML=keys.map(e=>{
    const arm=e.seat_arm[e.seat];
    const who=`<b class="w${arm}">${arm===0?'真人4B':'算牌程序'}</b>`;
    if(e.t==='riichi')return `${who} 立直`;
    if(e.t==='exhaustive')return '流局';
    const w=e.seat_arm[e.winner];
    const f=e.from==null?'':e.seat_arm[e.from];
    return `${e.t==='tsumo'?'自摸':'荣和'}：<b class="w${w}">${w===0?'真人4B':'算牌程序'}</b> ${e.han||''}番${e.from!=null?'（点炮：<b class="w'+f+'">'+(f===0?'真人4B':'算牌程序')+'</b>）':''}`;
  }).join('<br>')||'尚无关键事件';
}
function renderStats(){
  const d=STATE;
  document.getElementById('stats').innerHTML=d.summary.map((s,i)=>`
    <div class="card"><h2>${s.name}</h2>
      <div style="display:flex;justify-content:space-between;align-items:baseline">
        <span>净点/半庄</span><span class="big2 ${s.avg_net>=0?'up':'down'}">${s.avg_net>=0?'+':''}${Math.round(s.avg_net)}</span></div>
      <div>和了率 ${(s.win_rate*100).toFixed(1)}% · 放铳率 ${(s.dealin_rate*100).toFixed(1)}%<br>
      立直率 ${(s.riichi_rate*100).toFixed(1)}% · 平均名次 ${s.avg_place.toFixed(2)} · 样本 ${s.hands}</div>
    </div>`).join('');
}
let STATE={summary:[]};
async function tick(){
  try{
    const r=await fetch('/state?since='+EVENTS.length);
    const d=await r.json();
    STATE=d;
    if(d.since===0 && d.events_total<EVENTS.length){EVENTS=[];}  // 服务端重计，全量重建
    if(d.events&&d.events.length){EVENTS=EVENTS.concat(d.events);}
    document.getElementById('scrub').max=Math.max(0,EVENTS.length-1);
    document.getElementById('prog').textContent=
      `事件 ${EVENTS.length} · 已完成 ${d.finished_rounds||0} 局 · ${d.error?('拉取异常:'+d.error):''}`;
    renderStats();
    if(LIVE){CUR=EVENTS.length-1;document.getElementById('scrub').value=CUR;}
    render();
  }catch(e){document.getElementById('prog').textContent='本地服务未响应';}
}
function setPlay(on){
  PLAYING=on;document.getElementById('btnPlay').textContent=on?'⏸ 暂停':'▶ 播放';
  clearInterval(TIMER);
  if(on){LIVE=false;TIMER=setInterval(()=>{
    if(CUR<EVENTS.length-1){CUR++;document.getElementById('scrub').value=CUR;render();}
    else{LIVE=true;}},+document.getElementById('speed').value);}
}
document.getElementById('btnPlay').onclick=()=>setPlay(!PLAYING);
document.getElementById('btnStep').onclick=()=>{setPlay(false);LIVE=false;if(CUR<EVENTS.length-1){CUR++;document.getElementById('scrub').value=CUR;render();}};
document.getElementById('btnBack').onclick=()=>{setPlay(false);LIVE=false;if(CUR>0){CUR--;document.getElementById('scrub').value=CUR;render();}};
document.getElementById('btnLive').onclick=()=>{setPlay(false);LIVE=true;CUR=EVENTS.length-1;render();};
document.getElementById('scrub').oninput=e=>{setPlay(false);LIVE=false;CUR=+e.target.value;render();};
document.getElementById('speed').onchange=()=>{if(PLAYING)setPlay(true);};
tick();setInterval(tick,3000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype):
        body = body.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/' or self.path.startswith('/index'):
            self._send(HTML, 'text/html; charset=utf-8')
        elif self.path.startswith('/state'):
            # 增量下发事件：客户端带 since=<已持有条数>
            since = 0
            if 'since=' in self.path:
                try:
                    since = int(self.path.split('since=')[1].split('&')[0])
                except ValueError:
                    since = 0
            with LOCK:
                summary = compute_summary(STATE['events'])
                total = len(STATE['events'])
                since = max(0, min(since, total))
                if since > total:
                    since = 0    # 服务端环形截断过，客户端全量重取
                payload = {'updated_at': STATE['updated_at'], 'error': STATE['error'],
                           'events': STATE['events'][since:], 'events_total': total,
                           'since': since, 'summary': summary,
                           'finished_rounds': STATE['finished_rounds']}
            self._send(json.dumps(payload, ensure_ascii=False), 'application/json')
        else:
            self.send_response(404)
            self.end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--interval', type=int, default=3)
    args = ap.parse_args()
    threading.Thread(target=poll_loop, kwargs=dict(interval=args.interval),
                     daemon=True).start()
    print('desktop dashboard on http://127.0.0.1:%d' % args.port, flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
