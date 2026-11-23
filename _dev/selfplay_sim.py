"""四人麻将 self-play 模拟器：真实对局胜率验证（一致率≠胜率）。

规则范围（有意简化，所有策略吃同一亏，对比公平）：
- 只摸打 + 立直 + 门前清和牌；不吃碰杠、不加枪。
- 和牌判定/点数：项目自带 mahjong 库 HandCalculator（含宝牌/赤宝牌/风牌役）。
- 立直后锁手：摸和和了，否则摸切；立直家和牌恒有役。
- 振听简化：自家牌河有同种则不能荣和（和了即断）。
- 流局听牌罚符：每家听牌者收 3000/听牌家数，未听每家付 1000。
- 无一发/海底/岭上；一放多和取逆时针最近。

策略接口：policy.decide(game, seat, hand14) -> ('discard'|'riichi', tile_id)
内置：random / eff（向听+进张贪心）/ http（受限单 token 模型，prompt 与
      生产 build_prompt 完全同源，额外末位候选"立直"）。

用法（sine）：
  venv/bin/python -u selfplay_sim.py --rounds 40 --seed 7 \
      --arm http=127.0.0.1:8181 --arm http=127.0.0.1:8182 --out sp.jsonl
  两臂时 seat0/2=armA、seat1/3=armB，每局整体轮转座位。
"""
import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

try:
    import fcntl

    def _locked_write(f, text):
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(text)
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
except ImportError:  # Windows 单机不需要跨进程锁
    def _locked_write(f, text):
        f.write(text)
        f.flush()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEPS = ROOT / '.python-deps'
if DEPS.exists():
    sys.path.insert(0, str(DEPS))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from mahjong.agari import Agari
from mahjong.constants import EAST, SOUTH, WEST, NORTH
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig
from mahjong.shanten import Shanten

from jev_decision import build_prompt, SYSTEM
from safety_core import build_safety_facts, common_safe_tiles, dora_from_indicator

WINDS = [EAST, SOUTH, WEST, NORTH]
WIND_CODE = ['東', '南', '西', '北']
SEAT_NAMES = ['下家', '对面', '上家']


def kind_of(tile_id):
    return tile_id // 4


def kind_to_code(k):
    if k < 27:
        return '%d%s' % (k % 9 + 1, 'mps'[k // 9])
    return '%dz' % (k - 26)


def code_to_kind(code):
    if code.endswith('z'):
        return 26 + int(code[0])
    return 'mps'.index(code[1]) * 9 + int(code[0]) - 1


def counts34(tile_ids):
    c = [0] * 34
    for t in tile_ids:
        c[t // 4] += 1
    return c


def shanten(tiles):
    return Shanten.calculate_shanten(counts34(tiles))


class Game:
    def __init__(self, rng, policies, events=None):
        self.rng = rng
        self.policies = policies          # 每座位一个 policy
        self.events = events              # list，桌面模拟用逐步事件流
        self.wall = list(range(136))
        rng.shuffle(self.wall)
        self.hands = [sorted(self.wall.pop() for _ in range(13)) for _ in range(4)]
        self.rivers = [[] for _ in range(4)]
        self.riichi = [None] * 4           # 宣言巡目
        self.indicator = self.wall.pop()   # 宝牌指示牌（真实 tile id）
        self.dora_kind = (kind_of(self.indicator) + 1) % 9 if kind_of(self.indicator) < 27 \
            else (27 + (kind_of(self.indicator) - 27 + 1) % 4 if kind_of(self.indicator) <= 30
                  else 31 + (kind_of(self.indicator) - 31 + 1) % 3)
        self.scores = [25000] * 4
        self.stick_pool = 0               # 立直供托
        self.turn = 0
        self.turn_count = 0
        self.drawn = None
        self.result = None

    # ---------- 判定 ----------
    def visible_counts(self):
        s = [0] * 34
        for r in self.rivers:
            for t in r:
                s[t // 4] += 1
        return s

    def decision_counts(self, p):
        s = self.visible_counts()
        for t in self.hands[p]:
            s[t // 4] += 1
        if self.drawn is not None:
            s[self.drawn // 4] += 1
        return s

    def all_counts(self):
        s = self.visible_counts()
        for h in self.hands:
            for t in h:
                s[t // 4] += 1
        return s

    def _config(self, p, tsumo):
        return HandConfig(is_tsumo=tsumo, is_riichi=self.riichi[p] is not None,
                          player_wind=WINDS[p], round_wind=EAST)

    def value_hand(self, p, win_tile, tsumo):
        """有役返回 HandResponse，否则 None。库要求 tiles 含和牌张（14张）。"""
        resp = HandCalculator.estimate_hand_value(
            self.hands[p] + [win_tile], win_tile,
            dora_indicators=[self.indicator], config=self._config(p, tsumo))
        if resp is None or getattr(resp, 'error', None):
            return None
        return resp

    # ---------- 事件流 ----------
    def snapshot(self):
        return {'hands': [[kind_to_code(kind_of(t)) for t in h] for h in self.hands],
                'rivers': [[kind_to_code(kind_of(t)) for t in r] for r in self.rivers],
                'riichi': [x is not None for x in self.riichi],
                'scores': self.scores,
                'drawn': (kind_to_code(kind_of(self.drawn)) if self.drawn is not None else None)}

    def emit(self, ev):
        if self.events is not None:
            ev.update(turn=self.turn_count, seat=self.turn,
                      wall=len(self.wall), dora=kind_to_code(kind_of(self.indicator)),
                      sticks=self.stick_pool, **self.snapshot())
            self.events.append(ev)

    # ---------- 流程 ----------
    def play(self):
        p = 0
        while True:
            if not self.wall:
                self._end_draw()
                break
            self.drawn = self.wall.pop()
            self.turn = p
            self.turn_count += 1
            t = self.drawn
            self.emit({'t': 'draw', 'tile': kind_to_code(kind_of(t))})
            if Agari.is_agari(counts34(self.hands[p] + [t])):
                resp = self.value_hand(p, t, tsumo=True)
                if resp is not None:
                    self.emit({'t': 'tsumo', 'winner': p, 'han': resp.han, 'fu': resp.fu})
                    self._win_tsumo(p, t, resp)
                    break
            action = ('discard', t) if self.riichi[p] is not None \
                else self.policies[p].decide(self, p, sorted(self.hands[p] + [t]))
            kind, tile = action
            tsumogiri = (tile == self.drawn)
            # 落子
            if tile != self.drawn:
                self.hands[p].remove(tile)
                self.hands[p].append(self.drawn)
                self.hands[p].sort()
            self.drawn = None
            self.rivers[p].append(tile)
            self.emit({'t': 'discard', 'tile': kind_to_code(kind_of(tile)),
                       'tsumogiri': tsumogiri})
            # 统一立直 wrapper（所有策略同规则）：打完后听牌、非振听、点数足够
            if (self.riichi[p] is None and self.scores[p] >= 1000 and self.wall
                    and shanten(self.hands[p]) == 0):
                waits = [k for k in range(34)
                         if Agari.is_agari(counts34(self.hands[p] + [4 * k]))]
                if waits and not any(any(kind_of(r) == k for r in self.rivers[p])
                                     for k in waits):
                    self.riichi[p] = self.turn_count
                    self.scores[p] -= 1000
                    self.stick_pool += 1000
                    self.emit({'t': 'riichi', 'waits': [kind_to_code(k) for k in waits]})
            # 荣和检查（逆时针，含立直家）
            winner = None
            for off in range(1, 4):
                s = (p + off) % 4
                if Agari.is_agari(counts34(self.hands[s] + [tile])):
                    if any(kind_of(x) == kind_of(tile) for x in self.rivers[s]):
                        continue  # 振听
                    resp = self.value_hand(s, tile, tsumo=False)
                    if resp is not None:
                        winner = s
                        break
            if winner is not None:
                self._win_ron(winner, tile, p)
                break
            p = (p + 1) % 4
        self.result['scores'] = self.scores
        self.result['riichi_seats'] = [i for i, x in enumerate(self.riichi) if x is not None]
        self.result['turns'] = self.turn_count
        return self.result

    def _win_tsumo(self, p, tile, resp):
        main, add = resp.cost['main'], resp.cost.get('additional') or 0
        if p == 0:                      # 庄家自摸：三家各付 main（==additional）
            each = main
            self.scores[p] += each * 3
            for q in range(1, 4):
                self.scores[q] -= each
        else:                           # 闲家自摸：庄家付 main，两闲家各付 additional
            self.scores[p] += main + 2 * add
            self.scores[0] -= main
            for q in range(1, 4):
                if q != p:
                    self.scores[q] -= add
        self.scores[p] += self.stick_pool
        self.stick_pool = 0
        self.result = {'winner': p, 'tsumo': True, 'from': None,
                       'han': resp.han, 'fu': resp.fu, 'win_tile': kind_to_code(kind_of(tile))}

    def _win_ron(self, p, tile, from_p):
        resp = self.value_hand(p, tile, tsumo=False)
        main = resp.cost['main']
        self.scores[p] += main + self.stick_pool
        self.stick_pool = 0
        self.scores[from_p] -= main
        self.result = {'winner': p, 'tsumo': False, 'from': from_p,
                       'han': resp.han, 'fu': resp.fu,
                       'win_tile': kind_to_code(kind_of(tile))}
        self.turn = p
        self.emit({'t': 'ron', 'winner': p, 'from': from_p, 'han': resp.han,
                   'fu': resp.fu, 'win_tile': kind_to_code(kind_of(tile))})

    def _end_draw(self):
        tp = [shanten(self.hands[p]) == 0 for p in range(4)]
        n = sum(tp)
        if n:
            gain = 3000 // n
            for p in range(4):
                self.scores[p] += gain if tp[p] else -1000
        self.result = {'winner': None, 'tsumo': None, 'from': None,
                       'tenpai': tp}
        self.emit({'t': 'exhaustive', 'tenpai': tp})


# ---------- 内置策略 ----------
class RandomPolicy:
    def decide(self, game, p, hand14):
        return ('discard', game.rng.choice(hand14))


class EffPolicy:
    def decide(self, game, p, hand14):
        seen = game.decision_counts(p)
        best = None
        for tile in sorted(set(hand14)):
            t = list(hand14)
            t.remove(tile)
            c = counts34(t)
            sh = Shanten.calculate_shanten(list(c))
            u = 0
            for k in range(34):
                left = 4 - seen[k]
                if left <= 0 or c[k] >= 4:
                    continue
                c2 = list(c)
                c2[k] += 1
                if Shanten.calculate_shanten(c2) < sh:
                    u += left
            key = (sh, -u, tile)
            if best is None or key < best[0]:
                best = (key, tile)
        return ('discard', best[1])


def candidate_metas(game, hand14, p):
    """按去重牌码构造候选 + 向听/进张核算（与生产 calc 语义一致）。
    seen 只含真实可见信息（自家手牌+牌河），两臂统一口径。"""
    seen = game.decision_counts(p)
    codes = []
    for t in hand14:
        c = kind_to_code(kind_of(t))
        if c not in codes:
            codes.append(c)
    metas = []
    for c in codes:
        k = code_to_kind(c)
        t13 = list(hand14)
        t13.pop(next(i for i, x in enumerate(t13) if kind_of(x) == k))
        cc = counts34(t13)
        sh = Shanten.calculate_shanten(list(cc))
        u = 0
        for kk in range(34):
            left = 4 - seen[kk]
            if left <= 0 or cc[kk] >= 4:
                continue
            c2 = list(cc)
            c2[kk] += 1
            if Shanten.calculate_shanten(c2) < sh:
                u += left
        metas.append({'tile': c, 'shanten': sh, 'ukeire': u})
    return metas


def eff_fallback(metas):
    return min(metas, key=lambda m: (m['shanten'], -m['ukeire']))['tile']


# ---------- HTTP 模型策略 ----------
class HttpPolicy:
    """受限单 token 裁决；立直由引擎统一宣告（隔离弃牌质量这一训练目标）。"""

    def __init__(self, url, model_name='mahjong-human-4b'):
        self.url = url
        self.model_name = model_name
        self.calls = 0
        self.fallbacks = 0

    def decide(self, game, p, hand14):
        metas = candidate_metas(game, hand14, p)
        verified = [m['tile'] for m in metas]
        calculations = {'shanten': min(m['shanten'] for m in metas), 'candidates': metas}
        evidence = self.build_evidence(game, p, verified)
        prompt = build_prompt(verified, calculations, evidence, verified)
        allowed_ids = [32 + i for i in range(len(verified))]
        payload = {'model': self.model_name,
                   'messages': [{'role': 'system', 'content': SYSTEM},
                                {'role': 'user', 'content': prompt}],
                   'stream': False, 'max_tokens': 1,
                   'logprobs': True, 'top_logprobs': len(allowed_ids),
                   'allowed_token_ids': allowed_ids}
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
        self.calls += 1
        idx = None
        try:
            reply = json.loads(urllib.request.urlopen(req, timeout=120).read())
            got = (reply['choices'][0]['message']['content'] or '').strip().upper()
            if 'A' <= got <= 'N':
                j = ord(got) - 65
                if 0 <= j < len(verified):
                    idx = j
        except Exception:
            idx = None
        if idx is None:
            self.fallbacks += 1
            idx = verified.index(eff_fallback(metas))
        return ('discard', self.tile_of(hand14, verified[idx]))

    @staticmethod
    def build_evidence(game, p, verified):
        rel = {}
        for off in range(1, 4):
            q = (p + off) % 4
            rel[SEAT_NAMES[off - 1]] = {
                'tiles': [kind_to_code(kind_of(t)) for t in game.rivers[q]],
                'riichi': game.riichi[q] is not None}
        rivers = {name: v['tiles'] for name, v in rel.items()}
        riichi_map = {name: v['riichi'] for name, v in rel.items()}
        ind = kind_to_code(kind_of(game.indicator))
        evidence = {
            'rivers': {k: [{'name': x} for x in v] for k, v in rivers.items()},
            'riichi': riichi_map,
            'dora_indicators': [ind],
            'dora_tiles': [dora_from_indicator(ind)],
            'round': '東',
            'self_wind': WIND_CODE[p],
            'remaining': len(game.wall),
        }
        facts = build_safety_facts(rivers, riichi_map, '東', WIND_CODE[p])
        evidence['safety_facts'] = facts
        active = [s for s, on in riichi_map.items() if on]
        if active:
            common = common_safe_tiles(facts, active, verified)
            if common:
                evidence['common_safe_for_all_riichi'] = common
            safe_union = set()
            for seat in active:
                for key in ('现物', '筋', '两筋'):
                    safe_union |= set((facts.get(key) or {}).get(seat) or [])
            unsafe = [c for c in verified if c not in safe_union]
            if unsafe:
                evidence['unsafe_hand_tiles'] = unsafe
        return evidence

    @staticmethod
    def tile_of(hand14, code):
        k = code_to_kind(code)
        return next(t for t in hand14 if kind_of(t) == k)


POLICY_BY_SEAT = None


def make_policy(spec):
    name, _, arg = spec.partition('=')
    if name == 'http':
        host, port = arg.rsplit(':', 1)
        return HttpPolicy('http://%s:%s/v1/chat/completions' % (host, port))
    if name == 'eff':
        return EffPolicy()
    return RandomPolicy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--arm', action='append', default=[],
                    help='arm 规格：random / eff / http=host:port')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    arms = [make_policy(s) for s in (args.arm or ['random', 'eff'])]
    rng = random.Random(args.seed)
    fh = open(args.out, 'w', encoding='utf-8')
    events_path = args.out + '.events.jsonl'
    fe = open(events_path, 'w', encoding='utf-8')
    stats = [{'seat_hands': 0, 'wins': 0, 'tsumo': 0, 'ron': 0, 'dealins': 0,
              'net': 0, 'riichi': 0, 'places': []} for _ in arms]

    n = len(arms)
    for r in range(args.rounds):
        offset = r % 4
        if n == 2:
            pols = [arms[(offset + (i % 2)) % 2] for i in range(4)]
        else:
            pols = [arms[(offset + i) % n] for i in range(4)]
        events = []
        res = Game(rng, pols, events=events).play()
        seat_arm = [arms.index(p) if p in arms else -1 for p in pols]
        for ev in events:
            fe.write(json.dumps({'round': r, 'seat_arm': seat_arm,
                                 **ev}, ensure_ascii=False) + '\n')
        fe.flush()
        order = sorted(range(4), key=lambda x: -res['scores'][x])
        place = {p: order.index(p) + 1 for p in range(4)}
        for i, a in enumerate(arms):
            st = stats[i]
            for s in range(4):
                if pols[s] is not a:
                    continue
                st['seat_hands'] += 1
                st['net'] += res['scores'][s] - 25000
                st['places'].append(place[s])
                if s in res.get('riichi_seats', []):
                    st['riichi'] += 1
                if res['winner'] == s:
                    st['wins'] += 1
                    st['tsumo'] += 1 if res['tsumo'] else 0
                if res['from'] == s:
                    st['dealins'] += 1
        fh.write(json.dumps({'round': r, 'offset': offset,
                             'seat_arm': [arms.index(p) if p in arms else -1 for p in pols],
                             'res': res}, ensure_ascii=False) + '\n')
        fh.flush()
        # 每局都打印累计快照，供外部实时读取可视化
        print('[%d/%d] ' % (r + 1, args.rounds) + ' | '.join(
            'A%d 和%.1f%% 铳%.1f%% 名%.2f 净%+.0f' % (
                i, 100 * st2['wins'] / max(1, st2['seat_hands']),
                100 * st2['dealins'] / max(1, st2['seat_hands']),
                (sum(st2['places']) / len(st2['places'])) if st2['places'] else 0,
                st2['net'] / max(1, st2['seat_hands']))
            for i, st2 in enumerate(stats)), flush=True)
    fh.close()
    fe.close()

    summary = []
    for i, st in enumerate(stats):
        h = max(1, st['seat_hands'])
        summary.append({'arm': args.arm[i] if i < len(args.arm) else 'random',
                        'seat_hands': st['seat_hands'],
                        'win_rate': st['wins'] / h, 'dealin_rate': st['dealins'] / h,
                        'riichi_rate': st['riichi'] / h,
                        'avg_place': sum(st['places']) / len(st['places']),
                        'first_rate': sum(1 for x in st['places'] if x == 1) / len(st['places']),
                        'avg_net': st['net'] / h})
    json.dump(summary, open(args.out + '.summary.json', 'w', encoding='utf-8'), indent=1)
    print('===== SUMMARY =====')
    for s in summary:
        print('%s: 和了%.1f%% 放铳%.1f%% 立直%.1f%% 名次%.2f 首位%.1f%% 净%+.0f (n=%d seat半庄)' % (
            s['arm'], 100 * s['win_rate'], 100 * s['dealin_rate'], 100 * s['riichi_rate'],
            s['avg_place'], 100 * s['first_rate'], s['avg_net'], s['seat_hands']))


if __name__ == '__main__':
    main()
