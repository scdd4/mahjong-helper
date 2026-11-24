"""四人麻将 self-play 模拟器 v2：真实对局胜率验证（含副露：吃/碰）。

规则范围（所有策略吃同一亏，对比公平）：
- 摸打 + 立直 + 门前清和牌 + 荣和 + 吃/碰（不做杠；岭上/枪杠/海底/一发略）。
- 和牌判定/点数：项目自带 mahjong 库 HandCalculator（副露后必须有役才能和，库校验）。
- 立直后锁手：自摸和了，否则摸切；门清未副露才能宣言。
- 振听：自家牌河有同种则不能荣和。
- 统一副露宣告（程序判断，两臂同规）：和>碰>吃；碰/吃=向听改善，或役牌碰不恶化向听。
  模型只裁决弃牌——与生产架构一致（计算外包 + 受限裁决）。
- 流局听牌罚符：听牌家收 3000/n，未听每家付 1000。立直棒供托归和了者。

策略接口：policy.decide(game, p, hand14) -> ('discard', tile_id)
内置：random / eff（向听+进张贪心）/ http（受限单 token 模型裁决）。

用法（sine）：
  venv/bin/python -u selfplay_sim.py --rounds 170 --seed 901 \
      --arm http=127.0.0.1:8181 --arm eff --out shard0.jsonl
"""
import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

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
from mahjong.meld import Meld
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


def shanten_counts(c34):
    return Shanten.calculate_shanten(list(c34))


class Game:
    def __init__(self, rng, policies, events=None):
        self.rng = rng
        self.policies = policies
        self.events = events
        self.wall = list(range(136))
        rng.shuffle(self.wall)
        self.hands = [sorted(self.wall.pop() for _ in range(13)) for _ in range(4)]
        self.melds = [[] for _ in range(4)]        # (mtype, [tile_ids], from_seat)
        self.rivers = [[] for _ in range(4)]
        self.riichi = [None] * 4
        self.indicator = self.wall.pop()
        self.scores = [25000] * 4
        self.stick_pool = 0
        self.turn = 0
        self.turn_count = 0
        self.drawn = None
        self.result = None
        self.seat_of_turn = 0

    # ---------- 判定 ----------
    def meld_tiles(self, p):
        out = []
        for _, tiles, _ in self.melds[p]:
            out.extend(tiles)
        return out

    def full_counts(self, p, extra=None):
        c = counts34(self.hands[p] + self.meld_tiles(p))
        if extra is not None:
            c[extra // 4] += 1
        return c

    def visible_counts(self):
        s = [0] * 34
        for r in self.rivers:
            for t in r:
                s[t // 4] += 1
        return s

    def decision_counts(self, p):
        """策略可见信息：自家手牌(含副露)+全部牌河。两臂同口径。"""
        s = self.visible_counts()
        for t in self.hands[p] + self.meld_tiles(p):
            s[t // 4] += 1
        return s

    def shanten(self, p, extra=None):
        return shanten_counts(self.full_counts(p, extra))

    def _config(self, p, tsumo):
        return HandConfig(is_tsumo=tsumo, is_riichi=self.riichi[p] is not None,
                          player_wind=WINDS[p], round_wind=EAST)

    def value_hand(self, p, win_tile, tsumo):
        """有役返回 HandResponse，否则 None。tiles 需含和牌张与副露张。"""
        tiles = self.hands[p] + self.meld_tiles(p) + [win_tile]
        meld_objs = [Meld(meld_type=mt, tiles=tl, who=p, from_who=fs, opened=True)
                     for mt, tl, fs in self.melds[p]]
        resp = HandCalculator.estimate_hand_value(
            tiles, win_tile, melds=meld_objs,
            dora_indicators=[self.indicator], config=self._config(p, tsumo))
        if resp is None or getattr(resp, 'error', None):
            return None
        return resp

    def dora_kind(self):
        k = kind_of(self.indicator)
        if k < 27:
            return (k // 9) * 9 + (k % 9 + 1) % 9
        if k <= 30:
            return 27 + (k - 27 + 1) % 4
        return 31 + (k - 31 + 1) % 3

    def is_yakuhai(self, k):
        return (k in (31, 32, 33) or k == 27 + self.seat_of_turn
                or k == 27 or k == self.dora_kind())

    def can_ron(self, p, tile):
        if any(kind_of(t) == kind_of(tile) for t in self.rivers[p]):
            return False  # 振听
        if not Agari.is_agari(self.full_counts(p, extra=tile)):
            return False
        return self.value_hand(p, tile, tsumo=False) is not None

    # ---------- 事件流 ----------
    def snapshot(self):
        return {'hands': [[kind_to_code(kind_of(t)) for t in h] for h in self.hands],
                'melds': [[{'t': mt, 'tiles': [kind_to_code(kind_of(x)) for x in tl],
                            'from': fs} for mt, tl, fs in m] for m in self.melds],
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

    # ---------- 副露宣告（统一程序规则，两臂同规） ----------
    def _hand_wo(self, hand, k, n):
        removed = 0
        out = []
        for t in hand:
            if kind_of(t) == k and removed < n:
                removed += 1
                continue
            out.append(t)
        return out

    def claim_pon(self, q, tile):
        c = counts34(self.hands[q])
        k = kind_of(tile)
        if c[k] < 2:
            return False
        cur = self.shanten(q)
        rest13 = self._hand_wo(self.hands[q], k, 2)   # 拿掉两张后的 11 张
        best = None
        for drop in set(rest13):
            r = list(rest13)
            r.remove(drop)
            cc = counts34(r)
            cc[k] += 3
            s2 = shanten_counts(cc)
            if best is None or s2 < best:
                best = s2
        if best is None:
            return False
        # 保守副露纪律：役牌碰（得役）或碰后直接听牌（best==0）才碰。
        # 单纯"向听改善"会让牌河全是副露、流局率飙到 60%，失真严重。
        return self.is_yakuhai(k) or best == 0

    def claim_chi(self, q, tile):
        """返回最优组合（2 个 kind），或 None。"""
        k = kind_of(tile)
        if k >= 27:
            return None
        suit, num = k // 9, k % 9
        opts = []
        for combo in ((num - 2, num - 1), (num - 1, num + 1), (num + 1, num + 2)):
            if all(0 <= x <= 8 for x in combo):
                need = [suit * 9 + x for x in combo]
                c = counts34(self.hands[q])
                if all(c[n] >= 1 for n in need):
                    opts.append(need)
        if not opts:
            return None
        cur = self.shanten(q)
        best_sh = None
        best_opt = None
        for need in opts:
            used = set()
            rest = []
            taken = []
            for n in need:
                idx = next(i for i, x in enumerate(self.hands[q])
                           if kind_of(x) == n and i not in used)
                used.add(idx)
            rest = [x for i, x in enumerate(self.hands[q]) if i not in used]
            for drop in set(rest):
                r = list(rest)
                r.remove(drop)
                cc = counts34(r)
                cc[k] += 1
                for n in need:
                    cc[n] += 1
                s2 = shanten_counts(cc)
                if best_sh is None or s2 < best_sh:
                    best_sh, best_opt = s2, need
        if best_sh is None:
            return None
        # 保守纪律：吃后直接听牌才吃（无役牌概念），避免无目的乱吃打碎手牌
        return best_opt if best_sh == 0 else None

    def find_claim(self, from_p, tile):
        for off in range(1, 4):
            q = (from_p + off) % 4
            if self.can_ron(q, tile):
                return ('ron', q, None)
        for off in range(1, 4):
            q = (from_p + off) % 4
            if self.riichi[q] is None and self.claim_pon(q, tile):
                return ('pon', q, None)
        q = (from_p + 1) % 4
        if self.riichi[q] is None:
            combo = self.claim_chi(q, tile)
            if combo:
                return ('chi', q, combo)
        return None

    # ---------- 流程 ----------
    def play(self):
        p = 0
        while True:
            if not self.wall:
                self._end_draw()
                return self._finish()
            self.drawn = self.wall.pop()
            self.turn = p
            self.seat_of_turn = p
            self.turn_count += 1
            t = self.drawn
            self.emit({'t': 'draw', 'tile': kind_to_code(kind_of(t))})
            # 自摸
            if Agari.is_agari(self.full_counts(p, extra=t)):
                resp = self.value_hand(p, t, tsumo=True)
                if resp is not None:
                    self._win_tsumo(p, t, resp)
                    return self._finish()
            # 弃牌循环（副露换手后继续由副露家出牌）
            while True:
                if self.riichi[p] is not None:
                    tile = self.drawn if self.drawn is not None else self.hands[p][-1]
                else:
                    hand14 = self.hands[p] + ([self.drawn] if self.drawn is not None else [])
                    _, tile = self.policies[p].decide(self, p, sorted(hand14))
                # 落子
                if self.drawn is not None and tile == self.drawn:
                    self.drawn = None
                else:
                    self.hands[p].remove(tile)
                    if self.drawn is not None:
                        self.hands[p].append(self.drawn)
                        self.drawn = None
                    self.hands[p].sort()
                self.rivers[p].append(tile)
                self.emit({'t': 'discard', 'tile': kind_to_code(kind_of(tile))})
                self.try_riichi(p)
                claim = self.find_claim(p, tile)
                if claim is None:
                    break
                ctype, q, combo = claim
                if ctype == 'ron':
                    self.turn = q
                    self._win_ron(q, tile, p)
                    return self._finish()
                k = kind_of(tile)
                self.rivers[p].pop()          # 被叫走，离开牌河
                if ctype == 'pon':
                    two = [x for x in self.hands[q] if kind_of(x) == k][:2]
                    for x in two:
                        self.hands[q].remove(x)
                    self.melds[q].append(('pon', sorted(two + [tile]), p))
                else:
                    used = set()
                    picks = []
                    for n in combo:
                        idx = next(i for i, x in enumerate(self.hands[q])
                                   if kind_of(x) == n and i not in used)
                        used.add(idx)
                        picks.append(self.hands[q][idx])
                    self.hands[q] = [x for i, x in enumerate(self.hands[q]) if i not in used]
                    self.melds[q].append(('chi', sorted(picks + [tile]), p))
                self.turn = q
                self.seat_of_turn = q
                self.emit({'t': ctype, 'seat': q, 'tile': kind_to_code(k)})
                p = q
            p = (p + 1) % 4

    def try_riichi(self, p):
        if (self.riichi[p] is None and not self.melds[p] and self.scores[p] >= 1000
                and self.wall and self.shanten(p) == 0):
            waits = [k for k in range(34)
                     if Agari.is_agari(self.full_counts(p, extra=4 * k))]
            if waits and not any(any(kind_of(r) == k for r in self.rivers[p]) for k in waits):
                self.riichi[p] = self.turn_count
                self.scores[p] -= 1000
                self.stick_pool += 1000
                self.emit({'t': 'riichi', 'waits': [kind_to_code(k) for k in waits]})

    def _win_tsumo(self, p, tile, resp):
        main, add = resp.cost['main'], resp.cost.get('additional') or 0
        if p == 0:
            self.scores[p] += main * 3
            for q in range(1, 4):
                self.scores[q] -= main
        else:
            self.scores[p] += main + 2 * add
            self.scores[0] -= main
            for q in range(1, 4):
                if q != p:
                    self.scores[q] -= add
        self.scores[p] += self.stick_pool
        self.stick_pool = 0
        self.result = {'winner': p, 'tsumo': True, 'from': None,
                       'han': resp.han, 'fu': resp.fu,
                       'win_tile': kind_to_code(kind_of(tile))}
        self.turn = p
        self.emit({'t': 'tsumo', 'winner': p, 'han': resp.han, 'fu': resp.fu})

    def _win_ron(self, p, tile, from_p):
        resp = self.value_hand(p, tile, tsumo=False)
        main = resp.cost['main']
        self.scores[p] += main + self.stick_pool
        self.stick_pool = 0
        self.scores[from_p] -= main
        self.result = {'winner': p, 'tsumo': False, 'from': from_p,
                       'han': resp.han, 'fu': resp.fu,
                       'win_tile': kind_to_code(kind_of(tile))}
        self.emit({'t': 'ron', 'winner': p, 'from': from_p, 'han': resp.han,
                   'fu': resp.fu, 'win_tile': kind_to_code(kind_of(tile))})

    def _end_draw(self):
        tp = [self.shanten(p) == 0 for p in range(4)]
        n = sum(tp)
        if 0 < n < 4:
            gain = 3000 // n          # 每个听牌家所得
            pay = 3000 // (4 - n)     # 每个未听家所付（恒零和）
            for p in range(4):
                self.scores[p] += gain if tp[p] else -pay
        if self.stick_pool:
            # 独立半庄流局：供托退还给仍在立直状态的玩家（真实规则为留局，此处保零和）
            holders = [i for i, x in enumerate(self.riichi) if x is not None]
            if not holders:
                holders = [0]
            share = self.stick_pool // len(holders)
            for i in holders:
                self.scores[i] += share
            self.scores[holders[0]] += self.stick_pool - share * len(holders)
            self.stick_pool = 0
        self.result = {'winner': None, 'tsumo': None, 'from': None, 'tenpai': tp}
        self.emit({'t': 'exhaustive', 'tenpai': tp})

    def _finish(self):
        self.result['scores'] = self.scores
        self.result['riichi_seats'] = [i for i, x in enumerate(self.riichi) if x is not None]
        self.result['meld_count'] = [len(m) for m in self.melds]
        self.result['turns'] = self.turn_count
        return self.result


# ---------- 内置策略 ----------
class RandomPolicy:
    def decide(self, game, p, hand14):
        return ('discard', game.rng.choice(hand14))


class EffPolicy:
    def decide(self, game, p, hand14):
        seen = game.decision_counts(p)
        meld_c = counts34(game.meld_tiles(p))
        best = None
        for tile in sorted(set(hand14)):
            t = list(hand14)
            t.remove(tile)
            c = counts34(t)
            for i in range(34):
                c[i] += meld_c[i]
            sh = shanten_counts(c)
            u = 0
            for k in range(34):
                left = 4 - seen[k]
                if left <= 0 or c[k] >= 4:
                    continue
                c2 = list(c)
                c2[k] += 1
                if shanten_counts(c2) < sh:
                    u += left
            key = (sh, -u, tile)
            if best is None or key < best[0]:
                best = (key, tile)
        return ('discard', best[1])


def candidate_metas(game, hand14, p):
    """去重牌码候选 + 向听/进张核算（含副露，两臂同口径可见信息）。"""
    seen = game.decision_counts(p)
    meld_c = counts34(game.meld_tiles(p))
    codes = []
    for t in hand14:
        c = kind_to_code(kind_of(t))
        if c not in codes:
            codes.append(c)
    metas = []
    for c in codes:
        k = code_to_kind(c)
        cc = counts34(hand14)
        cc[k] -= 1
        for i in range(34):
            cc[i] += meld_c[i]
        sh = shanten_counts(cc)
        u = 0
        for kk in range(34):
            left = 4 - seen[kk]
            if left <= 0 or cc[kk] >= 4:
                continue
            c2 = list(cc)
            c2[kk] += 1
            if shanten_counts(c2) < sh:
                u += left
        metas.append({'tile': c, 'shanten': sh, 'ukeire': u})
    return metas


def eff_fallback(metas):
    return min(metas, key=lambda m: (m['shanten'], -m['ukeire']))['tile']


class HttpPolicy:
    """受限单 token 裁决；副露与立直由引擎统一宣告（隔离弃牌质量训练目标）。"""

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
            'melds': {'own': {'groups': [m[0] for m in game.melds[p]]}},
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
    ap.add_argument('--arm', action='append', default=[])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    arms = [make_policy(s) for s in (args.arm or ['random', 'eff'])]
    rng = random.Random(args.seed)
    fh = open(args.out, 'w', encoding='utf-8')
    fe = open(args.out + '.events.jsonl', 'w', encoding='utf-8')
    stats = [{'seat_hands': 0, 'wins': 0, 'tsumo': 0, 'ron': 0, 'dealins': 0,
              'net': 0, 'riichi': 0, 'han_sum': 0, 'melds_own': 0, 'places': []}
             for _ in arms]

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
                st['melds_own'] += res['meld_count'][s]
                if s in res.get('riichi_seats', []):
                    st['riichi'] += 1
                if res['winner'] == s:
                    st['wins'] += 1
                    st['han_sum'] += res.get('han') or 0
                    if res['tsumo']:
                        st['tsumo'] += 1
                    else:
                        st['ron'] += 1
                if res['from'] == s:
                    st['dealins'] += 1
        fh.write(json.dumps({'round': r, 'offset': offset,
                             'seat_arm': seat_arm, 'res': res}, ensure_ascii=False) + '\n')
        fh.flush()
        print('[%d/%d] ' % (r + 1, args.rounds) + ' | '.join(
            'A%d 和%.1f%% 铳%.1f%% 名%.2f 净%+.0f 均番%.1f' % (
                i, 100 * st2['wins'] / max(1, st2['seat_hands']),
                100 * st2['dealins'] / max(1, st2['seat_hands']),
                (sum(st2['places']) / len(st2['places'])) if st2['places'] else 0,
                st2['net'] / max(1, st2['seat_hands']),
                st2['han_sum'] / max(1, st2['wins']))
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
                        'tsumo_rate': st['tsumo'] / h, 'ron_rate': st['ron'] / h,
                        'avg_han': st['han_sum'] / max(1, st['wins']),
                        'meld_rate': st['melds_own'] / h,
                        'avg_place': sum(st['places']) / len(st['places']),
                        'first_rate': sum(1 for x in st['places'] if x == 1) / len(st['places']),
                        'avg_net': st['net'] / h})
    json.dump(summary, open(args.out + '.summary.json', 'w', encoding='utf-8'), indent=1)
    print('===== SUMMARY =====')
    for s in summary:
        print('%s: 和了%.1f%%(自摸%.1f%% 荣和%.1f%%) 放铳%.1f%% 立直%.1f%% 副露/局%.2f 均番%.2f 名次%.2f 首位%.1f%% 净%+.0f (n=%d)' % (
            s['arm'], 100 * s['win_rate'], 100 * s['tsumo_rate'], 100 * s['ron_rate'],
            100 * s['dealin_rate'], 100 * s['riichi_rate'], s['meld_rate'], s['avg_han'],
            s['avg_place'], 100 * s['first_rate'], s['avg_net'], s['seat_hands']))


if __name__ == '__main__':
    main()
