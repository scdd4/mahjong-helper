"""麻将多策略对抗生成进化引擎 v3。

与 selfplay_sim 的区别：不再对抗固定算牌器，而是四个策略体（甲乙丙丁）
在同一真人牌谱预训练模型基座上，各持一套可解释参数策略向量，
round-robin 循环赛 → 适应度 → 差分进化 → 下一代，全程监督纠偏。

规则（最全面，mahjong 库 HandCalculator 负责役种/符数/点数）：
  摸打、吃/碰/杠（明杠/暗杠/加杠）、岭上摸牌、杠宝牌、立直+一发、
  振听（自家牌河同种）、赤宝牌(0m/0p/0s)、里宝牌(立直和牌)、
  多家荣和(逆时针最近)、九种九牌流局、流局满贯、本场/供托/连庄。

监督（evolve.py 每代执行）：参数 clamp / 行为红线 / 多样性塌缩 /
适应度回退 / 极端动作检测，超阈值自动回滚并告警。

用法：
  evo_sim.py --gen 0 --rounds 200 --seed 1 --out evo/gen0.jsonl \
      --config evo/config.json --model-url http://127.0.0.1:8181/v1/chat/completions
"""
import argparse
import json
import math
import random
import sys
import time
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
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld
from mahjong.shanten import Shanten

WINDS = [EAST, SOUTH, WEST, NORTH]
WIND_CODE = ['東', '南', '西', '北']
SEAT_NAMES = ['下家', '对面', '上家']

# 策略参数键与范围（进化变量）
PARAM_KEYS = ['attack', 'defense', 'riichi', 'meld', 'big_hand', 'dora', 'risk', 'speed']
PARAM_RANGE = {k: (0.0, 1.0) for k in PARAM_KEYS}
# 四种初始性格：甲乙丙丁（刻意拉开差异，形成对抗生成的起点）
SEEDS_CONFIG = {
    '甲': dict(attack=0.50, defense=0.50, riichi=0.50, meld=0.50,
             big_hand=0.50, dora=0.50, risk=0.50, speed=0.50),   # 均衡
    '乙': dict(attack=0.90, defense=0.15, riichi=0.85, meld=0.75,
             big_hand=0.30, dora=0.70, risk=0.85, speed=0.90),   # 速攻
    '丙': dict(attack=0.20, defense=0.90, riichi=0.45, meld=0.25,
             big_hand=0.60, dora=0.35, risk=0.15, speed=0.30),   # 铁壁
    '丁': dict(attack=0.55, defense=0.45, riichi=0.60, meld=0.40,
             big_hand=0.95, dora=0.85, risk=0.55, speed=0.35),   # 做大牌
}

# 红线（监督用）
RED_LINES = {'win_rate_min': 0.03, 'win_rate_max': 0.60,
             'dealin_max': 0.30, 'riichi_min': 0.02, 'riichi_max': 0.80,
             'meld_per_hand_max': 3.0}


def kind_of(t):
    return t // 4


def kcode(k):
    if k < 27:
        return '%d%s' % (k % 9 + 1, 'mps'[k // 9])
    return '%dz' % (k - 26)


def ccode(code):
    if code.endswith('z'):
        return 26 + int(code[0])
    return 'mps'.index(code[1]) * 9 + int(code[0]) - 1


def counts34(tiles):
    c = [0] * 34
    for t in tiles:
        c[t // 4] += 1
    return c


_VALID_TILE_COUNTS = {1, 2, 4, 5, 7, 8, 10, 11, 13, 14}


def shanten34(c):
    """向听计算：mahjong 库仅接受 1/2/4/5/7/8/10/11/13/14 张（3n+1 或 3n+2）。

    副露手/杠后手牌可能出现非法张数（如 9、12），需折算到最近的合法值：
    - 多于合法值：从数量最多的种类扣除（等价于把副露视为已完成面子）
    - 少于合法值：不补牌（补牌会虚增向听），改用相邻合法张数近似
    """
    c = list(c)
    total = sum(c)
    if total in _VALID_TILE_COUNTS:
        return Shanten.calculate_shanten(c)
    if total == 0:
        return 8
    if total > 14:
        excess = total - 14
        for i in sorted(range(34), key=lambda x: -c[x]):
            take = min(c[i], excess)
            c[i] -= take
            excess -= take
            if excess == 0:
                break
        total = sum(c)
    if total not in _VALID_TILE_COUNTS:
        # 向下取最近合法值（13→11→10→8→7→5→4→2→1）
        target = max(x for x in _VALID_TILE_COUNTS if x < total) if total > 1 else 1
        excess = total - target
        for i in sorted(range(34), key=lambda x: -c[x]):
            take = min(c[i], excess)
            c[i] -= take
            excess -= take
            if excess == 0:
                break
    return Shanten.calculate_shanten(c)


def dora_ind(k, num_indicators=1):
    """宝牌指示牌 k 对应的宝牌种类。"""
    if k < 27:
        return (k // 9) * 9 + (k % 9 + 1) % 9
    if k <= 30:
        return 27 + (k - 27 + 1) % 4
    return 31 + (k - 31 + 1) % 3


class MeldInfo:
    __slots__ = ('mtype', 'tiles', 'from_seat', 'opened')

    def __init__(self, mtype, tiles, from_seat, opened=True):
        self.mtype = mtype
        self.tiles = sorted(tiles)
        self.from_seat = from_seat
        self.opened = opened


class Game:
    """一局半庄（含全规则）。"""

    def __init__(self, rng, seats, policies, honba=0, riichi_sticks=0):
        self.rng = rng
        self.seats = seats             # ['甲','乙','丙','丁'] 座位顺序
        self.policies = policies       # dict name -> Strategy
        self.honba = honba
        self.carry_sticks = riichi_sticks
        self.wall = list(range(136))
        rng.shuffle(self.wall)
        self.hands = [sorted(self.wall.pop() for _ in range(13)) for _ in range(4)]
        self.melds = [[] for _ in range(4)]
        self.rivers = [[] for _ in range(4)]
        self.riichi = [None] * 4        # 宣言巡目
        self.ippatsu = [False] * 4
        self.furiten = [False] * 4      # 永久振听（见逃立直和牌 / 已错过）
        self.temp_furiten = [False] * 4 # 同巡振听（自己摸牌后清除）
        self.nagashi = [True] * 4       # 流局满贯候选：牌河全为自家摸切
        # 宝牌指示牌：开局各翻 1 张（里宝隐藏，立直和牌时才揭示）+ 杠最多 4 张
        self.dora_indicators = [self.wall.pop()]
        self.ura_indicators = [self.wall.pop()]
        self.scores = [25000] * 4
        self.turn = 0
        self.turn_count = 0
        self.drawn = None
        self.result = None
        self.sticks = 0
        self.kan_count = 0

    # ---------- 工具 ----------
    def meld_tiles(self, p):
        out = []
        for m in self.melds[p]:
            out.extend(m.tiles)
        return out

    def full_counts(self, p, extra=None):
        """含副露的全牌计数（用于和牌判定/牌数统计）。"""
        c = counts34(self.hands[p] + self.meld_tiles(p))
        if extra is not None:
            c[extra // 4] += 1
        return c

    def concealed_counts(self, p, extra=None):
        """纯暗牌计数（用于向听/进张计算，库只接受 ≤14 张）。"""
        c = counts34(self.hands[p])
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
        s = self.visible_counts()
        for t in self.hands[p] + self.meld_tiles(p):
            s[t // 4] += 1
        return s

    def shanten(self, p, extra=None):
        # 副露视为已完成面子，库只对暗牌部分算向听（结果等价于总向听）
        if self.melds[p]:
            return shanten34(self.concealed_counts(p, extra)) - len(self.melds[p])
        return shanten34(self.concealed_counts(p, extra))

    def dora_kinds(self):
        return [dora_ind(kind_of(t)) for t in self.dora_indicators]

    def is_yakuhai(self, k, seat=None):
        """役牌判定（三元牌 + 场风东 + 自风）。宝牌不是役，不计入。"""
        if k in (31, 32, 33) or k == EAST:   # 白发中 + 场风东
            return True
        if seat is not None and k == WINDS[seat]:  # 自风
            return True
        return False

    def _config(self, p, tsumo, win_tile=None):
        last = (len(self.wall) == 0)
        return HandConfig(
            is_tsumo=tsumo, is_riichi=self.riichi[p] is not None,
            is_ippatsu=self.ippatsu[p], is_rinshan=getattr(self, '_rinshan', False),
            is_haitei=(tsumo and last), is_houtei=(not tsumo and last),
            player_wind=WINDS[p], round_wind=EAST,
            tsumi_number=self.honba, kyoutaku_number=self.sticks // 1000,
            options=OptionalRules(has_aka_dora=True, has_open_tanyao=False),
        )

    def value_hand(self, p, win_tile, tsumo):
        tiles = self.hands[p] + self.meld_tiles(p) + [win_tile]
        meld_objs = [Meld(meld_type=m.mtype, tiles=m.tiles,
                          who=p, from_who=m.from_seat, opened=m.opened)
                     for m in self.melds[p]]
        ura = list(self.ura_indicators) if self.riichi[p] is not None else []
        try:
            resp = HandCalculator.estimate_hand_value(
                tiles, win_tile, melds=meld_objs,
                dora_indicators=self.dora_indicators,
                ura_dora_indicators=ura, config=self._config(p, tsumo, win_tile))
        except Exception:
            return None
        if resp is None or getattr(resp, 'error', None):
            return None
        return resp

    def can_ron(self, p, tile):
        # 振听三态：永久振听 / 同巡振听 / 自家牌河同种牌振听
        if self.furiten[p] or self.temp_furiten[p]:
            return False
        if any(kind_of(t) == kind_of(tile) for t in self.rivers[p]):
            return False
        if not Agari.is_agari(self.full_counts(p, extra=tile)):
            return False
        return self.value_hand(p, tile, tsumo=False) is not None

    # ---------- 事件 ----------
    def emit(self, events, ev):
        ev.update(turn=self.turn_count, seat=self.turn, wall=len(self.wall),
                  scores=list(self.scores),
                  riichi=[x is not None for x in self.riichi])
        events.append(ev)

    # ---------- 主循环 ----------
    def play(self, events=None):
        events = events if events is not None else []
        p = 0
        self._rinshan = False
        while True:
            if not self.wall:
                self._end_draw(events)
                return self._finish()
            self.drawn = self.wall.pop()
            self.turn = p
            self.turn_count += 1
            self.temp_furiten[p] = False        # 自己摸牌 → 同巡振听解除
            self.emit(events, {'t': 'draw', 'tile': kcode(kind_of(self.drawn))})
            # 自摸和：此时 ippatsu 仍有效 → 立直后首次自摸也算一发
            if Agari.is_agari(self.full_counts(p, extra=self.drawn)):
                resp = self.value_hand(p, self.drawn, tsumo=True)
                if resp is not None:
                    self._win(p, self.drawn, None, True, resp, events)
                    return self._finish()
            # 自摸未成：过这一巡后一发失效（此前他人打牌期间仍可荣和一发）
            if self.riichi[p] is not None:
                self.ippatsu[p] = False
            # 九种九牌流局：自己第一巡（庄家=第1巡，闲家=第2~4巡各自的首次摸牌）、
            # 门清、13 张手牌中幺九牌种类 ≥9。只在首次摸牌时可宣告。
            yaochu = lambda k: k >= 27 or k % 9 == 0 or k % 9 == 8
            first_turn = (p == 0 and self.turn_count == 1) or \
                         (p > 0 and self.turn_count == p + 1)
            k13 = set(kind_of(t) for t in self.hands[p])
            if (first_turn and self.riichi[p] is None and not self.melds[p]
                    and sum(1 for k in k13 if yaochu(k)) >= 9):
                self._end_draw(events, nine_gates=True)
                return self._finish()
            # 弃牌循环（副露换手）
            while True:
                policy = self.policies[self.seats[p]]
                if self.riichi[p] is not None:
                    tile = self.drawn if self.drawn is not None else self.hands[p][-1]
                    action = ('discard', tile)
                else:
                    hand14 = self.hands[p] + ([self.drawn] if self.drawn is not None else [])
                    action = policy.decide(self, p, sorted(hand14))
                kind, tile = action
                # 杠（-policy 主动杠由 decide 返回 ('kan', tile)）
                if kind == 'kan':
                    if self._do_kan(p, tile, events):
                        # 岭上摸牌后需判定岭上自摸（否则岭上牌只能打出，漏和）
                        if self.drawn is not None and \
                                Agari.is_agari(self.full_counts(p, extra=self.drawn)):
                            resp = self.value_hand(p, self.drawn, tsumo=True)
                            if resp is not None:
                                self._win(p, self.drawn, None, True, resp, events)
                                self.result['rinshan'] = True   # 岭上开花标记
                                return self._finish()
                        continue
                    else:
                        kind, tile = 'discard', tile
                # 弃牌（记录是否摸切：流局满贯要求牌河全为摸切且门清）
                tsumogiri = (self.drawn is not None and tile == self.drawn)
                if tsumogiri:
                    self.drawn = None
                else:
                    self.hands[p].remove(tile)
                    if self.drawn is not None:
                        self.hands[p].append(self.drawn)
                        self.drawn = None
                    self.hands[p].sort()
                if not tsumogiri or self.melds[p]:
                    self.nagashi[p] = False      # 手切或已副露 → 流局满贯资格失效
                if self._rinshan:
                    self._rinshan = False        # 岭上牌已打出：后续自摸不再是岭上
                self.rivers[p].append(tile)
                self.emit(events, {'t': 'discard', 'tile': kcode(kind_of(tile))})
                self.try_riichi(p, events)
                claim = self.find_claim(p, tile)
                if claim is None:
                    break
                ctype, q, combo = claim
                if ctype == 'ron':
                    resp = self.value_hand(q, tile, tsumo=False)
                    self._win(q, tile, p, False, resp, events)
                    return self._finish()
                # 吃/碰/明杠
                self.rivers[p].pop()
                k = kind_of(tile)
                if ctype == 'pon':
                    two = [x for x in self.hands[q] if kind_of(x) == k][:2]
                    for x in two:
                        self.hands[q].remove(x)
                    self.melds[q].append(MeldInfo('pon', two + [tile], p))
                elif ctype == 'chi':
                    used, picks = set(), []
                    for n in combo:
                        idx = next(i for i, x in enumerate(self.hands[q])
                                   if kind_of(x) == n and i not in used)
                        used.add(idx)
                        picks.append(self.hands[q][idx])
                    self.hands[q] = [x for i, x in enumerate(self.hands[q]) if i not in used]
                    self.melds[q].append(MeldInfo('chi', picks + [tile], p))
                elif ctype == 'kan':
                    three = [x for x in self.hands[q] if kind_of(x) == k][:3]
                    for x in three:
                        self.hands[q].remove(x)
                    self.melds[q].append(MeldInfo('kan', three + [tile], p, opened=True))
                    self._after_kan(q, events)
                    # 明杠岭上自摸判定（与主动杠一致）
                    if self.drawn is not None and \
                            Agari.is_agari(self.full_counts(q, extra=self.drawn)):
                        resp = self.value_hand(q, self.drawn, tsumo=True)
                        if resp is not None:
                            self._win(q, self.drawn, None, True, resp, events)
                            self.result['rinshan'] = True
                            return self._finish()
                # 一发在任何人鸣牌后失效（标准规则），包括立直者本人未鸣牌的情况
                for z in range(4):
                    self.ippatsu[z] = False
                self.turn = q
                p = q
                self.emit(events, {'t': ctype, 'seat': q, 'tile': kcode(k)})
            p = (p + 1) % 4

    def _do_kan(self, p, tile, events):
        """暗杠/加杠。成功返回 True（继续该家出牌，摸岭上牌）。

        关键：策略传入的 tile 可能来自刚摸的牌（self.drawn，不在 hands 里），
        因此候选池必须 = 手牌 + 摸牌；杠后把未用掉的摸牌退回手牌再摸岭上。
        """
        k = kind_of(tile)
        pool = list(self.hands[p])
        drawn_in_pool = self.drawn is not None and kind_of(self.drawn) == k
        if drawn_in_pool:
            pool.append(self.drawn)
        # 暗杠：四张同种
        four = [x for x in pool if kind_of(x) == k]
        if len(four) == 4:
            for x in four:
                if x in self.hands[p]:
                    self.hands[p].remove(x)
            if not drawn_in_pool and self.drawn is not None:
                self.hands[p].append(self.drawn)   # 摸牌未用于杠：退回手牌
            self.hands[p].sort()
            self.drawn = None
            self.melds[p].append(MeldInfo('kan', four, p, opened=False))
            self.emit(events, {'t': 'ankan', 'tile': kcode(k)})
            self._after_kan(p, events)
            return True
        # 加杠：已有碰 + 第四张
        for m in self.melds[p]:
            if m.mtype == 'pon' and kind_of(m.tiles[0]) == k:
                x = next((t for t in pool if kind_of(t) == k), None)
                if x is not None:
                    if x in self.hands[p]:
                        self.hands[p].remove(x)
                    if not drawn_in_pool and self.drawn is not None:
                        self.hands[p].append(self.drawn)
                    self.hands[p].sort()
                    self.drawn = None
                    m.mtype = 'shouminkan'
                    m.tiles = sorted(m.tiles + [x])
                    self.emit(events, {'t': 'shouminkan', 'tile': kcode(k)})
                    self._after_kan(p, events)
                    return True
        return False

    def _after_kan(self, p, events):
        self.kan_count += 1
        for z in range(4):
            self.ippatsu[z] = False       # 杠同样打断一发
        if self.wall:
            self.dora_indicators.append(self.wall.pop())
            if self.wall:
                self.ura_indicators.append(self.wall.pop())   # 墙空不追加伪指示牌
            self.drawn = self.wall.pop() if self.wall else None
            self._rinshan = True
            self._rinshan_seat = p
            if self.drawn is not None:
                self.emit(events, {'t': 'rinshan', 'tile': kcode(kind_of(self.drawn))})

    def try_riichi(self, p, events):
        if (self.riichi[p] is None and not self.melds[p] and self.scores[p] >= 1000
                and self.wall and self.shanten(p) == 0):
            waits = [k for k in range(34)
                     if Agari.is_agari(self.full_counts(p, extra=4 * k))]
            if waits and not any(kind_of(r) == k for r in self.rivers[p] for k in waits):
                self.riichi[p] = self.turn_count
                self.ippatsu[p] = True
                self.scores[p] -= 1000
                self.sticks += 1000
                self.emit(events, {'t': 'riichi', 'waits': [kcode(k) for k in waits]})

    def claim_pon(self, q, tile):
        k = kind_of(tile)
        c = counts34(self.hands[q])
        if c[k] < 2:
            return False
        cur = self.shanten(q)
        rest = self._hand_wo(self.hands[q], k, 2)
        best = None
        for drop in set(rest):
            r = list(rest)
            r.remove(drop)
            cc = counts34(r)
            cc[k] += 3
            s2 = shanten34(cc)
            if best is None or s2 < best:
                best = s2
        pol = self.policies[self.seats[q]]
        v = pol.params['meld']
        return (self.is_yakuhai(k, q) and v > 0.2) or (best == 0 and v > 0.35)

    @staticmethod
    def _hand_wo(hand, k, n):
        out, removed = [], 0
        for t in hand:
            if kind_of(t) == k and removed < n:
                removed += 1
                continue
            out.append(t)
        return out

    def claim_chi(self, q, tile):
        k = kind_of(tile)
        if k >= 27:
            return None
        suit, num = k // 9, k % 9
        opts = []
        for combo in ((num - 2, num - 1), (num - 1, num + 1), (num + 1, num + 2)):
            if all(0 <= x <= 8 for x in combo):
                need = [suit * 9 + x for x in combo]
                if all(counts34(self.hands[q])[n] >= 1 for n in need):
                    opts.append(need)
        if not opts:
            return None
        best_sh, best_opt = None, None
        for need in opts:
            used = set()
            for n in need:
                used.add(next(i for i, x in enumerate(self.hands[q])
                              if kind_of(x) == n and i not in used))
            rest = [x for i, x in enumerate(self.hands[q]) if i not in used]
            for drop in set(rest):
                r = list(rest)
                r.remove(drop)
                cc = counts34(r)
                cc[k] += 1
                for n in need:
                    cc[n] += 1
                s2 = shanten34(cc)
                if best_sh is None or s2 < best_sh:
                    best_sh, best_opt = s2, need
        v = self.policies[self.seats[q]].params['meld']
        return best_opt if (best_sh == 0 and v > 0.35) else None

    def find_claim(self, from_p, tile):
        """鸣牌判定：荣和（逆时针头跳，最近者优先）> 明杠 > 碰 > 吃。

        振听规则：对每张打出的牌，能和的和牌家优先；「见逃」——即能和
        却因头跳被更近的家抢先和，或未宣告——会让该家进入同巡振听；
        若该家已立直，则升级为永久振听（立直振听）。
        """
        k = kind_of(tile)
        ron_candidates = []
        for off in range(1, 4):
            q = (from_p + off) % 4
            if self.can_ron(q, tile):
                ron_candidates.append(q)
        if ron_candidates:
            winner = ron_candidates[0]          # 头跳：逆时针最近
            # 其余能和的家：见逃 → 同巡振听；立直家 → 永久振听
            for q in ron_candidates[1:]:
                if self.riichi[q] is not None:
                    self.furiten[q] = True
                else:
                    self.temp_furiten[q] = True
            return ('ron', winner, None)
        # 明杠：碰牌家手里有第四张 + meld>0.7
        for off in range(1, 4):
            q = (from_p + off) % 4
            if (self.riichi[q] is None and counts34(self.hands[q])[k] >= 3
                    and self.policies[self.seats[q]].params['meld'] > 0.7):
                return ('kan', q, None)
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

    # ---------- 结算 ----------
    def _win(self, p, tile, from_p, tsumo, resp, events):
        cost = resp.cost
        main = cost['main']
        add = cost.get('additional') or 0
        if tsumo:
            # 本场：自摸时每家额外付 100/本场（庄家自摸三家付，闲家自摸三家各付）
            hb = self.honba * 100
            if p == 0:
                self.scores[p] += main * 3 + hb * 3
                for q in range(1, 4):
                    self.scores[q] -= main + hb
            else:
                self.scores[p] += main + 2 * add + hb * 3
                self.scores[0] -= main + hb
                for q in range(1, 4):
                    if q != p:
                        self.scores[q] -= add + hb
        else:
            self.scores[p] += main + self.honba * 300
            self.scores[from_p] -= main + self.honba * 300
        self.scores[p] += self.sticks + self.carry_sticks * 1000
        self.sticks = 0
        self.carry_sticks = 0
        self.result = {'winner': p, 'tsumo': tsumo, 'from': from_p,
                       'han': resp.han, 'fu': resp.fu,
                       'win_tile': kcode(kind_of(tile)),
                       'yaku': [y.name for y in (resp.yaku or [])],
                       'ippatsu': self.ippatsu[p],
                       'riichi': self.riichi[p] is not None,
                       'dora': sum(kind_of(t) in self.dora_kinds() for t in
                                   self.hands[p] + self.meld_tiles(p) + [tile])}
        self.turn = p
        self.emit(events, {'t': 'tsumo' if tsumo else 'ron', 'winner': p,
                           'han': resp.han, 'fu': resp.fu, 'yaku': self.result['yaku']})

    def _end_draw(self, events, nine_gates=False):
        tp = [self.shanten(p) == 0 for p in range(4)]
        n = sum(tp)
        # 流局满贯：自家牌河全为摸切、门清、且无人和牌 → 按满贯结算（子8000/庄12000）
        nagashi_winners = [p for p in range(4) if self.nagashi[p] and not self.melds[p]]
        if nine_gates:
            self.result = {'winner': None, 'nine_gates': True, 'tenpai': tp}
        elif nagashi_winners:
            # 流局满贯：庄家 12000（三家各 4000）；闲家 8000（庄 4000 + 两闲各 2000）
            for p in nagashi_winners:
                if p == 0:
                    self.scores[p] += 4000 * 3
                    for q in range(1, 4):
                        self.scores[q] -= 4000
                else:
                    self.scores[p] += 8000
                    self.scores[0] -= 4000
                    for q in range(1, 4):
                        if q != p:
                            self.scores[q] -= 2000
            self.result = {'winner': None, 'nagashi_mangan': nagashi_winners, 'tenpai': tp}
        elif 0 < n < 4:
            gain, pay = 3000 // n, 3000 // (4 - n)
            for p in range(4):
                self.scores[p] += gain if tp[p] else -pay
            self.result = {'winner': None, 'tenpai': tp}
        else:
            self.result = {'winner': None, 'tenpai': tp}
        # 供托留场：立直供托不返还，累积到下局由和牌者收取（标准规则）
        self.result['carry_sticks'] = self.sticks // 1000 + self.carry_sticks
        self.emit(events, {'t': 'exhaustive', 'tenpai': tp,
                           'nine_gates': nine_gates})

    def _finish(self):
        self.result['scores'] = self.scores
        self.result['riichi_seats'] = [i for i, x in enumerate(self.riichi) if x is not None]
        self.result['meld_count'] = [len(m) for m in self.melds]
        self.result['kan_count'] = self.kan_count
        self.result['turns'] = self.turn_count
        return self.result


# ---------- 策略体 ----------
class Strategy:
    """参数化策略：共享模型基座 + 参数画像注入 + logprobs 加权裁决。"""

    def __init__(self, name, params, model_url, use_model=True):
        self.name = name
        self.params = dict(params)
        self.model_url = model_url
        self.use_model = use_model
        self.calls = 0
        self.fallbacks = 0

    def profile_text(self):
        p = self.params
        bits = []
        if p['attack'] > 0.65:
            bits.append('进攻优先：有进张就打，不惧放铳')
        elif p['attack'] < 0.35:
            bits.append('防守优先：有人立直时无条件打安全牌')
        if p['big_hand'] > 0.65:
            bits.append('追求高番：保留役牌/宝牌/对子，做牌为先')
        elif p['big_hand'] < 0.35:
            bits.append('快速和牌：不贪番，最早听牌即可')
        if p['speed'] > 0.65:
            bits.append('极速推进：以巡目为第一优先')
        if p['dora'] > 0.7:
            bits.append('宝牌执念：宝牌尽量留在手里')
        if p['risk'] > 0.7:
            bits.append('高风险容忍：进攻价值大于放铳损失时才防守')
        elif p['risk'] < 0.3:
            bits.append('风险厌恶：任何危险牌一律规避')
        if p['riichi'] > 0.75:
            bits.append('积极立直：听牌就立')
        elif p['riichi'] < 0.25:
            bits.append('消极立直：尽量默听')
        if p['meld'] > 0.7:
            bits.append('积极副露')
        elif p['meld'] < 0.3:
            bits.append('门清至上，少碰少吃')
        return '\n'.join(bits) or '均衡策略'

    def decide(self, game, seat, hand14):
        p = self.params
        # 主动杠判定：暗杠（手里四张）/ 加杠（已有碰 + 第四张）。
        # 立直后禁杠（会破坏一发/听牌），门清派与做牌派更倾向杠。
        if game.riichi[seat] is None and game.wall:
            cc = counts34(hand14)
            kan_kind = None
            for k in range(34):
                if cc[k] == 4:
                    kan_kind = k
                    break
            if kan_kind is None:
                for m in game.melds[seat]:
                    if m.mtype == 'pon' and cc[kind_of(m.tiles[0])] >= 1:
                        kan_kind = kind_of(m.tiles[0])
                        break
            if kan_kind is not None:
                # 杠意愿：做牌/副露倾向高者更愿杠（宝牌指示牌增加收益）
                will = 0.5 * p['big_hand'] + 0.3 * p['meld'] + 0.2 * p['dora']
                if will > 0.45:
                    return ('kan', next(t for t in hand14 if kind_of(t) == kan_kind))
        seen = game.decision_counts(seat)
        meld_c = counts34(game.meld_tiles(seat))
        codes, metas = [], []
        for t in hand14:
            c = kcode(kind_of(t))
            if c not in codes:
                codes.append(c)
        dora_set = game.dora_kinds()
        for c in codes:
            k = ccode(c)
            cc = counts34(hand14)
            cc[k] -= 1
            # 库 shanten 最多接受 14 张；副露手只传暗牌部分 + 虚拟副露折算
            # 用「减去副露张数」的等效向听计算：直接对暗牌 13/14 张算，副露视为已成面子
            sh = shanten34(cc) if sum(cc) <= 14 else shanten34([max(0, x - meld_c[i]) for i, x in enumerate(cc)])
            u = 0
            for kk in range(34):
                left = 4 - seen[kk]
                if left <= 0 or cc[kk] >= 4:
                    continue
                if sum(cc) > 14:
                    base = [max(0, x - meld_c[i]) for i, x in enumerate(cc)]
                else:
                    base = list(cc)
                base[kk] += 1
                if shanten34(base) < sh:
                    u += left
            # 安全度：对手立直时，现物/筋安全牌加分
            safety = 0.0
            for off in range(1, 4):
                q = (seat + off) % 4
                if game.riichi[q] is None:
                    continue
                river_kinds = [kind_of(t) for t in game.rivers[q]]
                if k in river_kinds:
                    safety += 1.0
                elif k < 27 and k % 9 in (4, 5, 6):
                    suji = {4: (1, 7), 5: (2, 8), 6: (3, 9)}[k % 9]
                    if any(s % 9 + 1 in suji for s in river_kinds if s < 27 and s // 9 == k // 9):
                        safety += 0.5
            dora_val = 1.0 if k in dora_set else 0.0
            yakuhai_val = 1.0 if game.is_yakuhai(k, seat) else 0.0
            metas.append({'code': c, 'sh': sh, 'ukeire': u,
                          'safety': safety, 'dora': dora_val, 'yakuhai': yakuhai_val})
        # 规则加权分（人类规则先验）
        minsh = min(m['sh'] for m in metas)
        for m in metas:
            score = 0.0
            score -= 2.0 * (m['sh'] - minsh) * p['speed']
            score += 0.01 * m['ukeire'] * p['attack']
            score += 3.0 * m['safety'] * p['defense']
            score -= 2.0 * m['dora'] * p['dora']
            score -= 1.0 * m['yakuhai'] * p['big_hand']
            m['rule_score'] = score

        # 模型裁决（受限单 token，生产同源 prompt）
        verified = [m['code'] for m in metas]
        calc = {'shanten': minsh,
                'candidates': [{'tile': m['code'], 'shanten': m['sh'],
                                'ukeire': m['ukeire']} for m in metas]}
        from jev_decision import build_prompt, SYSTEM
        ev = self.build_evidence(game, seat)
        prompt = build_prompt(verified, calc, ev, verified)
        system = SYSTEM + '\n【本局策略画像】\n' + self.profile_text()
        payload = {'model': 'mahjong-human-4b',
                   'messages': [{'role': 'system', 'content': system},
                                {'role': 'user', 'content': prompt}],
                   'stream': False, 'max_tokens': 1, 'logprobs': True,
                   'top_logprobs': len(verified),
                   'allowed_token_ids': [32 + i for i in range(len(verified))]}
        if not self.use_model:
            self.fallbacks += 1
            idx = max(range(len(metas)), key=lambda i: metas[i]['rule_score'])
            return ('discard', self.tile_of(hand14, verified[idx]))
        req = urllib.request.Request(self.model_url,
                                     data=json.dumps(payload).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
        logp = None
        self.calls += 1
        try:
            # 绕过系统代理（局域网直连），避免 localhost 请求被代理吞掉
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            reply = json.loads(opener.open(req, timeout=15).read())
            ch = reply['choices'][0]
            content = (ch['message']['content'] or '').strip().upper()
            entries = (((ch.get('logprobs') or {}).get('content') or [{}])[0]
                       .get('top_logprobs') or [])
            lp = {}
            for e in entries:
                tok = (e.get('token') or '').strip().upper()
                if len(tok) == 1 and 'A' <= tok <= 'N':
                    lp[ord(tok) - 65] = float(e.get('logprob', -99))
            if 'A' <= content <= 'N':
                idx = ord(content) - 65
                if 0 <= idx < len(verified):
                    logp = lp
        except Exception:
            pass
        if logp is None:
            self.fallbacks += 1
            idx = max(range(len(metas)), key=lambda i: metas[i]['rule_score'])
        else:
            # 模型 logprob + 人类规则分融合（温度由参数控制）
            temp = 2.0 - 1.5 * p['attack']
            idx = max(range(len(metas)),
                      key=lambda i: logp.get(i, -99) + metas[i]['rule_score'] * temp)
        return ('discard', self.tile_of(hand14, verified[idx]))

    @staticmethod
    def tile_of(hand14, code):
        k = ccode(code)
        return next(t for t in hand14 if kind_of(t) == k)

    @staticmethod
    def build_evidence(game, seat):
        rel = {}
        for off in range(1, 4):
            q = (seat + off) % 4
            rel[SEAT_NAMES[off - 1]] = {
                'tiles': [kcode(kind_of(t)) for t in game.rivers[q]],
                'riichi': game.riichi[q] is not None}
        rivers = {n: v['tiles'] for n, v in rel.items()}
        riichi_map = {n: v['riichi'] for n, v in rel.items()}
        from safety_core import build_safety_facts, common_safe_tiles, dora_from_indicator
        # 全部宝牌指示牌（含杠宝），与生产 evidence 口径一致；里宝不暴露给对手视角
        inds = [kcode(kind_of(t)) for t in game.dora_indicators]
        ev = {'rivers': {k: [{'name': x} for x in v] for k, v in rivers.items()},
              'riichi': riichi_map, 'dora_indicators': inds,
              'dora_tiles': [dora_from_indicator(x) for x in inds], 'round': '東',
              'self_wind': WIND_CODE[seat], 'remaining': len(game.wall),
              'melds': {'own': {'groups': [m.mtype for m in game.melds[seat]]}}}
        facts = build_safety_facts(rivers, riichi_map, '東', WIND_CODE[seat])
        ev['safety_facts'] = facts
        active = [s for s, on in riichi_map.items() if on]
        if active:
            common = common_safe_tiles(facts, active, [kcode(k) for k in range(34)])
            if common:
                ev['common_safe_for_all_riichi'] = common
        return ev


def _write_summary(out_path, gen, totals, names, policies):
    summary = {}
    for n in names:
        t = totals[n]
        h = max(1, t['hands'])
        summary[n] = {'hands': h, 'net_per_hand': t['net'] / h,
                      'win_rate': t['wins'] / h, 'dealin_rate': t['dealins'] / h,
                      'riichi_rate': t['riichi'] / h,
                      'avg_han': t['han'] / max(1, t['wins']),
                      'avg_place': t.get('places', [2.5]) and
                                   (sum(t['places']) / len(t['places']) if t.get('places') else 2.5),
                      'model_calls': t['calls'],
                      'fallbacks': t['fallbacks'],
                      'fallback_rate': t['fallbacks'] / max(1, t['calls'])}
    json.dump({'gen': gen, 'summary': summary,
               'profiles': {n: policies[n].params for n in names},
               'rounds_done': sum(totals[n]['hands'] for n in names) // 4},
              open(out_path + '.summary.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


def load_config(path):
    if not path or not Path(path).exists():
        return {k: dict(v) for k, v in SEEDS_CONFIG.items()}
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    return d.get('profiles', {k: dict(v) for k, v in SEEDS_CONFIG.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=200)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default='')
    ap.add_argument('--model-url', default='http://127.0.0.1:8181/v1/chat/completions')
    ap.add_argument('--honba', type=int, default=0)
    args = ap.parse_args()

    profiles = load_config(args.config)
    names = ['甲', '乙', '丙', '丁']
    policies = {n: Strategy(n, profiles[n], args.model_url) for n in names}
    rng = random.Random(args.seed)
    fh = open(args.out, 'w', encoding='utf-8')
    fe = open(args.out + '.events.jsonl', 'w', encoding='utf-8')
    totals = {n: {'hands': 0, 'wins': 0, 'dealins': 0, 'net': 0,
                  'riichi': 0, 'melds': 0, 'han': 0, 'calls': 0,
                  'fallbacks': 0, 'places': []}
              for n in names}
    honba, sticks = args.honba, 0
    for r in range(args.rounds):
        offset = r % 4
        seats = [names[(offset + i) % 4] for i in range(4)]  # 座位轮转
        events = []
        game = Game(rng, seats, policies, honba=honba, riichi_sticks=sticks)
        result = game.play(events)
        for ev in events:
            fe.write(json.dumps({'round': r, 'seats': seats, **ev},
                                ensure_ascii=False) + '\n')
        fe.flush()
        sc = result['scores']
        order = sorted(range(4), key=lambda x: -sc[x])
        for s, name in enumerate(seats):
            t = totals[name]
            t['hands'] += 1
            t['net'] += sc[s] - 25000
            t['places'].append(order.index(s) + 1)
            t['calls'] += policies[name].calls
            t['fallbacks'] += policies[name].fallbacks
            if s in result.get('riichi_seats', []):
                t['riichi'] += 1
            if result.get('winner') == s:
                t['wins'] += 1
                t['han'] += result.get('han') or 0
            if result.get('from') == s:
                t['dealins'] += 1
        w = result.get('winner')
        if w is None:
            honba += 1
            # 供托留场：本局立直供托 + 上局带入，全部传给下局（不重复计数）
            sticks = result.get('carry_sticks', 0)
        else:
            if game.riichi[w] is not None or w == 0:   # 庄家(seat0)和牌或立直和牌 → 连庄
                honba += 1
            else:
                honba = 0
            sticks = 0      # 和牌者已在本局 _win 中收走全部供托
        fh.write(json.dumps({'round': r, 'seats': seats, 'res': result,
                             'profiles': {n: policies[n].params for n in names}},
                            ensure_ascii=False) + '\n')
        fh.flush()
        # 每 10 局增量落盘 summary：超时/中断也不丢已跑数据
        if (r + 1) % 10 == 0:
            _write_summary(args.out, args.gen, totals, names, policies)
        if (r + 1) % 25 == 0:
            print('[gen%d %d/%d] ' % (args.gen, r + 1, args.rounds) + ' | '.join(
                '%s %+.0f(和%.0f%%)' % (n, totals[n]['net'] / max(1, totals[n]['hands']),
                                      100 * totals[n]['wins'] / max(1, totals[n]['hands']))
                for n in names), flush=True)
    fh.close()
    fe.close()
    # 与增量写入共用同一函数：保证 rounds_done/avg_place 字段一致
    _write_summary(args.out, args.gen, totals, names, policies)
    summary = json.load(open(args.out + '.summary.json', encoding='utf-8'))['summary']
    print('===== GEN %d =====' % args.gen)
    for n in names:
        s = summary[n]
        print('%s 净%+.0f 和%.1f%% 铳%.1f%% 立直%.1f%% 均番%.1f' % (
            n, s['net_per_hand'], 100 * s['win_rate'], 100 * s['dealin_rate'],
            100 * s['riichi_rate'], s['avg_han']))
    # 检查新结果统计
    json.dump({'ok': True}, open(args.out + '.done', 'w'))


if __name__ == '__main__':
    main()
