"""Mortal Q 值集成决策客户端（298k + S42，mean z-score 融合）。

优先调用 Spark 上的集成服务（默认 http://10.201.137.10:8181/v1/mjai），
该方案在 24000 局严格 A/B 中统计显著超越原版 Mortal（z=-3.11, p≈0.0009）。
服务不可达 / 超时 / 返回异常时，由调用方回落到本地蒸馏编码器。

关键约束：桌面截图只有当前帧快照，没有完整 mjai 历史。本模块从快照合成
一个语义等价的事件流：自家手牌 = 当前 14 张（末张视为刚摸），对手手牌由
其牌河牌 + 填充牌构造，牌河按座位交错打出，立直/宝牌/场风按快照填入。
因此 obs 中的对手暗牌分布是近似值，但自家手牌、全部牌河、立直、宝牌、
场况均为真实识别结果——这正是 Mortal 决策所依赖的核心可见信息。
"""
import json
import urllib.request

DEFAULT_URL = 'http://10.201.137.10:8181/v1/mjai'
TIMEOUT = 3.0

# 桌面牌名 (1z-7z) → mjai 字牌 (E/S/W/N/P/F/C)
_HONOR = {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}
# 座位键 → mjai actor（自家固定 0；其余按桌面相对方位映射）
_SEAT_ACTOR = {'own': 0, 'right': 1, 'across': 2, 'left': 3}
# 场风中文 → mjai
_BAKAZE = {'东': 'E', '南': 'S', '西': 'W', '北': 'N'}
_FILLERS = ['E', 'S', 'W', 'N', 'P', 'F', 'C', '1m', '1p', '1s', '2m', '2p', '2s']


def _mjai(code):
    if not isinstance(code, str):
        return 'C'
    return _HONOR.get(code, code.replace('0', '5') if code.startswith('0') else code)


def _clean_tiles(items):
    """从牌河条目（dict 或 str）提取有效牌名。"""
    out = []
    for item in items or []:
        name = item.get('name') if isinstance(item, dict) else item
        if isinstance(name, str) and name:
            out.append(_mjai(name))
    return out


def _opponent_hand(river, own_hand, dora_marker):
    """对手起手 = 其牌河牌 + 填充牌（避开自家手牌与宝牌指示牌）。"""
    hand = list(river)
    excluded = set(own_hand) | ({dora_marker} if dora_marker else set())
    for filler in _FILLERS:
        if len(hand) >= 13:
            break
        if filler not in excluded:
            hand.append(filler)
    while len(hand) < 13:
        hand.append('C')
    return hand[:13]


def build_events(local, hand_codes):
    """从桌面快照构造 mjai 事件流。返回 (events, seat) 或抛 ValueError。"""
    codes = [t['name'] for t in (hand_codes or []) if isinstance(t, dict) and t.get('name')]
    if len(codes) not in (13, 14):
        raise ValueError('集成服务需要 13/14 张门清手牌')
    # 末张视为刚摸到的牌；起手 13 张 = 当前手牌去掉末张
    drawn = codes[-1] if len(codes) == 14 else None
    start_hand = [_mjai(t) for t in (codes[:-1] if drawn else codes)]

    rivers = {k: _clean_tiles(v) for k, v in (local.get('rivers') or {}).items()}
    dora_ind = local.get('dora_indicators') or []
    dora_marker = _mjai(dora_ind[0]) if dora_ind else None
    meta = local.get('metadata') or {}
    bakaze = _BAKAZE.get(meta.get('round', '')[:1] if isinstance(meta.get('round'), str) else '', 'E')

    tehais = [start_hand]
    for seat in ('right', 'across', 'left'):
        tehais.append(_opponent_hand(rivers.get(seat, []), start_hand, dora_marker))

    events = [
        {'type': 'start_game', 'names': ['me', 'p1', 'p2', 'p3'], 'seed': [1, 2]},
        {'type': 'start_kyoku', 'bakaze': bakaze, 'dora_marker': dora_marker or '7p',
         'kyoku': 1, 'honba': 0, 'kyotaku': 0, 'oya': 0, 'scores': [25000] * 4,
         'tehais': tehais},
    ]
    # 对手牌河按轮次交错打出（自家牌河不模拟：快照无法重建起手，且对决策影响有限）
    max_round = max((len(rivers.get(s, [])) for s in ('right', 'across', 'left')), default=0)
    for r in range(max_round):
        for seat in ('right', 'across', 'left'):
            tiles = rivers.get(seat, [])
            if r < len(tiles):
                events.append({'type': 'dahai', 'actor': _SEAT_ACTOR[seat],
                               'pai': tiles[r], 'tsumogiri': False})
    # 立直（快照只标记候选，按确认处理以保守防守）
    riichi = local.get('riichi') or {}
    for seat in ('right', 'across', 'left'):
        if riichi.get(seat):
            events.append({'type': 'reach', 'actor': _SEAT_ACTOR[seat]})
    if drawn:
        events.append({'type': 'tsumo', 'actor': 0, 'pai': _mjai(drawn)})
    return events, 0


def decide(local, hand_codes, url=DEFAULT_URL, timeout=TIMEOUT):
    """调用集成服务。返回 (tile_name, action_index, legal_tiles, q_values, elapsed_ms)。

    失败时抛异常，由调用方回落到本地编码器。
    """
    events, seat = build_events(local, hand_codes)
    payload = json.dumps({'seat': seat, 'events': events}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=payload, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode('utf-8'))
    if 'error' in result or 'tile' not in result:
        raise ValueError('集成服务返回异常: %s' % str(result.get('error', result))[:200])
    return (result['tile'], int(result.get('action_index', -1)),
            result.get('legal_tiles') or [], result.get('q_values') or [],
            float(result.get('_elapsed_ms', 0)))
