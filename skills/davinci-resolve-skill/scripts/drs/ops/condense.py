"""短縮。どこを等速で残し、どこを早送りにするかを、解析した手がかりから決める。"""

from ..params import Operation, Param
from ..util import SkillError

OPERATION = Operation(
    name="condense",
    summary="目標の長さに合わせて、残す場面と早送りの速さを決める",
    stage="before",
    params={
        "target_seconds": Param("number", 600, "目標の長さ (秒)", 1, 86400, whole=True),
        "max_speed": Param("number", 8, "早送りの上限 (倍)。収まらない分は切る", 1.5, 100, whole=True),
        "fast_piece": Param("number", 8, "切りながら早送りにするときの、1 回の長さ (完成品の秒)", 2, 600, whole=True),
        "normal_ratio": Param("number", 0.6, "完成品のうち等速にする割合", 0.05, 1, whole=True),
        "weight_voice": Param("number", 1.0, "声のある所を選ぶ重み", 0, 10, whole=True),
        "weight_motion": Param("number", 0.5, "動きの大きい所を選ぶ重み", 0, 10, whole=True),
        "weight_change": Param("number", 0.5, "画面の様子が変わる所を選ぶ重み", 0, 10, whole=True),
        "min_scene": Param("number", 12, "等速の場面の最短 (秒)。目標が短いときは、これより短くなる", 1, 600, whole=True),
        "max_scene": Param("number", 75, "等速の場面の最長 (秒)", 2, 3600, whole=True),
        "drop_dark": Param("number", 12, "明るさがこれ未満の状態が 3 秒以上続く所を除く (0-255)", 0, 255, whole=True),
        "drop_still_seconds": Param("number", 60, "声も動きも無い時間がこれより続けば除く (秒)", 5, 3600, whole=True),
        "dissolve_seconds": Param("number", 0.25, "場面のつなぎで映像を重ねる長さ (秒)。0 は切り替えるだけ", 0, 2, whole=True),
        "keep": Param("ranges", [], "必ず等速で残す時間。素材が 1 本のときに使う", whole=True),
        "skip": Param("ranges", [], "必ず除く時間。素材が 1 本のときに使う", whole=True),
    },
    preview="軽い写しで全編をつなぎ、場面の番号と元の時刻を表示する",
    sample="場面の一覧と代表の画像",
)

# 隣の画像との明るさの差 (0-255) の平均。三脚に置いた動画の雑音より少し大きい値にする
STILL_MOTION = 0.4
DARK_SECONDS = 3


def fill_speeds(scenes: list, target: float, max_speed: float) -> float:
    """speed が auto の早送りに、全体が目標の長さになる同じ速さを入れる。

    等速だけで目標を超えるときや、上限の速さでも収まらないときは、
    黙って長い動画を作らずに、足りない秒数を示して止まる。
    """
    fixed = sum((s["end"] - s["start"]) / s["speed"] for s in scenes if s["speed"] != "auto")
    auto = [s for s in scenes if s["speed"] == "auto"]
    if not auto:
        return 1.0
    room, source = target - fixed, sum(s["end"] - s["start"] for s in auto)
    if room <= 0:
        raise SkillError(f"速さを決めた場面だけで {fixed:.0f} 秒あり、目標の {target:.0f} 秒を超えています")
    speed = max(1.0, source / room)
    if speed > max_speed * 1.0001:
        extra = source - room * max_speed
        raise SkillError(f"上限の {max_speed:g} 倍でも収まりません。早送りの場面をあと {extra:.0f} 秒ぶん除いてください")
    for s in auto:
        s["speed"] = round(speed, 4)
    return speed


def _ranks(values: list) -> list:
    """外れ値に引きずられないよう、値を 0 から 1 の順位に直す。"""
    if not values:
        return []
    order = sorted(values)
    if order[0] == order[-1]:
        return [0.0] * len(values)
    first = {}
    for i, v in enumerate(order):
        first.setdefault(v, i)
    return [first[v] / (len(order) - 1) for v in values]


def _overlaps(a, b, ranges) -> bool:
    return any(a < y and x < b for x, y in ranges)


def _runs(flags: list, shortest: float) -> list:
    """続けて真になる区間のうち、shortest 秒以上のもの。"""
    out, begin = [], None
    for t, flag in enumerate([*flags, False]):
        if flag and begin is None:
            begin = t
        elif not flag and begin is not None:
            if t - begin >= shortest:
                out.append([begin, t])
            begin = None
    return out


def _unwanted(signal: dict, p: dict) -> list:
    """除く区間。場面に区切ると長さが分からなくなるので、区切る前の 1 秒ごとの値で調べる。"""
    still = [v < 0.02 and m < STILL_MOTION for v, m in zip(signal["voice"], signal["motion"])]
    dark = [x < p["drop_dark"] for x in signal["light"]]
    # 「これより続けば」なので、ちょうどの長さは残す
    return _runs(still, p["drop_still_seconds"] + 0.001) + _runs(dark, DARK_SECONDS)


def _cut(signal: dict, p: dict, *ranges: list) -> list:
    """1 秒ごとの手がかりから、声の途切れた所を境目にして素材を区切る。"""
    voice, n = signal["voice"], int(signal["duration"])
    edges = {0, n}
    for a, b in [r for group in ranges for r in group]:
        edges |= {min(n, max(0, int(a))), min(n, max(0, int(b + 0.999)))}
    hard, cuts = sorted(edges), []
    for a, b in zip(hard, hard[1:]):
        cuts.append(a)
        # 等速に使える時間より長く区切ると、どの場面も選べなくなる
        longest = max(1, int(min(p["max_scene"], max(p["min_scene"], p["target_seconds"] * p["normal_ratio"] / 2))))
        while b - a > longest:
            low, high = a + min(int(p["min_scene"]), longest), min(a + longest, b - 1)
            # 声の最も少ない秒で切る。同じなら後ろを選び、場面を細かくしすぎない
            a = min(range(low, high + 1), key=lambda t: (voice[t] if t < len(voice) else 0, -t))
            cuts.append(a)
    cuts.append(n)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def _normal(b: dict) -> dict:
    reason = (b["name"] or "必ず残す指定") if b["keep"] else f"声 {b['voice'] * 100:.0f}%、点数 {b['score']:.2f}"
    return {"source": b["source"], "start": b["start"], "end": b["end"], "kind": "normal", "speed": 1, "reason": reason}


def _fast(source: str, start: float, end: float, reason: str) -> dict:
    return {"source": source, "start": start, "end": end, "kind": "fast", "speed": "auto", "reason": reason}


def _number(scenes: list) -> list:
    return [{**s, "id": i} for i, s in enumerate(scenes, 1)]


def _with_pieces(blocks: list, chosen: set, signals: dict, room: float, piece: float) -> list:
    """早送りに収まらないとき、つなぎの所を短い区間に絞り、間を切る。

    速さを上げると何が起きているか分からなくなり、点数の低い所をまとめて除くと 1 日の流れが飛ぶ。
    そこで、つなぎの長さに応じて区間の数を割り当て、等間隔に、画面の変化の大きい所を選ぶ。
    """
    order, spans = [], []  # 完成品の順。つなぎは [素材, 開始, 終了]
    for b in blocks:
        if b["drop"]:
            continue
        if id(b) in chosen:
            order.append(b)
        elif order and isinstance(order[-1], list) and order[-1][0] == b["source"] and order[-1][2] == b["start"]:
            order[-1][2] = b["end"]
        else:
            order.append([b["source"], b["start"], b["end"]])
            spans.append(order[-1])
    piece, left = max(1, int(min(piece, room))), int(room)
    count, total = [0] * len(spans), [0] * len(spans)  # つなぎごとの区間の数と、合計の秒数
    size = [s[2] - s[1] for s in spans]
    while True:
        # まだ割り当ての少ないつなぎから順に、1 つずつ増やす
        able = [i for i in range(len(spans)) if min(piece, size[i]) <= left and (not count[i] or (count[i] + 1) * piece <= size[i])]
        if not able:
            break
        i = max(able, key=lambda i: size[i] / (count[i] + 1))
        add = min(piece, size[i])
        count[i], total[i], left = count[i] + 1, total[i] + add, left - add
    # 区切りよく収まらずに余った分は、選んだ区間を延ばし、それでも余れば短い区間を足す。余らせると、目標より短くなる
    for i in sorted(range(len(spans)), key=lambda i: (not count[i], total[i] - size[i])):
        add = min(left, size[i] - total[i])
        if add > 0:
            count[i], total[i], left = max(1, count[i]), total[i] + add, left - add
    picked = {id(s): (count[i], total[i]) for i, s in enumerate(spans)}
    scenes = []
    for item in order:
        if not isinstance(item, list):
            scenes.append(_normal(item))
            continue
        source, start, end = item
        change, (n, seconds) = signals[source]["change"], picked[id(item)]
        if not n:
            continue
        spare = end - start - seconds
        # 枠の境目を、使う秒数と余りに分けて丸める。まとめて丸めると、枠が区間より短くなることがある
        edges = [(seconds * k // n, spare * k // n) for k in range(n + 1)]
        for (used, gap), (next_used, next_gap) in zip(edges, edges[1:]):
            low, high, length = start + used + gap, start + next_used + next_gap, next_used - used
            at = max(range(low, high - length + 1), key=lambda t: sum(change[t:t + length]))
            scenes.append(_fast(source, at, at + length, "つなぎ (前後を切った)"))
    return scenes


def suggest(signals: list, p: dict, overrides: dict | None = None) -> list:
    """素材ごとの手がかりから、場面の案を作る。

    signals の要素: {source, duration, voice[], motion[], change[], light[]} (配列は 1 秒ごと)
    overrides: {source: {"keep": [...], "skip": [...], "names": [[開始, 終了, 名前], ...]}}
    """
    overrides, blocks = overrides or {}, []
    for order, sig in enumerate(signals):
        o = overrides.get(sig["source"], {})
        keep, skip = o.get("keep", []), o.get("skip", [])
        unwanted = _unwanted(sig, p)
        for a, b in _cut(sig, p, keep, skip, unwanted):
            mean = lambda key: sum(sig[key][a:b]) / max(1, len(sig[key][a:b]))
            blocks.append({
                "source": sig["source"], "order": order, "start": a, "end": b,
                "voice": mean("voice"), "motion": mean("motion"), "change": mean("change"),
                "name": "、".join(dict.fromkeys(name for x, y, name in o.get("names", []) if name and a < y and x < b)),
                "keep": _overlaps(a, b, keep), "skip": _overlaps(a, b, skip) or _overlaps(a, b, unwanted),
            })
    ranks = {k: _ranks([b[k] for b in blocks]) for k in ("motion", "change")}
    for i, b in enumerate(blocks):
        b["score"] = (p["weight_voice"] * b["voice"] + p["weight_motion"] * ranks["motion"][i]
                      + p["weight_change"] * ranks["change"][i])
        b["drop"] = b["skip"] and not b["keep"]
    alive = [b for b in blocks if not b["drop"]]
    if not alive:
        raise SkillError("残せる場面がありません。drop_dark や skip の指定を見直してください")
    total, target = sum(b["end"] - b["start"] for b in alive), p["target_seconds"]
    if total <= target:
        chosen = {id(b) for b in alive}
    else:
        quota, used = target * p["normal_ratio"], 0.0
        chosen = set()
        best = {}
        for b in alive:
            if b["source"] not in best or b["score"] > best[b["source"]]["score"]:
                best[b["source"]] = b
        firsts = {id(b) for b in best.values()}
        # 必ず残す所、素材ごとの一番の所、点数の順に選び、1 日の流れが途切れないようにする
        for b in sorted(alive, key=lambda b: (not b["keep"], id(b) not in firsts, -b["score"])):
            length = b["end"] - b["start"]
            if b["keep"] or (length >= min(p["min_scene"], quota / 2) and used + length <= quota):
                chosen.add(id(b))
                used += length
        if used > target:
            raise SkillError(f"必ず残す場面だけで {used:.0f} 秒あり、目標の {target:.0f} 秒を超えています")
        room = (target - used) * p["max_speed"]
        rest = [b for b in alive if id(b) not in chosen]
        if room < 1:
            return _number([_normal(b) for b in blocks if id(b) in chosen])
        if sum(b["end"] - b["start"] for b in rest) > room:
            return _number(_with_pieces(blocks, chosen, {s["source"]: s for s in signals}, room, p["fast_piece"] * p["max_speed"]))
    scenes = []
    for b in blocks:
        if b["drop"]:
            continue
        kind = "normal" if id(b) in chosen else "fast"
        last = scenes[-1] if scenes else None
        if last and last["source"] == b["source"] and last["kind"] == kind == "fast" and last["end"] == b["start"]:
            last["end"] = b["end"]
            continue
        scenes.append(_normal(b) if kind == "normal" else _fast(b["source"], b["start"], b["end"], "つなぎ"))
    return _number(scenes)
