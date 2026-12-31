"""指示された物の範囲を見つけ、前後のコマに写っている景色で埋める。"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

NEAR = 16  # 手本との色の差。Lab で測り、日なたと日陰で変わる明るさは軽く見る
FAR = 34
FLAT = 5.0
SKIN = 4.0  # 面の粗さ。実際の登山の動画では、帽子の奥の顔が 2 以下、木や岩が 6 以上だった
REST = 0.15  # 物と画面の端の間を、物の続きとみなす幅。画面の幅に対する割合
GAP = 4  # コマ
EDGE = 2  # コマ
COVERED = 0.85  # 画面に対する割合。これより広く覆うコマで隅だけを埋めると、暗い画面に景色が浮いて見える
CREEP = 0.25
FOLLOW = 5


def _look(frame):
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (0, 0), 1), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 0.5
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return lab, cv2.GaussianBlur(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2)), (0, 0), 2)


def _inside(frame, near):
    """細い物では、縁の外の模様まで面の粗さに入るので、色の近い所だけで測る。"""
    gray, near = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), near.astype(np.float32)
    weight = np.maximum(cv2.GaussianBlur(near, (0, 0), 2), 1e-3)
    rest = np.abs(gray - cv2.GaussianBlur(gray * near, (0, 0), 2) / weight) * near
    return cv2.GaussianBlur(rest, (0, 0), 2) / weight


def _far(lab, colours):
    return np.min([np.sqrt(((lab - c) ** 2).sum(-1)) for c in colours], 0)


def _parts(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return [(labels == i, stats[i]) for i in range(1, count)]


def _edges(mask):
    return {k for k, line in (("top", mask[0]), ("left", mask[:, 0]), ("bottom", mask[-1]), ("right", mask[:, -1])) if line.any()}


def _shrunk(mask, reach):
    """画面の端は物の縁ではないので、端からは縮めない。"""
    size = 2 * reach + 1
    return cv2.erode(np.pad(mask, reach, mode="edge").astype(np.uint8), np.ones((size, size), np.uint8))[reach:-reach, reach:-reach] > 0


def _grown(mask, reach):
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))) > 0


def learn(frame, point):
    lab, rough = _look(frame)
    height, width = rough.shape
    x, y = min(width - 1, int(point[0] * width)), min(height - 1, int(point[1] * height))
    around = lab[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
    colour = np.median(around, 0)
    same = [m for m, _ in _parts((_far(lab, [colour]) < NEAR) & (rough < FLAT)) if m[y, x]]
    if not same:
        return {"colours": [colour], "edges": set(), "flat": FLAT}
    inside = lab[same[0]]
    marks = np.percentile(inside[:, 0], (10, 50, 90))
    return {"colours": [np.median(inside[np.abs(inside[:, 0] - v) <= 3], 0) for v in marks], "edges": _edges(same[0]),
            # 暗い茂みは黒い物と色で見分けられないので、面のなめらかさで分ける
            "flat": float(np.clip(2.5 * np.percentile(rough[_shrunk(same[0], 5)], 90), 0.8, FLAT)) if _shrunk(same[0], 5).any() else FLAT}


def behind(mask, edges):
    """帽子の奥に見える顔のように、物と画面の端に挟まれた所は、色が違っても一緒に写り込んだ物のことがある。"""
    filled = mask.copy()
    for edge, turned in (("left", filled), ("right", filled[:, ::-1]), ("top", filled.T), ("bottom", filled[::-1].T)):
        if edge in edges:
            first = np.where(turned.any(1), turned.argmax(1), 0)
            for row in np.where((first > 0) & (first <= REST * mask.shape[1]))[0]:
                turned[row, :first[row]] = True
    free = _parts(~filled)
    if len(free) > 1:
        filled = ~max(free, key=lambda p: p[1][cv2.CC_STAT_AREA])[0]
    out = np.zeros_like(mask)
    for part, _ in _parts(filled & ~mask):
        if _edges(part) <= edges:
            out |= part
    return out


def coarseness(frame, part):
    """物との境目の段差まで数えると、小さい顔ほど粗く見える。"""
    core = _shrunk(part, 2)
    core = core if core.any() else part
    return float(_inside(frame, core)[core].mean())


def belongs(sizes, coarse):
    """ひもで区切られた隣の景色も、挟まれて見える。顔は木や岩よりなめらかなので、面の粗さで分ける。
    コマごとに決めると、顔が残るコマと消えるコマが混ざるので、続けて写っている間は同じ答えにする。
    """
    out, shown = np.zeros(len(sizes), bool), np.flatnonzero(sizes)
    for run in np.split(shown, np.flatnonzero(np.diff(shown) > GAP) + 1) if len(shown) else []:
        out[run] = (coarse[run] * sizes[run]).sum() <= SKIN * sizes[run].sum()
    return out


def spot(frame, zone, model, extra=()):
    """範囲の外へ続く部分も含める。含めないと、残りを景色として借りてしまう。"""
    lab, rough = _look(frame)
    edges, flat = model["edges"], model["flat"]
    colours, seeds = [*model["colours"], *extra], None
    for _ in range(FOLLOW):
        away = _far(lab, colours)
        near = away < NEAR
        # 茂みの暗い所だけを拾わないように、すき間の多い所は除く
        plain = (rough < flat) | (_shrunk(near, 1) & (_inside(frame, near) < flat) & (cv2.blur(near.astype(np.float32), (9, 9)) > 0.45))
        core = cv2.morphologyEx((near & plain).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        kept = [(p, (p & zone).sum()) for p, s in _parts(core) if s[cv2.CC_STAT_AREA] >= 24 and (p & zone).any() and (not edges or edges & _edges(p))]
        kept = [(p, area) for p, area in kept if area >= 24]
        before, seeds = seeds, np.zeros_like(core)
        for part, area in kept:
            if area >= 0.2 * max(a for _, a in kept):
                seeds |= part
        if not seeds.any():
            return seeds
        if before is not None and seeds.sum() < 1.02 * before.sum():
            break
        # 逆光では 1 つの面の中でも明るさが変わるので、見つけた所の中で明るい色も手本に加える
        light = lab[seeds]
        colours = [*colours, np.median(light[light[:, 0] >= np.percentile(light[:, 0], 90)], 0)]
    ys, xs = np.where(seeds)
    cut = (slice(max(0, ys.min() - 40), ys.max() + 40), slice(max(0, xs.min() - 40), xs.max() + 40))
    marks = np.where(away < FAR, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    marks[_grown(seeds, 5) & (marks == cv2.GC_PR_BGD)] = cv2.GC_PR_FGD
    marks[_shrunk(seeds, 2)] = cv2.GC_FGD
    found = seeds.copy()
    # 画面のほとんどが物の色のコマでは、背景の手本が足りず、grabCut が止まる
    if (marks[cut] == cv2.GC_FGD).any() and np.isin(marks[cut], (cv2.GC_BGD, cv2.GC_PR_BGD)).sum() >= 50:
        part = marks[cut].copy()
        cv2.setRNGSeed(0)
        cv2.grabCut(frame[cut].copy(), part, None, np.zeros((1, 65)), np.zeros((1, 65)), 2, cv2.GC_INIT_WITH_MASK)
        found[cut] |= (part == cv2.GC_FGD) | (part == cv2.GC_PR_FGD)
    found &= _grown(seeds, 8)
    out = np.zeros_like(seeds)
    for part, _ in _parts(found):
        if (part & seeds).any():
            out |= part
    # 縁の色は景色と混ざるので、切り抜きだけでは内側に寄る
    out |= _grown(out, 3) & (away < FAR)
    return cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def find(frames, zone, model, threads=1):
    with ThreadPoolExecutor(threads) as pool:
        found = list(pool.map(lambda f: spot(f, zone, model), frames))
    # 逆光で白っぽくなると手本から離れるので、続きのコマの色も手本に加える
    for order in (range(1, len(frames)), range(len(frames) - 2, -1, -1)):
        for i in order:
            beside = found[i - order.step]
            if not beside.any() or found[i].sum() >= (1 - CREEP) * beside.sum():
                continue
            lab, rough = _look(frames[i])
            inner = _shrunk(beside, 7)
            if inner.sum() < 30 or np.median(rough[inner]) > model["flat"]:
                continue
            colour = np.median(lab[inner], 0)
            if np.linalg.norm(lab[inner] - colour, axis=1).mean() > NEAR / 2 or _far(colour[None], model["colours"])[0] > 2 * FAR:
                continue
            more = spot(frames[i], zone, model, [colour])
            if found[i].sum() < more.sum() <= 1.6 * beside.sum():
                found[i] = more
    return bridge(found)


def bridge(found):
    out = list(found)
    for i, mask in enumerate(found):
        before = next((found[j] for j in range(i - 1, max(-1, i - GAP - 1), -1) if found[j].any()), None)
        after = next((found[j] for j in range(i + 1, min(len(found), i + GAP + 1)) if found[j].any()), None)
        if before is not None and after is not None and mask.sum() < 0.5 * min(before.sum(), after.sum()):
            out[i] = mask | before | after
    return out


WORK_WIDTH = 1280  # 動きを測る大きさ。画素は、元の大きさのコマから読む
PAST, AHEAD, BLOCK = 90, 45, 60  # コマ
HALO = 10  # 物の縁のにじみは、範囲の外まで続く
RING = 90
JUMP = 0.35  # これより似ていない隣どうしは、撮影の切れ目とみなす
LIFT = 35
BEND = 0.6  # 伸びやねじれの大きさ。0 は元のまま、1 は 2 倍に伸びた状態に当たる
HOLE = 0.02  # 埋まらずに残った割合。これを超えたら、黒い穴として見える
STEP = 4
CHUNK, LAP = 600, 20  # コマ。長い場面を一度に読むと、メモリーが足りなくなる


class Filler:
    """隠れた所を、同じ景色が写っている別のコマの位置で表す。

    絵を 1 コマずつ動かして重ねると、ぼけが積み重なる。位置だけを送り、画素は最後に 1 回だけ読む。
    """

    def __init__(self, width, height, similar=True):
        self.width, self.height, self.similar = width, height, similar
        self.y, self.x = np.mgrid[:height, :width].astype(np.float32)
        self.quarter = (width // 4, height // 4)
        qy, qx = np.mgrid[:height // 4, :width // 4].astype(np.float32)
        self.qx, self.qy = (qx + 0.5) * width / self.quarter[0] - 0.5, (qy + 0.5) * height / self.quarter[1] - 0.5
        self.motion = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.small, self.mask, self.thing, self.barred, self.half, self.coarse, self.people = {}, {}, {}, {}, {}, {}, {}

    def add(self, i, small, mask, seen=None, people=None):
        self.small[i] = small
        self.mask[i] = _grown(mask, HALO)
        self.thing[i] = self.mask[i] if seen is None else self.mask[i] | _grown(seen, HALO)
        self.barred[i] = self.thing[i] if people is None else self.thing[i] | people
        if people is not None and people.any():
            self.people[i] = people.astype(np.uint8)
        self.half[i] = cv2.resize(small[..., 0], (self.width // 2, self.height // 2), interpolation=cv2.INTER_AREA)

    def drop(self, before):
        for store in (self.small, self.mask, self.thing, self.barred, self.half, self.coarse, self.people):
            for i in [i for i in store if i < before]:
                del store[i]

    def cut(self, i, j):
        """物が急に現れると絵が大きく変わるので、物の無い所だけで比べる。"""
        shrink = lambda v: cv2.resize(v, (40, 24), interpolation=cv2.INTER_AREA)
        seen = shrink((self.thing[i] | self.thing[j]).astype(np.float32)) < 0.1
        a, b = (shrink(self.half[k]).astype(np.float32)[seen] for k in (i, j))
        return len(a) > 40 and a.std() > 1 and b.std() > 1 and np.corrcoef(a, b)[0, 1] < JUMP

    def flow(self, i, j):
        """物の裏の動きは測れないので、周りの動きの続きとみなす。"""
        size = (self.width, self.height)
        move = cv2.resize(self.motion.calc(self.half[i], self.half[j], None), size) * 2
        hidden = self.thing[i] | self.thing[j]
        if not hidden.any():
            return move
        small = cv2.resize(move, self.quarter, interpolation=cv2.INTER_AREA)
        bad = _grown(cv2.resize(hidden.astype(np.uint8), self.quarter, interpolation=cv2.INTER_NEAREST) > 0, 3)
        band = _grown(bad, RING // 4) & ~bad
        points = np.stack([self.qx[band], self.qy[band]], 1)
        if len(points) < 30:
            return move
        cv2.setRNGSeed(0)
        m, _ = cv2.estimateAffine2D(points, points + small[band], ransacReprojThreshold=3, maxIters=500)
        if m is None:
            return move
        base = np.stack([m[0, 0] * self.qx + m[0, 1] * self.qy + m[0, 2] - self.qx, m[1, 0] * self.qx + m[1, 1] * self.qy + m[1, 2] - self.qy], -1).astype(np.float32)
        rest = _spread(np.clip(small - base, -12, 12), ~bad, 4)
        soft = cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 1)
        soft[bad] = 1
        soft = cv2.resize(soft, size)[..., None]
        return move * (1 - soft) + cv2.resize(base + rest, size) * soft

    def fresh(self, i):
        return np.where(self.barred[i], -1, i).astype(np.int32), np.zeros_like(self.x), np.zeros_like(self.x), np.zeros(self.x.shape, bool)

    def carry(self, state, i, j):
        if self.cut(i, j):
            return self.fresh(i)
        move = self.flow(i, j)
        px, py = self.x + move[..., 0], self.y + move[..., 1]
        rx, ry = np.rint(px).astype(np.int32), np.rint(py).astype(np.int32)
        inside = (rx >= 0) & (ry >= 0) & (rx < self.width) & (ry < self.height)
        rx, ry = rx.clip(0, self.width - 1), ry.clip(0, self.height - 1)
        dx, dy = state[1][ry, rx] + px - self.x, state[2][ry, rx] + py - self.y
        # 画面の外を指すと、端の色が筋になって伸びる
        fx, fy = self.x + dx, self.y + dy
        inside &= (fx >= 0) & (fy >= 0) & (fx <= self.width - 1) & (fy <= self.height - 1)
        return np.where(inside, state[0][ry, rx], -1), dx, dy, state[3][ry, rx]

    def settle(self, state, i):
        """物や人の裏でもたどった位置を捨てないのは、あとのコマで埋めるときに使うためである。"""
        return tuple(np.where(self.barred[i], v, w) for v, w in zip(state, self.fresh(i)))

    def usable(self, frame, dx, dy):
        ok = np.zeros(frame.shape, bool)
        sx, sy = np.rint(self.x + dx).astype(np.int32), np.rint(self.y + dy).astype(np.int32)
        inside = (sx >= 0) & (sy >= 0) & (sx < self.width) & (sy < self.height)
        for k in np.unique(frame[inside]):
            if k in self.barred:
                here = inside & (frame == k)
                ok[here] = ~self.barred[k][sy[here], sx[here]]
        return ok

    def extend(self, state, holes):
        """隣の画素が指すコマには、その続きの景色も写っていることが多い。"""
        known = (state[0] >= 0) & self._around(holes)
        if not known.any():
            return state, holes
        _, label = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(label.max() + 1, np.int64)
        order[label[known]] = np.flatnonzero(known)
        near = order[label]
        more = [v.ravel()[near] for v in state]
        take = holes & self.usable(more[0], more[1], more[2])
        return tuple(np.where(take, m, v) for m, v in zip(more, state)), holes & ~take

    def _around(self, holes, reach=RING):
        return cv2.dilate(holes.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0

    def alike(self, state, holes, picture, i):
        size = (self.width // 8, self.height // 8)
        shrink = lambda v: cv2.resize(v, size, interpolation=cv2.INTER_AREA)
        known = (state[0] >= 0) & self._around(holes, 60)
        weight, hole = shrink(known.astype(np.float32)), (shrink(holes.astype(np.float32)) > 0).astype(np.float32)
        ys, xs = np.where((weight > 0) | (hole > 0))
        y0, y1, x0, x1 = ys.min(), min(size[1] - 1, ys.max() + 1), xs.min(), min(size[0] - 1, xs.max() + 1)
        if y1 - y0 < 2 or x1 - x0 < 2 or not weight[y0:y1, x0:x1].any():
            return state, holes
        want, best = shrink(cv2.GaussianBlur(picture, (0, 0), 5)).astype(np.float32), None
        for j in sorted((j for j in self.small if (j - i) % STEP == 0), key=lambda j: abs(j - i))[:16]:
            if j not in self.coarse:
                self.coarse[j] = (shrink(cv2.GaussianBlur(self.small[j], (0, 0), 5)).astype(np.float32),
                                  (shrink(_grown(self.barred[j], 6).astype(np.float32)) > 0).astype(np.float32))
            look, bad = self.coarse[j]
            score = cv2.matchTemplate(look, want[y0:y1, x0:x1], cv2.TM_SQDIFF, mask=cv2.merge([weight[y0:y1, x0:x1]] * 3))
            score[cv2.matchTemplate(bad, hole[y0:y1, x0:x1], cv2.TM_CCORR) > 0.5] = np.inf
            y, x = np.unravel_index(np.argmin(score), score.shape)
            if np.isfinite(score[y, x]) and (best is None or score[y, x] < best[0]):
                best = score[y, x], j, (x - x0) * 8.0, (y - y0) * 8.0
        if best is None:
            return state, holes
        _, j, dx, dy = best
        take = holes & self.usable(np.full(holes.shape, j), dx, dy)
        return tuple(np.where(take, v, w) for v, w in zip((j, np.float32(dx), np.float32(dy), True), state)), holes & ~take

    def backward(self, first, end, last):
        out, state = {}, None
        for i in range(last - 1, first - 1, -1):
            state = self.fresh(i) if state is None else self.carry(state, i, i + 1)
            if i < end and self.mask[i].any():
                out[i] = [v[self.mask[i]] for v in state]
            state = self.settle(state, i)
        return out

    def clash(self, state, i, later):
        """物の一部や光の反射を景色と間違えて借りると、前のコマと後のコマから借りた色が食い違う。"""
        mask = self.mask[i]
        other = [np.full(mask.shape, -1, np.int32), *(np.zeros(mask.shape, w.dtype) for w in later[1:])]
        for full, w in zip(other, later):
            full[mask] = w
        # 遠いコマは手元に残っていない
        held = lambda v: mask & (v[0] >= max(i - PAST, min(self.small))) & (v[0] <= max(self.small)) & self.usable(v[0], v[1], v[2])
        both = held(state) & held(other)
        if both.sum() < 400:
            return 0.0
        weight = np.maximum(cv2.GaussianBlur(both.astype(np.float32), (0, 0), 8), 0.05)[..., None]
        # 葉や枝の細かいずれは目立たないので、ならした色で比べる
        smooth = lambda v: cv2.GaussianBlur(self.fetch(v, self.small, where=both) * both[..., None], (0, 0), 8) / weight
        return float(np.abs(smooth(state) - smooth(other)).max(-1)[both].mean())

    def solve(self, state, i, later):
        mask, clash = self.mask[i], 0.0
        if later is not None:
            clash = self.clash(state, i, later)
            gap = mask & (state[0] < 0)
            state = [v.copy() for v in state]
            for v, w in zip(state, later):
                full = np.zeros(mask.shape, w.dtype)
                full[mask] = w
                v[gap] = full[gap]
        # 遠いコマは手元に残っていない
        state[0][mask & ((state[0] < i - PAST) | (state[0] > max(self.small)))] = -1
        holes = mask & (state[0] < 0)
        if holes.any():
            state, holes = self.extend(state, holes)
        real = 1 - (state[3] & mask | holes).sum() / mask.sum()
        if holes.any() and self.similar:
            state, holes = self.alike(state, holes, self.fetch(state, self.small), i)
            if holes.any():
                state, holes = self.extend(state, holes)
        return state, float(real) - self.torn(state, mask), float(holes.sum() / mask.sum()), clash

    def torn(self, state, mask):
        """本物の景色でも、大きく引き伸ばしたりねじったりすると不自然に見える。"""
        near = cv2.resize(mask.astype(np.float32), self.quarter, interpolation=cv2.INTER_AREA) > 0.9
        bend = np.zeros(near.shape, np.float32)
        frame = cv2.resize(state[0].astype(np.float32), self.quarter, interpolation=cv2.INTER_NEAREST)
        for v in state[1:3]:
            v = cv2.resize(v.astype(np.float32), self.quarter, interpolation=cv2.INTER_NEAREST) / 4
            for axis in (0, 1):
                # 違うコマどうしの境目の段は、伸びではない
                same = np.diff(frame, axis=axis, append=-9) == 0
                bend += np.where(same, np.abs(np.diff(v, axis=axis, append=0)), 0) ** 2
        return float(((cv2.medianBlur(np.sqrt(bend), 5) > BEND) & near).sum() / max(1, near.sum()))

    def fetch(self, state, frames, scale=1.0, shape=None, where=None):
        """違うコマどうしの境目が線に見えないように、少し重ねる。"""
        frame, dx, dy, _ = state
        some = next(iter(frames.values()))
        height, width = some.shape[:2]
        total, weight = np.zeros(some.shape, np.float32), np.zeros((height, width), np.float32)
        sx, sy = width / self.width, height / self.height
        wanted = frame >= 0 if where is None else (frame >= 0) & where
        for k in np.unique(frame[wanted]):
            here = wanted & (frame == k)
            ys, xs = np.where(here.any(1))[0], np.where(here.any(0))[0]
            y0, y1, x0, x1 = max(0, ys[0] - 4), min(self.height, ys[-1] + 5), max(0, xs[0] - 4), min(self.width, xs[-1] + 5)
            part = here[y0:y1, x0:x1].astype(np.float32)
            soft = cv2.GaussianBlur(part, (0, 0), 1.2)
            lean = np.maximum(soft, 1e-4)
            ox, oy = (cv2.GaussianBlur(v[y0:y1, x0:x1] * part, (0, 0), 1.2) / lean for v in (dx, dy))
            Y0, Y1, X0, X1 = round(y0 * sy), round(y1 * sy), round(x0 * sx), round(x1 * sx)
            size = (X1 - X0, Y1 - Y0)
            if min(size) < 1:
                continue
            soft, ox, oy = (cv2.resize(v, size, interpolation=cv2.INTER_LINEAR) for v in (soft, ox, oy))
            gy, gx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
            fromx, fromy = gx + ox * sx, gy + oy * sy
            seen = cv2.remap(frames[k], fromx, fromy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            if k in self.people:
                # 位置をならしたときに、写してはいけない人の上へずれることがある
                soft = soft * (cv2.remap(self.people[k], fromx / sx, fromy / sy, cv2.INTER_NEAREST) == 0)
            total[Y0:Y1, X0:X1] += seen * soft[..., None] if seen.ndim == 3 else seen * soft
            weight[Y0:Y1, X0:X1] += soft
        lean = np.maximum(weight, 1e-4)
        out = total / (lean[..., None] if total.ndim == 3 else lean)
        bare = (weight < 0.02) & (cv2.resize(wanted.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0)
        if bare.any():
            sigma = 6 * max(sx, 0.5)
            around, near = cv2.GaussianBlur(total, (0, 0), sigma), np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-4)
            out[bare] = (around / (near[..., None] if total.ndim == 3 else near))[bare]
        return out

    def light(self, state, i):
        """露出は歩くうちに変わるので、別のコマの画素は、そのままでは周りと明るさが合わない。"""
        # 物や人の上では、たどった景色との差は露出の差ではない
        ring = _grown(self.mask[i], 30) & ~self.barred[i] & (state[0] >= 0)
        if not ring.any():
            return np.zeros((*self.quarter[::-1], 3), np.float32)
        gap = (self.small[i].astype(np.float32) - self.fetch(state, self.small, where=ring)) * ring[..., None]
        shrink = lambda v: cv2.resize(v, self.quarter, interpolation=cv2.INTER_AREA)
        near = shrink(ring.astype(np.float32))
        spread = cv2.GaussianBlur(shrink(gap), (0, 0), 7) / np.maximum(cv2.GaussianBlur(near, (0, 0), 7), 0.01)[..., None]
        return np.clip(spread * np.minimum(cv2.GaussianBlur(near, (0, 0), 7) * 6, 1)[..., None], -LIFT, LIFT)


def _spread(values, known, reach):
    k = known.astype(np.float32)
    near = cv2.GaussianBlur(k, (0, 0), reach * 1.75)
    return cv2.GaussianBlur(values * k[..., None], (0, 0), reach * 1.75) / np.maximum(near, 0.02)[..., None] * np.minimum(near * 4, 1)[..., None]


def shrunk(luma, chroma, size):
    fit = lambda v: cv2.resize(v, size, interpolation=cv2.INTER_AREA if v.shape[1] > size[0] else cv2.INTER_LINEAR)
    y, c = fit(luma), fit(chroma)
    return (np.dstack([y, c]) >> 8).astype(np.uint8)


def _bounds(areas, width, height, crop):
    """指示された範囲の外は、縁のにじみを消すためでも変えない。色の 1 画素は 4 画素に効くので、すべて中に入る所だけにする。"""
    allowed = np.zeros((height, width), bool)
    for x, y, w, h in areas:
        allowed[int(np.ceil(y * height - 1e-6)):int((y + h) * height + 1e-6), int(np.ceil(x * width - 1e-6)):int((x + w) * width + 1e-6)] = True
    luma = allowed[crop["y"]:crop["y"] + crop["height"], crop["x"]:crop["x"] + crop["width"]]
    return luma, luma[::2, ::2] & luma[1::2, ::2] & luma[::2, 1::2] & luma[1::2, 1::2]


def paint(filler, state, i, planes, bounds):
    mask, lift = filler.mask[i], filler.light(state, i) * 256
    soft = cv2.GaussianBlur(_shrunk(mask, 2).astype(np.float32), (0, 0), 1.5)
    out, changed = [], []
    for n, frames in enumerate(planes):
        old = frames[i]
        size = old.shape[1::-1]
        new = filler.fetch(state, frames, where=_grown(mask, 3))
        change = cv2.resize(lift[..., 0] if n == 0 else lift[..., 1:], size, interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(soft, size, interpolation=cv2.INTER_LINEAR) * bounds[n]
        changed.append(alpha > 0)
        if n:
            alpha = alpha[..., None]
        low, high = 64 << 6, (940 if n == 0 else 960) << 6
        mixed = np.clip(new + change, low, high) * alpha + old * (1 - alpha)
        out.append(np.where(alpha > 0, np.rint(mixed), old).astype(np.uint16))
    # 書き出しは 10bit なので、下の桁を残すと、変えた所の判定とずれる
    return [v & 0xFFC0 for v in out], changed


def fill(frames, count, filler, bounds, marks, seen, people=None):
    """長い場面の範囲をすべて展開するとメモリーが足りなくなるので、marks、seen、people は、番号を渡すと範囲を返す関数で受け取る。"""
    size = (filler.width, filler.height)
    planes, state, read = ({}, {}), None, 0
    for first in range(0, count, BLOCK):
        if first >= count:
            break
        end, last = min(count, first + BLOCK), min(count, first + BLOCK + AHEAD)
        while read < last:
            got = next(frames, None)
            if got is None:
                # 素材の終わりで、1、2 コマ足りないことがある
                count = last = read
                end = min(end, count)
                break
            luma, chroma = got
            planes[0][read], planes[1][read] = luma, chroma
            filler.add(read, shrunk(luma, chroma, size), marks(read), seen(read), people(read) if people else None)
            read += 1
        later = filler.backward(first, end, last) if any(filler.mask[i].any() for i in range(first, end)) else {}
        for i in range(first, end):
            state = filler.fresh(i) if state is None else filler.carry(state, i, i - 1)
            if filler.mask[i].any():
                state, real, left, clash = filler.solve(state, i, later.get(i))
                made, changed = paint(filler, state, i, planes, bounds)
                planes[0][i], planes[1][i] = made
                filler.small[i] = shrunk(*made, size)
                yield i, made, changed, 0.0 if left > HOLE else real, clash
                # 手元から消えるコマを指す所は、いま埋めた絵を指すように替える
                old = filler.mask[i] & (state[0] >= 0) & (state[0] < i - PAST + 2)
                state = tuple(np.where(old, v, w) for v, w in zip((i, 0, 0), state[:3])) + (state[3],)
            state = filler.settle(state, i)
            state = (np.where(state[0] < i - PAST + 2, -1, state[0]), *state[1:])
            for store in planes:
                store.pop(i - PAST, None)
            filler.drop(i - PAST + 1)


def stream(command, size):
    """読み終える前に止めても、ffmpeg を残さない。"""
    reader = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    try:
        while len(raw := reader.stdout.read(size)) == size:
            yield raw
    finally:
        reader.stdout.close()
        reader.terminate()
        reader.wait()


def _zone(area, width, height):
    x, y, w, h = area
    zone = np.zeros((height, width), bool)
    zone[int(y * height):int(np.ceil((y + h) * height)), int(x * width):int(np.ceil((x + w) * width))] = True
    return zone


def _teach(samples, width, height):
    models = []
    for s in samples:
        raw = next(stream(s["read"], width * height * 3), None)
        if raw is None:
            raise RuntimeError("手本のコマを読めませんでした")
        models.append(learn(np.frombuffer(raw, np.uint8).reshape(height, width, 3), s["point"]))
    return {"colours": [c for m in models for c in m["colours"]], "edges": set.union(*[m["edges"] for m in models]), "flat": max(m["flat"] for m in models)}


def marks_job(job):
    cv2.setNumThreads(1)
    width, height, count = job["width"], job["height"], job["count"]
    # 時刻だけが違う指示は、同じ物なので、1 回だけ探す
    spans = {}
    for o in job["objects"]:
        spans.setdefault(json.dumps([o["area"], o["samples"]]), (o, []))[1].append((o["from"], o["to"]))
    objects = [(_zone(o["area"], width, height), _teach(o["samples"], width, height), times) for o, times in spans.values()]
    source = stream(job["read"], width * height * 3)
    held, at, over = [], 0, False
    fronts, backs, sizes, coarse = ([[] for _ in objects] for _ in range(4))
    while not over:
        while len(held) < CHUNK + LAP:
            raw = next(source, None) if at + len(held) < count else None
            if raw is None:
                over = True
                break
            held.append(np.frombuffer(raw, np.uint8).reshape(height, width, 3))
        lead = len(fronts[0]) - at
        fresh = len(held) if over else len(held) - LAP
        for n, (zone, model, _) in enumerate(objects):
            for i, mask in enumerate(find(held, zone, model, job["threads"])[:fresh] if held else []):
                if i < lead:
                    continue
                back = behind(mask, model["edges"])
                fronts[n].append(np.packbits(mask, axis=-1))
                backs[n].append(np.packbits(back, axis=-1))
                sizes[n].append(int(back.sum()))
                coarse[n].append(coarseness(held[i], back) if back.any() else 0.0)
        keep = max(0, fresh - LAP)
        held, at = held[keep:], at + keep
    if not fronts[0]:
        raise RuntimeError("映像を読めませんでした")
    whole = [[f | b if mine else f for f, b, mine in zip(front, back, belongs(np.array(size), np.array(rough)))]
             for front, back, size, rough in zip(fronts, backs, sizes, coarse)]
    zones = [np.packbits(zone, axis=-1) for zone, _, _ in objects]
    seen = [np.bitwise_or.reduce(masks) for masks in zip(*whole)]
    wanted = [[any(a <= i <= b for a, b in times) for i in range(len(seen))] for _, _, times in objects]
    gone = [np.bitwise_or.reduce([m & zone * np.uint8(on[i]) for m, zone, on in zip(masks, zones, wanted)]) for i, masks in enumerate(zip(*whole))]
    # 画面の端から数画素だけ出ているコマは、見つけられない。景色として借りると、筋になって残る
    covered = np.array([np.unpackbits(m, axis=-1)[:, :width].mean() > COVERED for m in seen])
    shown = np.uint8(~covered)[:, None, None]
    seen, gone = (_lasting(np.array(v) * shown) for v in (seen, gone))
    seen = [np.full_like(m, 255) if c else m for m, c in zip(seen, covered)]
    lost = [bool(c) and any(on[i] for on in wanted) for i, c in enumerate(covered)]
    np.savez(job["out"], gone=np.array(gone) * shown, seen=np.array(seen), lost=np.array(lost), width=width)
    reach = [None if c else _extent(m, width, height) for m, c in zip(seen, covered)]
    # 範囲が変わったコマだけを、もう一度埋める
    prints = [hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()[:16] for a, b in zip(np.array(gone) * shown, np.array(seen))]
    found = [i for i, m in enumerate(gone) if m.any() or lost[i]]
    shares = [1.0 if lost[i] else round(float(np.unpackbits(gone[i], axis=-1)[:, :width].mean()), 4) for i in found]
    spots = [[run[0][0], run[-1][0], max(share for _, share in run)] for run in _runs(list(zip(found, shares)))]
    return {"frames": len(seen), "found": found, "lost": [i for i, v in enumerate(lost) if v], "spots": spots, "prints": prints, "reach": reach}


def _extent(packed, width, height):
    ys, xs = np.where(np.unpackbits(packed, axis=-1)[:, :width])
    return [float(xs.min() / width), float(ys.min() / height), float((xs.max() + 1) / width), float((ys.max() + 1) / height)] if len(xs) else None


def _lasting(found):
    return [np.bitwise_or.reduce(found[max(0, i - EDGE):i + EDGE + 1]) for i in range(len(found))]


def _hidden_people(path, width, crop, size):
    areas, k = dict(json.loads(Path(path).read_text(encoding="utf-8"))["areas"]), size[0] / crop["width"]

    def at(i):
        mask = np.zeros(size[::-1], np.uint8)
        for cx, cy, rx, ry, *_ in areas[i]:
            x, y = (cx * width - crop["x"]) * k, (cy * width - crop["y"]) * k
            rx, ry = rx * width * k + HALO, ry * width * k + HALO
            cv2.rectangle(mask, (int(x - rx), int(y - ry)), (int(x + rx) + 1, int(y + ry) + 1), 1, -1)
        return mask > 0

    return at


def _worst(real, window):
    """1 コマだけ悪い所は目に留まらないので、ならして見る。"""
    k = min(window, len(real))
    return np.convolve(np.pad(real, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, "valid")


def leave(sizes, real, least, window):
    """物が大きく写っている途中で切り替えると、急に現れて見える。"""
    keep = np.zeros(len(sizes), bool)
    bad = _worst(np.asarray(real, float), window) < least
    small = 0.3 * np.median(sizes)
    for i in np.flatnonzero(bad):
        if keep[i]:
            continue
        a = b = i
        while a > 0 and sizes[a - 1] > small:
            a -= 1
        while b < len(sizes) - 1 and (sizes[b + 1] > small or bad[b + 1]):
            b += 1
        keep[a:b + 1] = True
    return keep


def paint_job(job):
    """変えていない所は 0 にする。劣化の無い形式でも、ファイルが小さく済む。"""
    cv2.setNumThreads(job["threads"])
    # 開くたびに展開されるので、先に読んでおく
    data, crop = dict(np.load(job["marks"])), job["crop"]
    width, height, cw, ch = job["width"], job["height"], crop["width"], crop["height"]
    size = (max(64, round(cw * WORK_WIDTH / width / 8) * 8), max(64, round(ch * WORK_WIDTH / width / 8) * 8))
    small = data["seen"].shape[1], int(data["width"])
    fx, fy = small[1] / width, small[0] / height

    def shown(name, i):
        mask = np.unpackbits(data[name][i], axis=-1)[:, :small[1]]
        move = np.float32([[crop["width"] / size[0] * fx, 0, crop["x"] * fx], [0, crop["height"] / size[1] * fy, crop["y"] * fy]])
        return cv2.warpAffine(mask * 255, move, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 127

    first, wanted, log, position = job["first"], job["indexes"], [], 0
    bounds = _bounds(job["areas"], width, height, crop)
    empty = np.zeros(cw * ch * 3 // 2, np.uint16).tobytes()
    writer = subprocess.Popen(job["write"], stdin=subprocess.PIPE)
    marks, seen = (partial(lambda name, i: shown(name, first + i), name) for name in ("gone", "seen"))
    people = _hidden_people(job["people"], width, crop, size) if job["people"] else None
    planes = ((np.frombuffer(raw, np.uint16, cw * ch).reshape(ch, cw), np.frombuffer(raw, np.uint16, cw * ch // 2, cw * ch * 2).reshape(ch // 2, cw // 2, 2))
              for raw in stream(job["read"], cw * ch * 3))
    for i, made, changed, real, clash in fill(planes, job["count"], Filler(*size, job["similar"]), bounds, marks, seen, people):
        log.append([i, int(marks(i).sum()), float(real), round(clash, 1)])
        while position < len(wanted) and wanted[position] < i:
            writer.stdin.write(empty)
            position += 1
        if position < len(wanted) and wanted[position] == i:
            for plane, mask in zip(made, changed):
                writer.stdin.write(np.where(mask if plane.ndim == 2 else mask[..., None], plane, 0).astype(np.uint16).tobytes())
            position += 1
    while position < len(wanted):
        writer.stdin.write(empty)
        position += 1
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("取り除いた所の映像を書き出せませんでした")
    return {"log": log}


def judge_job(job):
    """残す所を変えても、時間のかかる埋め直しをせずに済むように、埋める処理とは分ける。"""
    rows, weights = [], {}
    for run in (r for log in job["logs"] for r in _runs(log)):
        at, sizes, real, clash = (np.array(v) for v in zip(*run))
        asked = np.any([(a <= at) & (at <= b) for a, b in job["keep"]], axis=0) if job["keep"] else np.zeros(len(at), bool)
        kept = leave(sizes, real, job["least"], job["window"]) | asked
        strength = cv2.blur((~kept).astype(np.float32).reshape(1, -1), (job["fade"], 1), borderType=cv2.BORDER_REPLICATE)[0]
        # 指示された所には、崩れた絵を薄くも残さない
        strength[asked] = 0
        strength[kept] = np.minimum(strength[kept], 0.999)
        weights.update({int(i): round(float(w), 3) for i, w in zip(at, strength) if w < 1})
        rows += _rows(at, real, _worst(clash, job["fade"]), kept, asked)
    lost = np.array(job["lost"], int)
    rows += [{"from": int(run[0]), "to": int(run[-1]), "real": 0.0, "left": True, "clash": 0.0, "worst": int(run[0])}
             for run in np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1) if len(run)]
    rows.sort(key=lambda row: row["from"])
    return {"weights": weights, "rows": rows}


def _runs(log):
    out = []
    for item in log:
        if out and item[0] - out[-1][-1][0] <= GAP:
            out[-1].append(item)
        else:
            out.append([item])
    return out


def _rows(at, real, clash, kept, asked):
    edges = [0, *(np.flatnonzero(np.diff(kept * 1 + asked)) + 1).tolist(), len(at)]
    return [{"from": int(at[a]), "to": int(at[b - 1]), "real": round(float(real[a:b].mean()), 2), "left": bool(kept[a]),
             "clash": round(float(clash[a:b].max()), 1), "worst": int(at[a + int(clash[a:b].argmax())]), **({"asked": True} if asked[a] else {})}
            for a, b in zip(edges, edges[1:])]


def main():
    command, job = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    try:
        result = {"marks": marks_job, "paint": paint_job, "judge": judge_job}[command](job)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
