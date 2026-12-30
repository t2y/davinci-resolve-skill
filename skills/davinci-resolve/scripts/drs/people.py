"""位置を画面の幅に対する割合で表すのは、小さくした画像の結果を、そのまま 4K に使うためである。"""

import json
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TILE = 640
POSE_MEAN, POSE_STD = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
SURE = 0.5


def grid():
    cells, strides = [], []
    for s in (8, 16, 32):
        n = TILE // s
        y, x = np.mgrid[:n, :n]
        cells.append(np.stack([x, y], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


CELLS, STRIDES = grid()


def starts(length):
    """境目の人も、どれかのタイルに丸ごと入るようにする。"""
    if length <= TILE:
        return [0]
    count = -(-(length - TILE) // int(TILE * 0.75)) + 1
    return [round(i * (length - TILE) / (count - 1)) for i in range(count)]


class People:
    def __init__(self, person, pose, gpu, threads, score):
        import onnxruntime as ort

        self.score = score
        if gpu and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        options = ort.SessionOptions()
        options.log_severity_level, options.intra_op_num_threads = 3, 2 if gpu else threads
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
        self.session, self.pose = (ort.InferenceSession(str(m), options, providers=wanted) for m in (person, pose))
        self.name, self.pose_name = self.session.get_inputs()[0].name, self.pose.get_inputs()[0].name
        self.on_gpu = self.session.get_providers()[0].startswith("CUDA")

    def _one(self, image):
        blob = image.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.name: blob})[0][0]
        score = out[:, 4] * out[:, 5]  # 0 番目の種類が人
        keep = score > self.score
        if not keep.any():
            return np.zeros((0, 5), np.float32)
        centre = (out[keep, :2] + CELLS[keep]) * STRIDES[keep]
        size = np.exp(out[keep, 2:4]) * STRIDES[keep]
        return np.concatenate([centre - size / 2, size, score[keep, None]], 1)

    def __call__(self, image, heads=True):
        import cv2

        height, width = image.shape[:2]
        scale = TILE / max(width, height)
        self.ignored = []
        whole = np.full((TILE, TILE, 3), 114, np.uint8)
        small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        whole[:small.shape[0], :small.shape[1]] = small
        found = self._one(whole)
        found[:, :4] /= scale
        boxes, cut = [found], [np.zeros(len(found), bool)]
        for y in starts(height):
            for x in starts(width):
                tile = np.full((TILE, TILE, 3), 114, np.uint8)
                part = image[y:y + TILE, x:x + TILE]
                tile[:part.shape[0], :part.shape[1]] = part
                got = self._one(tile)
                cut.append(at_seam(got, 0 if x else None, 0 if y else None, TILE if x + TILE < width else None, TILE if y + TILE < height else None))
                got[:, 0] += x
                got[:, 1] += y
                real = ~unfounded(got, found)
                self.ignored += [list(map(float, b)) for b in got[~real]]
                boxes.append(got[real])
                cut[-1] = cut[-1][real]
        found = tidy(np.concatenate(boxes), np.concatenate(cut), width, height)
        return merge([[*b, self._head(image, b)] for b, _ in found], [c for _, c in found]) if heads else [b for b, _ in found]

    def _head(self, image, box):
        """顔では、後ろ向き、かがんだ人、端で切れた人の頭が分からない。"""
        import cv2

        x, y, w, h, _ = box
        width, height = 192, 256
        across = max(w, h * width / height) * 1.25
        scale, cx, cy = width / across, x + w / 2, y + h / 2
        part = cv2.warpAffine(image, np.array([[scale, 0, width / 2 - scale * cx], [0, scale, height / 2 - scale * cy]]), (width, height))
        blob = ((part[:, :, ::-1].astype(np.float32) - POSE_MEAN) / POSE_STD).transpose(2, 0, 1)[None]
        out_x, out_y = (o[0] for o in self.pose.run(None, {self.pose_name: blob}))
        sure = np.minimum(out_x.max(1), out_y.max(1))
        # 見つからない関節の位置は、切り出した画像の縁に張り付く
        for out in (out_x, out_y):
            where, last = out.argmax(1), out.shape[1] - 1
            sure = np.where((where < 4) | (where > last - 4), 0, sure)
        # 出力は、入力の 2 倍の細かさの位置ごとの点数
        at = np.stack([(out_x.argmax(1) / 2 - width / 2) / scale + cx, (out_y.argmax(1) / 2 - height / 2) / scale + cy], 1)
        return head_from(at, sure, h)


def head_from(at, sure, tall):
    seen = sure[:5] > 0.3
    if seen.sum() < 2:
        return None
    face = at[:5][seen].mean(0)
    reach = [0.05 * tall, 1.5 * np.linalg.norm(at[:5][seen] - face, axis=1).max()]
    up = np.array([0.0, -1.0])
    shoulders = at[5:7][sure[5:7] > 0.3]
    if len(shoulders):
        neck = shoulders.mean(0) - face
        long = np.linalg.norm(neck)
        # 肩が見当外れの所に出ることがある
        if long < 0.45 * tall:
            reach.append(0.75 * long)
            up = -neck / max(long, 1e-6)
    radius = max(reach)
    centre = face + up * 0.25 * radius
    return [float(centre[0]), float(centre[1]), float(radius)]


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0, 0.0
    area = w * h
    return area / (a[2] * a[3] + b[2] * b[3] - area), area / (a[2] * a[3])


def at_seam(boxes, left, top, right, bottom):
    out = np.zeros(len(boxes), bool)
    for edge, near_side, size in ((left, boxes[:, 0], boxes[:, 2]), (top, boxes[:, 1], boxes[:, 3]),
                                  (right, boxes[:, 0] + boxes[:, 2], boxes[:, 2]), (bottom, boxes[:, 1] + boxes[:, 3], boxes[:, 3])):
        if edge is not None:
            out |= np.abs(near_side - edge) < np.maximum(4, 0.05 * size)
    return out


def unfounded(boxes, whole):
    """大きく写る人は、ほとんどの場合、画面全体を縮めた画像でも見つかる。裏付けの無いものは、木立や空の誤りが多い。"""
    large = (boxes[:, 2] > 0.9 * TILE) & (boxes[:, 3] > 0.9 * TILE) & (boxes[:, 4] < 0.7)
    return np.array([bool(big) and not any(overlap(b, w)[1] > 0.1 for w in whole) for b, big in zip(boxes, large)], bool)


def join(box, other):
    right, bottom = max(box[0] + box[2], other[0] + other[2]), max(box[1] + box[3], other[1] + other[3])
    box[0], box[1] = min(box[0], other[0]), min(box[1], other[1])
    box[2], box[3] = right - box[0], bottom - box[1]


def tidy(boxes, cut, width, height):
    """点数の高い方だけを残すと、頭の切れた枠が、頭まで入った枠より優先されることがある。
    少しだけ重なる枠は、前後に並ぶ別の人かもしれない。
    """
    kept = []
    for box, piece in sorted(((list(map(float, b)), bool(c)) for b, c in zip(boxes, cut)), key=lambda p: -p[0][4]):
        x0, y0 = max(0.0, box[0]), max(0.0, box[1])
        box[2], box[3] = min(width, box[0] + box[2]) - x0, min(height, box[1] + box[3]) - y0
        box[0], box[1] = x0, y0
        if box[2] < 4 or box[3] < 6:
            continue
        same = next((k for k in kept if overlap(box, k[0])[0] > 0.65), None)
        if same:
            join(same[0], box)
            same[1] &= piece
        else:
            kept.append([box, piece])
    return kept


def merge(people, cut):
    """前に立つ子どもなどの、別の人を消さないようにする。"""
    kept = []
    for p, piece in sorted(zip(people, cut), key=lambda q: (q[0][5] is None, -q[0][4])):
        same = False
        for o in kept:
            if p[5] and o[5]:
                apart = np.hypot(p[5][0] - o[5][0], p[5][1] - o[5][1])
                size = max(p[5][2], o[5][2]) / max(1e-9, min(p[5][2], o[5][2]))
                if apart < 0.5 * min(p[5][2], o[5][2]) and size < 2:
                    # 脚だけの枠を、この人の一部と見分けるためである
                    join(o, p)
                    same = True
            elif o[5] and (piece or p[4] < SURE):
                same |= overlap(p, o)[1] > 0.3 and p[2] * p[3] <= o[2] * o[3]
                x, y, _ = o[5]
                same |= p[0] < x < p[0] + p[2] and p[1] <= y < p[1] + p[3] and p[2] > p[3]
        if not same:
            kept.append(list(p))
    return kept


def detect(job):
    width, height = job["width"], job["height"]
    finder = People(job["person"], job["pose"], job["gpu"], job["threads"], job["score"])
    size, found, waiting = width * height * 3, [], deque()
    reader = subprocess.Popen(job["read"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)

    def one(raw):
        image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
        people = [[v / width for v in p[:4]] + [round(p[4], 3), p[5] and [v / width for v in p[5]]] for p in finder(image)]
        return people, [[v / width for v in b[:4]] + [round(b[4], 3)] for b in finder.ignored]

    with ThreadPoolExecutor(1) as pool:
        for _ in job["indexes"]:
            raw = reader.stdout.read(size)
            if len(raw) < size:
                break
            waiting.append(pool.submit(one, raw))
            while len(waiting) > 6:
                found.append(waiting.popleft().result())
        found += [w.result() for w in waiting]
    reader.stdout.close()
    reader.terminate()
    reader.wait()
    if len(job["indexes"]) - len(found) > 2 or not found:
        raise RuntimeError(f"{len(job['indexes'])} コマのうち {len(found)} コマしか読めませんでした")
    found += [found[-1]] * (len(job["indexes"]) - len(found))
    return {"on_gpu": finder.on_gpu, "frames": [[i, people] for i, (people, _) in zip(job["indexes"], found)],
            "ignored": [[i, box] for i, (_, boxes) in zip(job["indexes"], found) for box in boxes]}


def crowds(job):
    import cv2

    finder = People(job["person"], job["pose"], job["gpu"], job["threads"], 0.4)
    return {"counts": [len(finder(cv2.imread(f), heads=False)) for f in job["files"]]}


def camera(centre, steps, count):
    """カメラの揺れを、人の動きと取り違えないようにする。"""
    out = [np.eye(3)]
    for dx, dy, angle in steps[:count - 1]:
        cos, sin = np.cos(angle), np.sin(angle)
        x, y = centre
        out.append(np.array([[cos, -sin, x - cos * x + sin * y + dx], [sin, cos, y - sin * x - cos * y + dy], [0, 0, 1]]) @ out[-1])
    return out + [out[-1]] * (count - len(out))


def carry(box, start, end):
    x, y, _ = end @ np.linalg.solve(start, np.array([box[0] + box[2] / 2, box[1] + box[3] / 2, 1.0]))
    return [x - box[2] / 2, y - box[3] / 2, box[2], box[3], *box[4:]]


def near(a, b, lost=False):
    both, _ = overlap(a, b)
    size = max(a[2] * a[3], b[2] * b[3]) / max(1e-9, min(a[2] * a[3], b[2] * b[3]))
    apart = np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2) / max(a[2], a[3], b[2], b[3])
    if size > (2 if lost else 4) or (both < 0.1 and apart > (0.5 if lost else 0.8)) or (lost and both < 0.3):
        return 0.0
    return both + max(0.0, 1 - apart) * 0.5


def link(frames, views, patience, every):
    """去った人と別の人をつなぐと、間を補うぼかしが、誰もいない所を横切る。"""
    done, live = [], []
    for index, boxes in frames:
        done += [t for t in live if index - t[-1][0] > patience]
        live = [t for t in live if index - t[-1][0] <= patience]
        pairs = []
        for j, t in enumerate(live):
            last, box = t[-1]
            moved, lost = carry(box, views[last], views[index]), index - last > 3 * every
            if len(t) > 1 and not lost:
                # すれ違う人は速く動く
                before, old = t[-2]
                here, pace = carry(old, views[before], views[last]), min(1.0, (index - last) / (last - before))
                moved[0] += (box[0] + box[2] / 2 - here[0] - here[2] / 2) * pace
                moved[1] += (box[1] + box[3] / 2 - here[1] - here[3] / 2) * pace
            pairs += [(near(moved, b, lost), j, k) for k, b in enumerate(boxes)]
        pairs.sort(reverse=True)
        used, taken = set(), set()
        for score, j, k in pairs:
            if score > 0 and j not in used and k not in taken:
                live[j].append((index, boxes[k]))
                used.add(j)
                taken.add(k)
        live += [[(index, b)] for k, b in enumerate(boxes) if k not in taken]
    return done + live


def area_of(box, target, margin, ratio):
    x, y, w, h, _, head = box
    if target == "body" or h < 0.05 * ratio:
        rx, ry, cx, cy = w / 2 * 1.2, h / 2 * 1.15, x + w / 2, y + h / 2
    elif head:
        cx, cy, size = head
        rx, ry = (size * 0.8, size * 0.95) if target == "face" else (size * 1.05, size * 1.2)
    else:
        tall = min(h, max(0.24 * h, 0.5 * w))
        rx, ry, cx, cy = w / 2 * 1.1, tall / 2 * 1.3, x + w / 2, y + tall / 2
    return [cx, cy, rx * (1 + margin), ry * (1 + margin)]


def regions(job):
    frames, count, indexes = job["frames"], job["count"], job["indexes"]
    offset, steps, centre = job["offset"], np.load(job["motion"])["steps"], (0.5, job["ratio"] / 2)
    views = camera(centre, steps[offset:offset + count - 1], count)
    wanted, areas = set(indexes), {i: [] for i in indexes}
    tracks, notes = link(frames, views, job["patience"], job["every"]), []
    named = numbers(tracks, job["ratio"])
    cuts, gone = _cuts(tracks, named, job.get("drop", [])), set()
    for k, track in enumerate(tracks):
        best = max(b[4] for _, b in track)
        # 端がのぞくのも、外れた値が広がるのも防ぐ
        shapes = [(i, area_of(b, job["target"], job["margin"], job["ratio"])) for i, b in track]
        around = [np.median([s[1][2:] for s in shapes[max(0, k - 2):k + 3]], axis=0) for k in range(len(shapes))]
        shapes = [(i, [a[0], a[1], min(max(a[2], m[0]), 1.5 * m[0]), min(max(a[3], m[1]), 1.5 * m[1])]) for (i, a), m in zip(shapes, around)]
        first, last = shapes[0][0], shapes[-1][0]
        runs, lost = _split(track, cuts.get(k, []))
        gone |= {id(b) for _, b in lost}
        # 去った人の所を、ぼかし続けないようにする
        edge = lambda b: min(b[0], 1 - b[0] - b[2]) < 0.01 or b[1] + b[3] > job["ratio"] - 0.01
        for a, b in runs:
            part = shapes[a:b]
            lead, tail = (int(np.ceil(job["every"] if edge(track[j][1]) else job["hold"])) for j in (a, b - 1))
            for i in range(max(0, part[0][0] - lead), min(count, part[-1][0] + tail + 1)):
                if i in wanted:
                    areas[i].append(_at(part, i, views, job["patience"]))
        longest = max((b[0] - a[0] for a, b in zip(track, track[1:])), default=0)
        lost_head = job["target"] != "body" and max(b[3] for _, b in track) > 0.15 * job["ratio"] and sum(b[5] is None for _, b in track) > len(track) / 2
        reasons = [name for name, bad in (("点数が低い", best < SURE), ("頭の場所が分からない", lost_head), ("短い間だけ", len(track) < 3),
                                       ("途中で見失った", longest > job["every"] * 3)) if bad]
        # 一部だけを外したときは、まだぼかしている所を見せる
        kept = [q for a, b in runs for q in track[a:b]] or track
        middle = kept[len(kept) // 2]
        notes.append({"from": first, "to": last, "cell": named[k][1], "score": round(best, 2), "seen": len(track), "reasons": reasons, "at": middle[0],
                      "box": [round(v, 4) for v in middle[1][:4]]})
        if lost:
            heads = [(i, b) for i, b in lost if b[5]]
            notes[-1] |= {"dropped": len(lost), "heads": len(heads)}
            if heads:
                i, box = max(heads, key=lambda q: q[1][2] * q[1][3])
                notes[-1] |= {"head_at": i, "head_box": [round(v, 4) for v in box[:4]]}
    _covered(job, frames, areas, gone)
    spans = []
    for i, box in job["ignored"]:
        # 同じ所が続けて除かれることが多い
        if spans and i - spans[-1][-1][0] <= job["patience"]:
            spans[-1].append((i, box))
        else:
            spans.append([(i, box)])
    for span in spans:
        i, box = max(span, key=lambda s: s[1][4])
        notes.append({"from": span[0][0], "to": span[-1][0], "score": box[4], "seen": len(span), "reasons": ["人か分からないのでぼかしていない"], "at": i,
                      "box": [round(v, 4) for v in box[:4]], "ignored": True})
    for a in job["add"]:
        # 点が範囲の外にあると、間の位置が変わる
        shapes, whole = [(i, box) for i, *box in a["points"]], camera(centre, steps, max(len(steps) + 1, offset + count))
        for i in indexes:
            if a["from"] <= i + offset <= a["to"]:
                areas[i].append([*_at(shapes, i + offset, whole, job["patience"], sure=True), 1])
    return {"areas": [[i, areas[i]] for i in indexes], "people": notes}


def numbers(tracks, ratio):
    """同じコマの中の順番で名付けると、点数の基準を下げて 1 人増えただけで、同じ番号が隣の人を指す。
    長さも入れるのは、探し方を変えて、外した物の続きに本物の人がつながったときに、気付かずに外さないためである。
    """
    cell = lambda v: f"{min(999, max(0, round(v * 1000))):03d}"
    out = []
    for track in tracks:
        first, (x, y, w, h, *_) = track[0]
        out.append((first, f"{cell(x + w / 2)}{cell((y + h / 2) / ratio)}-{track[-1][0] - first}"))
    return out


def _cuts(tracks, named, drops):
    by_number = {n: k for k, n in enumerate(named) if named.count(n) == 1} if drops else {}
    if missing := [d["id"] for d in drops if (d["first"], d["cell"]) not in by_number]:
        raise RuntimeError(f"blur.drop の番号が見つかりません: {'、'.join(missing[:5])}。"
                           "場面の範囲や探し方を変えると、番号も変わります。drop を消してから、`people` で確かめ直してください")
    out = {}
    for d in drops:
        k = by_number[d["first"], d["cell"]]
        if len(_split(tracks[k], [(d["from"], d["to"])])[1]) == 0:
            raise RuntimeError(f"blur.drop の {d['id']} は、from から to の間に見つかっていないので、何も外れません。`people` で時刻を確かめてください")
        out.setdefault(k, []).append((d["from"], d["to"]))
    return out


def _split(track, cuts):
    """外した所の両側をつなぐと、間を補うぼかしが、外したはずの所に戻る。"""
    keep = [not any((a is None or i >= a) and (b is None or i <= b) for a, b in cuts) for i, _ in track]
    runs = []
    for j, good in enumerate(keep):
        if good and runs and runs[-1][1] == j:
            runs[-1][1] = j + 1
        elif good:
            runs.append([j, j + 1])
    return runs, [q for q, good in zip(track, keep) if not good]


def _covered(job, frames, areas, gone):
    """ぼかす範囲を作った道筋とは別に、元の検出から確かめる。同じ道筋で確かめると、取り違えた人は、確かめる相手からも消える。"""
    missed = []
    for i, boxes in frames:
        for b in boxes if i in areas else []:
            x, y, _, _ = area_of(b, job["target"], job["margin"], job["ratio"])
            if id(b) in gone or not (0 <= x <= 1 and 0 <= y <= job["ratio"]):
                continue
            if not any(((x - a[0]) / a[2]) ** 2 + ((y - a[1]) / a[3]) ** 2 <= 1 for a in areas[i]):
                missed.append(i)
    if missed:
        raise RuntimeError(f"見つけた人のうち {len(missed)} か所が、外す指定も無いのに隠れていません (始まりから {missed[0]} コマ目など)")


def _at(shapes, i, views, patience, sure=False):
    after = next((k for k, (j, _) in enumerate(shapes) if j >= i), None)
    if after is None or after == 0:
        j, a = shapes[-1] if after is None else shapes[0]
        # 見えていない間は、位置が不確かになる
        grow = 1.0 if j == i or sure else 1.2
        got = _move(a, views[j], views[i])
    else:
        (k, b), (j, a) = shapes[after - 1], shapes[after]
        part = (i - k) / (j - k)
        p, q = _move(b, views[k], views[i]), _move(a, views[j], views[i])
        grow = 1.0 if j == i or sure else 1 + min(0.3, (j - k) / max(1, patience) * 0.3)
        got = q if j == i else [p[0] * (1 - part) + q[0] * part, p[1] * (1 - part) + q[1] * part, max(p[2], q[2]), max(p[3], q[3])]
    return [round(float(v), 5) for v in (got[0], got[1], got[2] * grow, got[3] * grow)]


def _move(area, start, end):
    x, y, _ = end @ np.linalg.solve(start, np.array([area[0], area[1], 1.0]))
    return [x, y, area[2], area[3]]


def look(job):
    import cv2

    width, height, size = job["width"], job["height"], job["width"] * job["height"] * 3
    areas = dict(json.loads(Path(job["areas"]).read_text(encoding="utf-8"))["areas"]) if job["areas"] else {}
    tiles, gone = [], None
    if job.get("marked"):
        data = np.load(job["marked"]["file"])
        gone, wide = data["gone"], int(data["width"])
    for index, label, read in job["frames"]:
        raw = subprocess.run(read, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE).stdout
        if len(raw) < size:
            raise RuntimeError(f"{label} のコマを読めませんでした")
        image = np.frombuffer(raw, np.uint8, size).reshape(height, width, 3).copy()
        lines = image.copy()
        for i in range(1, 10):
            cv2.line(lines, (width * i // 10, 0), (width * i // 10, height), (255, 255, 255), 1)
            cv2.line(lines, (0, height * i // 10), (width, height * i // 10), (255, 255, 255), 1)
        image = cv2.addWeighted(image, 0.6, lines, 0.4, 0)
        for cx, cy, rx, ry, *square in areas.get(index, []):
            cx, cy, rx, ry = (v * width for v in (cx, cy, rx, ry))
            if square and square[0]:
                cv2.rectangle(image, (int(cx - rx), int(cy - ry)), (int(cx + rx), int(cy + ry)), (0, 255, 255), 2)
            else:
                cv2.ellipse(image, ((cx, cy), (2 * rx, 2 * ry), 0), (0, 255, 255), 2)
        at = index + job["marked"]["lead"] if gone is not None else -1
        if 0 <= at < len(gone if gone is not None else ()):
            mask = cv2.resize(np.unpackbits(gone[at], axis=-1)[:, :wide], (width, height), interpolation=cv2.INTER_NEAREST)
            edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, edges, -1, (0, 0, 255), 3)
        texts = [(f".{i}", width * i // 10 + 2, height - 6) for i in range(1, 10)] + [(f".{i}", 2, height * i // 10 - 3) for i in range(1, 10)]
        for text, x, y in [*texts, (label, 30, 24)]:
            (across, up), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (x - 2, y - up - 3), (x + across + 2, y + 4), (0, 0, 0), -1)
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(image)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    if not cv2.imwrite(job["out"], np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"{job['out']} に書けませんでした")
    return {}


def main():
    command, job = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    try:
        result = {"detect": detect, "regions": regions, "crowds": crowds, "look": look}[command](job)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
