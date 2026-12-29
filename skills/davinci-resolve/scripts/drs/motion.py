"""ずれを画面の幅に対する割合で表すのは、軽い写しで測った値を、そのまま 4K に使うためである。"""

import json
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MEASURE_WIDTH = 960
ANCHOR = 3
REACH = (1, 2, 3, 4, 6, 8)
TRUST = 5  # 実際の登山の動画で、照合に使わないコマの組とのずれが小さくなる値を選んだ
CUT = 0.2  # 1 コマでこれほど動くのは、撮影の切れ目か測り間違いである


def spread(values, sigma):
    """端を工夫しないと、ゆっくり振る動きが、場面の端で止まって見える。"""
    r = min(int(3 * sigma) + 1, len(values) - 1)
    if r < 1:
        return values.copy()
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    padded = np.concatenate([2 * values[0] - values[r:0:-1], values, 2 * values[-1] - values[-2:-r - 2:-1]])
    return np.convolve(padded, k / k.sum(), "valid")


def needed_zoom(fix, aspect):
    turn, cos = np.sin(fix[:, 2]), np.cos(fix[:, 2])
    sin = np.abs(turn)
    # ずれは、回転したあとにかかる
    across = 1 - 2 * np.abs(cos * fix[:, 0] + turn * fix[:, 1])
    down = 1 - 2 * aspect * np.abs(cos * fix[:, 1] - turn * fix[:, 0])
    return np.maximum((cos + sin / aspect) / np.maximum(across, 0.05), (cos + sin * aspect) / np.maximum(down, 0.05))


def edge_shift(fix, aspect):
    return float(np.sqrt(np.mean((np.hypot(fix[:, 0], fix[:, 1]) + np.abs(fix[:, 2]) / 2) ** 2)) * 100) if len(fix) else 0.0


def _within(shift, turn, max_zoom, aspect, fps, which):
    low, high = np.zeros(len(turn)), np.ones(len(turn))
    for _ in range(25):
        middle = (low + high) / 2
        a, b = (middle, 1.0) if which == 0 else (0.0, middle)
        need = needed_zoom(np.column_stack([shift * np.reshape(a, (-1, 1)), turn * b]), aspect)
        low, high = np.where(need <= max_zoom, middle, low), np.where(need <= max_zoom, high, middle)
    scale = np.where(high >= 1 - 1e-6, 1.0, low)
    # 急に弱めると、それ自体が揺れになる
    sigma = fps * 0.15
    reach = int(3 * sigma) + 1
    floor = np.array([scale[max(0, i - reach):i + reach + 1].min() for i in range(len(scale))])
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(floor, reach, mode="edge"), kernel / kernel.sum(), "valid")


def plan_fix(steps, fps, smooth_seconds, max_zoom, aspect):
    """拡大率を場面の中で変えると、画面が伸び縮みして見える。
    両端が上下に振れて見えるのは主に回転のためなので、上限に収まらないときは、ずれの補正から弱める。
    """
    path = np.vstack([np.zeros(3), np.cumsum(steps[:, :3], 0)])
    fix = np.stack([spread(path[:, i], smooth_seconds * fps) for i in range(3)], 1) - path
    shake = edge_shift(fix, aspect)
    shift, turn = fix[:, :2], fix[:, 2]
    turn = turn * _within(shift, turn, max_zoom, aspect, fps, 1)
    shift = shift * _within(shift, turn, max_zoom, aspect, fps, 0)[:, None]
    fix = np.column_stack([shift, turn])
    return fix, float(min(max_zoom, max(1.0, needed_zoom(fix, aspect).max()))), shake


def gray_frames(path, first, count, fps, width, height):
    # 開始のコマを取りこぼさないように、半コマ手前から読む
    start = max(0.0, (first - 0.5) / fps)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{start:.6f}", "-i", str(path), "-map", "0:v:0", "-frames:v", str(count),
                          "-fps_mode", "passthrough", "-vf", f"scale={width}:{height},format=gray", "-f", "rawvideo", "-"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    size = width * height
    while len(raw := p.stdout.read(size)) == size:
        yield np.frombuffer(raw, np.uint8).reshape(height, width)
    p.stdout.close()
    if p.wait():
        raise RuntimeError(f"{path} を読めません")


def _shift(m, centre, width):
    move = (m[:, :2] @ centre + m[:, 2] - centre) / width
    return np.array([move[0], move[1], np.arctan2(m[1, 0], m[0, 0])])


def _marks(sift, frame):
    points, values = sift.detectAndCompute(frame, None)
    if values is None:
        return None, None
    return np.float32([p.pt for p in points]), values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)


def _direct(a, b, centre, width):
    import cv2

    (ka, da), (kb, db) = a, b
    if da is None or db is None or min(len(da), len(db)) < 25:
        return None
    # 似た模様が並ぶ所では、最も近い相手でも取り違える
    alike = da @ db.T
    best = alike.argmax(1)
    rows = np.arange(len(da))
    first = alike[rows, best]
    alike[rows, best] = -1
    clear = 1 - first < 0.49 * (1 - alike.max(1))
    if clear.sum() < 25:
        return None
    old, new = ka[clear], kb[best[clear]]
    m, inlier = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC, ransacReprojThreshold=3)
    if m is None or inlier.sum() < 20 or inlier.mean() < 0.3:
        return None
    return _shift(m, centre, width)


def straighten(steps, links):
    """隣どうしの動きは 1 コマごとの誤差が小さいが、積み重ねると 0.5 秒で 1〜3 度ずれる。早送りでは、それが揺れに見える。"""
    if not links:
        return steps
    path = np.vstack([np.zeros(3), np.cumsum(steps, 0)])
    size, far = (len(path) - 1) // ANCHOR + 1, max(REACH)
    blocks = -(-size // far)
    i, j = np.array([a // ANCHOR for a, _, _ in links]), np.array([b // ANCHOR for _, b, _ in links])
    gap = np.array([m for _, _, m in links]) - (path[j * ANCHOR] - path[i * ANCHOR])
    knots, fixed = np.arange(size) * ANCHOR, path.copy()
    for c in range(3):
        weight, turn = np.ones(len(links)), np.zeros(size)
        for _ in range(6):
            # 直しは far 個より離れた点には直接つながらないので、far 個ずつの組に分けると、隣の組だけを見て解ける
            main, side, right = np.tile(np.eye(far) * 1e-9, (blocks, 1, 1)), np.zeros((blocks, far, far)), np.zeros((blocks, far))

            def add(a, b, w, main=main, side=side):
                np.add.at(main, (a // far, a % far, a % far), w)
                np.add.at(main, (b // far, b % far, b % far), w)
                same = a // far == b // far
                np.add.at(main, (a[same] // far, a[same] % far, b[same] % far), -w[same])
                np.add.at(main, (a[same] // far, b[same] % far, a[same] % far), -w[same])
                np.add.at(side, (a[~same] // far, a[~same] % far, b[~same] % far), -w[~same])

            add(np.arange(size - 1), np.arange(1, size), np.full(size - 1, 1 / ANCHOR))
            add(i, j, TRUST * weight)
            main[0, 0, 0] += 1
            np.add.at(right, (j // far, j % far), TRUST * weight * gap[:, c])
            np.add.at(right, (i // far, i % far), -TRUST * weight * gap[:, c])
            for k in range(1, blocks):
                carry = np.linalg.solve(main[k - 1], np.column_stack([side[k - 1], right[k - 1]]))
                main[k] -= side[k - 1].T @ carry[:, :far]
                right[k] -= side[k - 1].T @ carry[:, far]
            out = np.zeros((blocks, far))
            for k in range(blocks - 1, -1, -1):
                out[k] = np.linalg.solve(main[k], right[k] - (side[k] @ out[k + 1] if k + 1 < blocks else 0))
            turn = out.reshape(-1)[:size]
            left = gap[:, c] - (turn[j] - turn[i])
            usual = 1.5 * np.median(np.abs(left)) + 1e-9
            weight = 1 / (1 + (left / (2 * usual)) ** 2) ** 2
        fixed[:, c] += np.interp(np.arange(len(path)), knots, turn)
    return np.diff(fixed, axis=0)


def measure(path, first, count, fps, aspect):
    """人や木の葉の動きに、引きずられないようにする。"""
    import cv2

    cv2.setNumThreads(1)  # 場面ごとのプロセスを並べて動かすので、CPU を取り合わないようにする
    width, height = MEASURE_WIDTH, round(MEASURE_WIDTH / aspect / 2) * 2
    centre, steps, before = np.array([width / 2, height / 2]), [], None
    sift, seen, links = cv2.SIFT_create(1200), {}, []
    for at, frame in enumerate(gray_frames(path, first, count, fps, width, height)):
        if at % ANCHOR == 0:
            now = at // ANCHOR
            seen[now] = _marks(sift, frame)
            for back in REACH:
                if now - back in seen and (found := _direct(seen[now - back], seen[now], centre, width)) is not None:
                    links.append(((now - back) * ANCHOR, at, found))
            seen.pop(now - max(REACH), None)
        if before is not None:
            step = (0.0, 0.0, 0.0)
            points = cv2.goodFeaturesToTrack(before, 400, 0.01, 12)
            if points is not None and len(points) >= 20:
                moved, found, _ = cv2.calcOpticalFlowPyrLK(before, frame, points, None, winSize=(21, 21), maxLevel=4)
                found = found[:, 0] == 1
                if found.sum() >= 20:
                    m, inlier = cv2.estimateAffinePartial2D(points[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=2)
                    if m is not None and inlier.mean() > 0.2:
                        found = _shift(m, centre, width)
                        if np.hypot(*found[:2]) < CUT and abs(found[2]) < CUT:
                            step = tuple(map(float, found))
            steps.append(step)
        before = frame
    return straighten(np.array(steps, np.float64).reshape(-1, 3), links)


def matrix(fix, zoom, width, height, unit):
    dx, dy, angle = fix
    cos, sin = np.cos(angle) * zoom, np.sin(angle) * zoom
    cx, cy = (width - 1) / 2, (height - 1) / 2
    return np.array([[cos, -sin, cx - cos * cx + sin * cy + dx * unit * zoom], [sin, cos, cy - sin * cx - cos * cy + dy * unit * zoom]])


def hide(plane, areas, scale, cells):
    """モザイクだけでは、元の形を推し量れることがある。"""
    import cv2

    height, width = plane.shape[:2]
    for cx, cy, rx, ry, *square in areas:
        cx, cy, rx, ry = cx * scale, cy * scale, max(3.0, rx * scale), max(3.0, ry * scale)
        x0, y0, x1, y1 = max(0, int(cx - rx)), max(0, int(cy - ry)), min(width, int(cx + rx) + 2), min(height, int(cy + ry) + 2)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        part = plane[y0:y1, x0:x1]
        size = max(2.0, 2 * max(rx, ry) / cells)
        small = cv2.resize(part, (max(1, round((x1 - x0) / size)), max(1, round((y1 - y0) / size))), interpolation=cv2.INTER_AREA)
        # 引き伸ばしてからぼかすと、大きく写る人で遅くなる
        flat = cv2.resize(small, (small.shape[1] * 8, small.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
        flat = cv2.GaussianBlur(flat, (0, 0), 3.5)
        flat = cv2.resize(flat, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR).reshape(part.shape)
        if square and square[0]:
            part[:] = flat
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.ellipse(mask, ((cx - x0, cy - y0), (2 * rx, 2 * ry), 0), 255, -1)
        inside = mask > 0
        part[inside] = flat[inside]


def lay(luma, chroma, patch):
    raw, box, strength = patch
    if strength <= 0:
        return
    x, y, w, h = box
    new = np.frombuffer(raw, np.uint16, w * h).reshape(h, w), np.frombuffer(raw, np.uint16, w * h // 2, w * h * 2).reshape(h // 2, w // 2, 2)
    old = luma[y:y + h, x:x + w], chroma[y // 2:(y + h) // 2, x // 2:(x + w) // 2]
    for a, b in zip(old, new):
        inside = b > 0
        a[inside] = b[inside] if strength >= 1 else np.rint(a[inside] * (1 - strength) + b[inside] * strength).astype(np.uint16)


def warp_frame(raw, fix, zoom, width, height, areas=(), cells=6, patch=None):
    """8bit に落とすと、色が段になる。"""
    import cv2

    luma = np.frombuffer(raw, np.uint16, width * height).reshape(height, width)
    chroma = np.frombuffer(raw, np.uint16, width * height // 2, width * height * 2).reshape(height // 2, width // 2, 2)
    if areas or patch:
        luma, chroma = luma.copy(), chroma.copy()
    if patch:
        lay(luma, chroma, patch)
    if areas:
        hide(luma, areas, width, cells)
        hide(chroma, areas, width // 2, cells)
    if fix is None:
        return luma.tobytes() + chroma.tobytes()
    y = cv2.warpAffine(luma, matrix(fix, zoom, width, height, width), (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.warpAffine(chroma, matrix(fix, zoom, width // 2, height // 2, width // 2), (width // 2, height // 2), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    return y.tobytes() + c.tobytes()


def _covers(parts, size):
    for part in parts:
        reader = subprocess.Popen(part["read"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        try:
            for index in part["indexes"]:
                bits = reader.stdout.read(size)
                if len(bits) < size:
                    raise RuntimeError("取り除いた所の映像が、途中で終わっています")
                yield index, bits
        finally:
            reader.stdout.close()
            reader.terminate()
            reader.wait()


def render(job):
    import cv2

    cv2.setNumThreads(1)
    indexes, offset, fix, zoom, areas = job["indexes"], job.get("offset", 0), None, 1.0, None
    if job["fix"]:
        data = np.load(job["fix"])
        fix, zoom = data["fix"], float(data["zoom"])
    if job.get("areas"):
        # 範囲の無いコマは、人がいないのではなく、調べ漏れである
        areas = dict(json.loads(Path(job["areas"]).read_text(encoding="utf-8"))["areas"])
    width, height = job["width"], job["height"]
    size = width * height * 3
    reader = subprocess.Popen(job["read"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    writer = subprocess.Popen(job["write"], stdin=subprocess.PIPE)
    waiting, done, last, raw, at = deque(), 0, None, b"", -1
    covers, cover, patch, box, weights = iter(()), None, None, None, {}
    if job.get("patch"):
        box, weights = job["patch"]["box"], job["patch"]["weights"]
        covers = _covers(job["patch"]["parts"], box[2] * box[3] * 3)
        cover = next(covers, None)

    def flush():
        nonlocal last
        last = waiting.popleft().result()
        writer.stdin.write(last)

    with ThreadPoolExecutor(job["threads"]) as pool:
        for index in indexes:
            if index != at:
                raw, at = reader.stdout.read(size), index
                patch = None
                if cover and cover[0] == index:
                    if np.frombuffer(cover[1], np.uint16).any():
                        patch = (cover[1], box, weights.get(str(index), 1))
                    cover = next(covers, None)
            if len(raw) < size:
                break
            move = None if fix is None else fix[min(index + offset, len(fix) - 1)]
            waiting.append(pool.submit(warp_frame, raw, move, zoom, width, height, areas[index] if areas else (), job.get("cells", 6), patch))
            done += 1
            while len(waiting) > job["threads"] + 2:
                flush()
        while waiting:
            flush()
    covers = None
    reader.stdout.close()
    reader.terminate()
    reader.wait()
    # 素材の終わりで、1、2 コマ足りないことがある
    missing = len(indexes) - done
    if last is None or missing > 2:
        writer.stdin.close()
        writer.wait()
        raise RuntimeError(f"{len(indexes)} コマのうち {done} コマしか読めませんでした")
    for _ in range(missing):
        writer.stdin.write(last)
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("動画を書き出せませんでした")
    return {"frames": len(indexes)}


def measure_scene(job):
    return measure(job["video"], job["from"], job["to"] - job["from"], job["fps"], job["aspect"])


def save_steps(job):
    """測るのは時間がかかるので、拡大の上限を変えても使い回せるようにする。"""
    np.savez(job["out"], steps=measure_scene(job))
    return {}


def fix_scene(job):
    lead, count = job["first"] - job["from"], job["end"] - job["first"]
    steps = np.load(job["steps"])["steps"] if job.get("steps") else measure_scene(job)
    if len(steps) < 2:
        np.savez(job["out"], fix=np.zeros((max(1, count), 3)), zoom=1.0, steps=np.zeros((max(0, count - 1), 3)))
        return {"shake": 0.0, "zoom": 1.0, "before": 0.0, "after": 0.0}
    pace = job["fps"] * job["speed"]
    fix, _, _ = plan_fix(steps, pace, job["smooth_seconds"], job["max_zoom"], job["aspect"])
    path = np.vstack([np.zeros(3), np.cumsum(steps, 0)])
    raw = np.stack([spread(path[:, i], job["smooth_seconds"] * pace) for i in range(3)], 1) - path
    part = fix[lead:lead + count]
    zoom = float(min(job["max_zoom"], max(1.0, needed_zoom(part, job["aspect"]).max())))
    np.savez(job["out"], fix=part, zoom=zoom, steps=steps[lead:lead + max(0, count - 1)])
    keep = np.arange(0, len(part) - 1e-9, job["step"]).astype(int)
    turn = lambda p: float(np.degrees(np.sqrt(np.mean(np.diff(p[keep]) ** 2)))) if len(keep) > 1 else 0.0
    before, after = turn(path[lead:lead + count, 2]), turn(path[lead:lead + count, 2] + part[:, 2])
    return {"shake": round(edge_shift(raw[lead:lead + count], job["aspect"]), 3), "zoom": round(zoom, 3),
            "before": round(before, 3), "after": round(after, 3)}


def main():
    command, job = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    try:
        result = {"measure": save_steps, "fix": fix_scene, "render": render}[command](job)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
