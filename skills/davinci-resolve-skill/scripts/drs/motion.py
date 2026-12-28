"""画面の動きの測定と補正、ぼかしの描画。numpy と OpenCV が要るので、setup が用意した Python で別プロセスとして動かす。

動きと補正は (右へのずれ, 下へのずれ, 回転) で表す。ずれは画面の幅を 1 とし、回転は画面の中心まわりのラジアン。
幅に対する割合なので、軽い写しで測った値を、そのまま 4K に使える。
"""

import json
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MEASURE_WIDTH = 960
ANCHOR = 3  # 何コマごとに、離れたコマと直接照らし合わせるか
REACH = (1, 2, 3, 4, 6, 8)  # 照らし合わせる相手 (ANCHOR 何個分の前か)
TRUST = 5  # 隣のコマの動きに対する、直接の照合の重み。実際の登山の動画で、照合に使わないコマの組とのずれが小さくなる値を選んだ
CUT = 0.2  # 1 コマでこれより大きく動いたら、撮影の切れ目か測り間違いとみなす


def spread(values, sigma):
    """正規分布の重みで滑らかにする。端は点対称に折り返し、ゆっくり振る動きが端で止まって見えないようにする。"""
    r = min(int(3 * sigma) + 1, len(values) - 1)
    if r < 1:
        return values.copy()
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    padded = np.concatenate([2 * values[0] - values[r:0:-1], values, 2 * values[-1] - values[-2:-r - 2:-1]])
    return np.convolve(padded, k / k.sum(), "valid")


def needed_zoom(fix, aspect):
    """補正で画面の端が空かないために要る拡大率。コマごとに返す。"""
    turn, cos = np.sin(fix[:, 2]), np.cos(fix[:, 2])
    sin = np.abs(turn)
    # ずれは回転したあとにかかるので、元の画面の向きに直してから、余白を使う量に換算する
    across = 1 - 2 * np.abs(cos * fix[:, 0] + turn * fix[:, 1])
    down = 1 - 2 * aspect * np.abs(cos * fix[:, 1] - turn * fix[:, 0])
    return np.maximum((cos + sin / aspect) / np.maximum(across, 0.05), (cos + sin * aspect) / np.maximum(down, 0.05))


def edge_shift(fix, aspect):
    """補正の大きさを、画面の端でのずれ (幅に対する %) で表す。"""
    return float(np.sqrt(np.mean((np.hypot(fix[:, 0], fix[:, 1]) + np.abs(fix[:, 2]) / 2) ** 2)) * 100) if len(fix) else 0.0


def _within(shift, turn, max_zoom, aspect, fps, which):
    """上限に収まるように、which (0: ずれ, 1: 回転) を弱める倍率。コマごとに滑らかに変わる。"""
    low, high = np.zeros(len(turn)), np.ones(len(turn))
    for _ in range(25):
        middle = (low + high) / 2
        a, b = (middle, 1.0) if which == 0 else (0.0, middle)
        need = needed_zoom(np.column_stack([shift * np.reshape(a, (-1, 1)), turn * b]), aspect)
        low, high = np.where(need <= max_zoom, middle, low), np.where(need <= max_zoom, high, middle)
    scale = np.where(high >= 1 - 1e-6, 1.0, low)
    # 急に弱めると、それ自体が揺れになる。前後の最小値を採ってから滑らかにし、どのコマも上限を超えないようにする
    sigma = fps * 0.15
    reach = int(3 * sigma) + 1
    floor = np.array([scale[max(0, i - reach):i + reach + 1].min() for i in range(len(scale))])
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return np.convolve(np.pad(floor, reach, mode="edge"), kernel / kernel.sum(), "valid")


def plan_fix(steps, fps, smooth_seconds, max_zoom, aspect):
    """コマごとの動きから補正を決める。戻り値は (補正, 拡大率, 揺れの大きさ)。

    拡大率は場面の中で変えない。変えると、画面が伸び縮みして見えるためである。
    上限に収まらないときは、ずれの補正から弱める。両端が上下に振れて見えるのは、主に回転のためである。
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
    """画像の変換を、(右へのずれ, 下へのずれ, 回転) に直す。"""
    move = (m[:, :2] @ centre + m[:, 2] - centre) / width
    return np.array([move[0], move[1], np.arctan2(m[1, 0], m[0, 0])])


def _marks(sift, frame):
    """画像の特徴の (位置, 長さを 1 にそろえた値)。"""
    points, values = sift.detectAndCompute(frame, None)
    if values is None:
        return None, None
    return np.float32([p.pt for p in points]), values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)


def _direct(a, b, centre, width):
    """離れた 2 コマの動きを、特徴の照合で直接測る。共通の景色が少なければ None。"""
    import cv2

    (ka, da), (kb, db) = a, b
    if da is None or db is None or min(len(da), len(db)) < 25:
        return None
    # 長さをそろえた特徴の内積が大きいほど近い。2 番目に近い相手とはっきり差があるものだけを使う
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
    """隣のコマの動きを積み重ねた誤差を、離れたコマの照合で打ち消す。links は (前, 後, 動き) の並び。

    隣どうしの動きは 1 コマごとの誤差が小さいが、積み重ねると 0.5 秒で 1〜3 度ずれる。早送りでは、それが揺れに見える。
    両方に最も合う道筋を、ANCHOR コマごとの直しとして求める。遠くの物どうしを取り違えた照合は、合わない分だけ重みを下げる。
    """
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
                """a と b の差にかかる重みを足す。b は a より後ろ。"""
                np.add.at(main, (a // far, a % far, a % far), w)
                np.add.at(main, (b // far, b % far, b % far), w)
                same = a // far == b // far
                np.add.at(main, (a[same] // far, a[same] % far, b[same] % far), -w[same])
                np.add.at(main, (a[same] // far, b[same] % far, a[same] % far), -w[same])
                np.add.at(side, (a[~same] // far, a[~same] % far, b[~same] % far), -w[~same])

            add(np.arange(size - 1), np.arange(1, size), np.full(size - 1, 1 / ANCHOR))
            add(i, j, TRUST * weight)
            main[0, 0, 0] += 1  # 始まりを動かさない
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
    """コマごとの動き。人や木の葉に引きずられないよう、多くの点に共通する動きだけを採る。"""
    import cv2

    cv2.setNumThreads(1)  # 場面ごとに別のプロセスで並べて動かすので、1 つの中では並べない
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
    """画面の中心で拡大と回転を行い、ずらす行列。unit はずれの単位にする幅。"""
    dx, dy, angle = fix
    cos, sin = np.cos(angle) * zoom, np.sin(angle) * zoom
    cx, cy = (width - 1) / 2, (height - 1) / 2
    return np.array([[cos, -sin, cx - cos * cx + sin * cy + dx * unit * zoom], [sin, cos, cy - sin * cx - cos * cy + dy * unit * zoom]])


def hide(plane, areas, scale, cells):
    """範囲 (中心 x, y, 半径 x, y。5 つ目が真なら長方形、無ければ楕円) の中を、粗いモザイクにしてからぼかす。モザイクだけより、元の形を推し量りにくい。"""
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
        # 引き伸ばしてからぼかすと、大きく写る人で遅くなるので、モザイクの 1 つを 8 画素にした小さい画像で計算する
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


def warp_frame(raw, fix, zoom, width, height, areas=(), cells=6):
    """10bit のまま (P010) 1 コマをぼかし、動かす。fix が None なら動かさない。"""
    import cv2

    luma = np.frombuffer(raw, np.uint16, width * height).reshape(height, width)
    chroma = np.frombuffer(raw, np.uint16, width * height // 2, width * height * 2).reshape(height // 2, width // 2, 2)
    if areas:
        luma, chroma = luma.copy(), chroma.copy()
        hide(luma, areas, width, cells)
        hide(chroma, areas, width // 2, cells)
    if fix is None:
        return luma.tobytes() + chroma.tobytes()
    y = cv2.warpAffine(luma, matrix(fix, zoom, width, height, width), (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    c = cv2.warpAffine(chroma, matrix(fix, zoom, width // 2, height // 2, width // 2), (width // 2, height // 2), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    return y.tobytes() + c.tobytes()


def render(job):
    """選んだコマを読み、ぼかしと補正をかけて書く。indexes は、読むコマが場面の何番目に当たるか。"""
    import cv2

    cv2.setNumThreads(1)
    indexes, offset, fix, zoom, areas = job["indexes"], job.get("offset", 0), None, 1.0, None
    if job["fix"]:
        data = np.load(job["fix"])
        fix, zoom = data["fix"], float(data["zoom"])
    if job.get("areas"):
        # 範囲の無いコマは、人がいないのではなく、調べ漏れである。空とみなさずに KeyError で止める
        areas = dict(json.loads(Path(job["areas"]).read_text(encoding="utf-8"))["areas"])
    width, height = job["width"], job["height"]
    size = width * height * 3
    reader = subprocess.Popen(job["read"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    writer = subprocess.Popen(job["write"], stdin=subprocess.PIPE)
    waiting, done, last, raw, at = deque(), 0, None, b"", -1

    def flush():
        nonlocal last
        last = waiting.popleft().result()
        writer.stdin.write(last)

    with ThreadPoolExecutor(job["threads"]) as pool:
        for index in indexes:
            # fps を上げるときは、同じコマを続けて使う
            if index != at:
                raw, at = reader.stdout.read(size), index
            if len(raw) < size:
                break
            move = None if fix is None else fix[min(index + offset, len(fix) - 1)]
            waiting.append(pool.submit(warp_frame, raw, move, zoom, width, height, areas[index] if areas else (), job.get("cells", 6)))
            done += 1
            while len(waiting) > job["threads"] + 2:
                flush()
        while waiting:
            flush()
    reader.stdout.close()
    reader.terminate()
    reader.wait()
    # 素材の終わりで 1、2 コマ足りないことがある。それより多ければ、読み取りの失敗とみなす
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
    """測るのは時間がかかるので、拡大の上限を変えても使い回せるように、動きだけを残す。滑らかにする幅を変えると、測る範囲が変わるので測り直す。"""
    np.savez(job["out"], steps=measure_scene(job))
    return {}


def fix_scene(job):
    """場面の前後も含めた動きから、場面の分の補正を取り出す。"""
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
    # 完成品の 1 コマごとの回転で、補正の前と後を比べる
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
