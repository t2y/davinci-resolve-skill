"""地図のカードを描き、透明度の付いた動画にする。出す隅も選ぶ。numpy と OpenCV が要るので、別プロセスとして動かす。"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DONE, AHEAD, WHITE = (52, 64, 235), (196, 120, 60), (255, 255, 255)  # BGR。歩いた所、これから歩く所
FADE = 0.4  # 秒


def _path(image, points, breaks, colour, width):
    """線を描く。breaks の点からは、前とつながずに描き始める。"""
    import cv2

    for part in np.split(points, [b for b in breaks if b < len(points)]):
        if len(part) > 1:
            cv2.polylines(image, [np.round(part * 16).astype(np.int32)], False, colour, width, cv2.LINE_AA, 4)


def _dot(image, at, radius, colour):
    import cv2

    cv2.circle(image, tuple(int(round(v * 16)) for v in at), int(radius * 16), colour, -1, cv2.LINE_AA, 4)


def background(job):
    """タイルを並べ、ルート全体を描いた地図。"""
    import cv2

    image = np.full((job["height"], job["width"], 3), 240, np.uint8)
    for x, y, file in job["tiles"]:
        tile = cv2.imread(file)
        if tile is None:
            raise RuntimeError(f"地図の画像を読めません: {file}")
        x0, y0, x1, y1 = max(0, x), max(0, y), min(job["width"], x + tile.shape[1]), min(job["height"], y + tile.shape[0])
        if x1 > x0 and y1 > y0:
            image[y0:y1, x0:x1] = tile[y0 - y:y1 - y, x0 - x:x1 - x]
    return image


def profile(metres, heights, now, width, height):
    """標高のグラフ。歩いた所を塗り、距離と標高を書く。"""
    import cv2

    image, low, high = np.full((height, width, 3), 255, np.uint8), heights.min(), max(heights.max(), heights.min() + 30)
    text = height * 0.3
    xs = (metres - metres[0]) / max(1e-6, metres[-1] - metres[0]) * (width - 1)
    ys = height * 0.94 - (heights - low) / (high - low) * (height * 0.94 - text * 1.25)
    fill = lambda x, y, colour: cv2.fillPoly(image, [np.round(np.vstack([np.c_[x, y], [x[-1], height], [x[0], height]])).astype(np.int32)], colour)
    fill(xs, ys, (212, 212, 202))
    x = np.interp(now["metres"], metres, xs)
    done = xs <= x
    here = np.interp(x, xs, ys)
    fill(np.append(xs[done], x), np.append(ys[done], here), (120, 135, 240))
    _dot(image, (x, here), height * 0.065, DONE)
    label = f"{(now['metres'] - metres[0]) / 1000:.1f} km   {round(now['ele'])} m"
    cv2.putText(image, label, (int(width * 0.025), int(text)), cv2.FONT_HERSHEY_SIMPLEX, height / 170, (40, 40, 40), max(1, round(height / 90)), cv2.LINE_AA)
    return image


def draw(job):
    """コマごとの位置を描き、ffmpeg に渡す。同じ絵が続くときは描き直さない。"""
    import cv2

    base, route = background(job), np.array(job["route"], float)
    metres, heights = np.array(job["metres"], float), job["heights"] and np.array(job["heights"], float)
    line = max(3, round(job["width"] / 130))
    _path(base, route, job["breaks"], WHITE, line + 4)
    _path(base, route, job["breaks"], AHEAD, line)
    width, top, graph, foot = job["card"]["width"], job["card"]["map"], job["card"]["graph"], job["card"]["foot"]
    writer = subprocess.Popen(job["write"], stdin=subprocess.PIPE)
    last, made = None, None
    count = len(job["places"])
    for i, now in enumerate(job["places"]):
        key = None if now is None else (round(now["x"], 1), round(now["y"], 1), round(now["metres"] / 20))
        if made is None or key != last:
            image = base.copy()
            if now is not None:
                walked = np.vstack([route[:now["index"]], [now["x"], now["y"]]])
                _path(image, walked, job["breaks"], WHITE, line + 6)
                _path(image, walked, job["breaks"], DONE, line + 2)
                _dot(image, (now["x"], now["y"]), line * 2.4, WHITE)
                _dot(image, (now["x"], now["y"]), line * 1.7, DONE)
            parts = [cv2.resize(image, (width, top), interpolation=cv2.INTER_AREA)]
            if graph:
                parts.append(profile(metres, heights, now, width, graph) if now is not None else np.full((graph, width, 3), 255, np.uint8))
            parts.append(np.full((foot, width, 3), 60, np.uint8))  # 出典を書く帯
            made = np.dstack([np.vstack(parts), np.zeros((top + graph + foot, width), np.uint8)])
            last = key
        fade = min(1.0, (i + 1) / (FADE * job["fps"]), (count - i) / (FADE * job["fps"]))
        made[:, :, 3] = round(242 * fade)
        writer.stdin.write(made.tobytes())
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("地図の動画を書き出せませんでした")
    return {}


def corners(job):
    """四隅のうち、人と細かい物が少なく、動きの小さい隅を選ぶ。"""
    import cv2
    from people import People

    finder = People(job["person"], job["pose"], job["gpu"], job["threads"], 0.3)
    shots = [cv2.imread(f) for f in job["files"]]
    shots = [s for s in shots if s is not None]
    if not shots:
        raise RuntimeError("地図を出す場面のコマを読めませんでした")
    height, width = shots[0].shape[:2]
    small = [cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32) for s in shots]
    detail = np.mean([np.hypot(cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)) for s in small], 0)
    boxes = [b for s in shots for b in finder(s, heads=False)]
    scores = {}
    for name, (x, y, w, h) in job["places"].items():
        x0, y0, x1, y1 = int(x * width), int(y * height), int((x + w) * width), int((y + h) * height)
        covered = 0.0
        for b in boxes:
            across, down = min(x1, b[0] + b[2]) - max(x0, b[0]), min(y1, b[1] + b[3]) - max(y0, b[1])
            if across > 0 and down > 0:
                # 人のどれだけが隠れるか。大きく写る人ほど重く見る
                covered += across * down / (b[2] * b[3]) * (b[3] / height)
        scores[name] = round(float(covered / len(shots) * 100 + detail[y0:y1, x0:x1].mean() / 10), 3)
    return {"place": min(scores, key=scores.get), "scores": scores}


def main():
    command, job = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    try:
        result = {"draw": draw, "corners": corners}[command](job)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
