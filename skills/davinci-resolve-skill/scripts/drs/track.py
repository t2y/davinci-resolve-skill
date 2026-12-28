"""GPX の読み取り、撮影の時刻との照合、地図を出す場面の決定、地図の画像の取得。"""

import bisect
import math
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
from datetime import UTC, datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path

from .media import name_time
from .util import SkillError, cache_root, info, private_dir

# 出典は、地図を出している間は必ず画面に出す。消す設定は作らない
MAPS = {"gsi-pale": {
    "url": "https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png", "tile": 256, "zoom": (5, 18),
    "shown": "地理院タイルにルートを追記", "plain": "GSI Tiles, route added",
    "credit": "地図の出典：国土地理院「地理院タイル（淡色地図）」にルートと現在地を追記して作成 https://maps.gsi.go.jp/development/ichiran.html"}}
SOURCE = "gsi-pale"
EARTH = 6371000
SHORTEST = 2.5  # 秒。これより短い場面には出さない。読み取れないためである
PIXELS = 1100  # 地図の画像の大きさの目安。4K の画面の隅に出しても粗くならない
MARGIN = 0.12  # ルートの周りに残す余白 (ルートの大きい方の辺に対する割合)


def read(path: str) -> list:
    """[(時刻, 緯度, 経度, 標高), …]。時刻の無い点は使わない。"""
    file = Path(path).expanduser()
    if not file.is_file():
        raise SkillError(f"GPX のファイルがありません: {file}")
    try:
        root = ElementTree.parse(file).getroot()
    except ElementTree.ParseError as e:
        raise SkillError(f"GPX として読めません: {file} ({e})") from e
    points = []
    for p in root.iter():
        if not str(p.tag).endswith("}trkpt") and p.tag != "trkpt":
            continue
        inside = {str(c.tag).rpartition("}")[2]: (c.text or "").strip() for c in p}
        try:
            when = datetime.fromisoformat(inside["time"].replace("Z", "+00:00"))
            tall = float(inside["ele"]) if inside.get("ele") else None
            points.append((when if when.tzinfo else when.replace(tzinfo=UTC), float(p.get("lat")), float(p.get("lon")), tall))
        except (KeyError, ValueError, TypeError):
            continue
    points.sort(key=lambda p: p[0])
    unique = [p for i, p in enumerate(points) if not i or p[0] > points[i - 1][0]]
    if len(unique) < 2:
        raise SkillError(f"{file} に、時刻の付いた軌跡がありません。時刻を含めて書き出した GPX を使ってください")
    return unique


def distance(a: tuple, b: tuple) -> float:
    """2 点の間の距離 (m)。"""
    y = math.radians((a[1] + b[1]) / 2)
    return EARTH * math.hypot(math.radians(b[1] - a[1]), math.radians(b[2] - a[2]) * math.cos(y))


class Track:
    def __init__(self, path: str):
        self.points = read(path)
        self.clock = [p[0].timestamp() for p in self.points]
        self.metres = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self.metres.append(self.metres[-1] + distance(a, b))

    def at(self, clock: float) -> dict | None:
        """その時刻の位置。GPX の点の間は、時刻の割合で補う。範囲の外なら None。"""
        if not self.clock[0] <= clock <= self.clock[-1]:
            return None
        i = min(len(self.clock) - 1, max(1, bisect.bisect_left(self.clock, clock)))
        part = (clock - self.clock[i - 1]) / (self.clock[i] - self.clock[i - 1])
        a, b = self.points[i - 1], self.points[i]
        mix = lambda x, y: None if x is None or y is None else x + (y - x) * part
        return {"index": i, "lat": mix(a[1], b[1]), "lon": mix(a[2], b[2]), "ele": mix(a[3], b[3]), "metres": mix(self.metres[i - 1], self.metres[i])}


def _nearest(a: tuple, b: tuple, spot: tuple) -> float:
    """点 a と b を結ぶ線と、spot との、最も近い所の距離 (m)。"""
    flat = lambda p: (math.radians(p[2] - spot[2]) * math.cos(math.radians(spot[1])) * EARTH, math.radians(p[1] - spot[1]) * EARTH)
    (x, y), (x2, y2) = flat(a), flat(b)
    dx, dy = x2 - x, y2 - y
    part = min(1.0, max(0.0, -(x * dx + y * dy) / (dx * dx + dy * dy))) if dx or dy else 0.0
    return math.hypot(x + dx * part, y + dy * part)


class View:
    """軌跡のうち、地図に出してよい所。ルートの始めと終わりから、直線で hide m より近い所を除く。

    歩いた距離で除くと、出発の前にとどまった分や近所を回った分も数えて、離れる前に隠し終わってしまう。
    途中で近くに戻る所も除くので、線は途切れることがある。breaks は、線が改めて始まる点の番号である。
    """

    def __init__(self, track: Track, hide: float):
        self.track, self.points, self.metres, self.breaks, self.index = track, [], [], [], {}
        ends, rows = (track.points[0], track.points[-1]), track.points
        for i in range(1, len(rows)):
            if hide and min(_nearest(rows[i - 1], rows[i], e) for e in ends) < hide:
                continue
            if i - 1 not in self.index:
                if self.points:
                    self.breaks.append(len(self.points))
                self.metres.append(self.metres[-1] if self.metres else 0.0)
                self.points.append(rows[i - 1])
            self.metres.append(self.metres[-1] + track.metres[i] - track.metres[i - 1])
            self.points.append(rows[i])
            self.index[i] = len(self.points) - 1
        if not self.points:
            raise SkillError("map.hide_ends_m が長すぎて、ルートが残りません。始めと終わりから、これより離れた所が要ります")

    def find(self, here: dict | None) -> dict | None:
        """at() で求めた位置の、出してよい所の中での番号と距離。隠す所なら None。"""
        if here is None or here["index"] not in self.index:
            return None
        i = self.index[here["index"]]
        return {**here, "index": i, "metres": self.metres[i - 1] + here["metres"] - self.track.metres[here["index"] - 1]}


def shot_clock(source: dict) -> float | None:
    """撮影を始めた時刻 (UNIX 時間)。

    ファイル名の時刻は、現地の時刻のことが多い。埋め込まれた時刻 (UTC) との差から、時差を求める。
    埋め込まれた時刻は、録画の始まりとみなす。それでは時差として合わず、録画の終わりとみなせば合うときだけ、終わりとして扱う。
    """
    named, made = name_time(source), None
    if source.get("created"):
        try:
            made = datetime.fromisoformat(source["created"].replace("Z", "+00:00"))
        except ValueError:
            made = None
    if not named:
        return made.timestamp() if made else None
    if made:
        gap = (named - made.replace(tzinfo=None)).total_seconds()
        whole = lambda g: abs(g - round(g / 1800) * 1800) <= 60  # 時差は 30 分の倍数で、時計の差は 1 分以内とみなす
        ended = gap + (source.get("duration") or 0)
        if not whole(gap) and whole(ended):
            gap = ended
        quarters = round(gap / 900)
        # 差が無いときは、埋め込まれた時刻も現地の時刻だとみなす
        if quarters and abs(quarters) <= 14 * 4:
            return named.replace(tzinfo=timezone(timedelta(minutes=15 * quarters))).timestamp()
    return named.astimezone().timestamp()


def clock_at(scene: dict, seconds: float) -> float | None:
    """場面の始めから seconds 秒 (完成品の秒) の、撮影の時刻。"""
    begin = shot_clock(scene["file"])
    if begin is None:
        return None
    return begin + scene["params"]["map"]["offset_seconds"] + scene["first"] / float(Fraction(scene["file"]["fps"])) + seconds * scene["speed"]


def choose(scenes: list, highlights: list = ()) -> tuple:
    """地図を出す場面と、出す長さを決める。戻り値は (軌跡, {場面の番号: 秒数})。

    始めと終わり、早送りにしないと決めた区間、前に出した所から every_km 進んだ所に出す。
    """
    p = scenes[0]["params"]["map"]
    if not p["track"]:
        return None, {}
    track, shown, last, seen = Track(p["track"]), {}, None, False
    view = View(track, p["hide_ends_m"])
    passing = []  # 進んだことだけを理由に出す場面と、その位置
    fit = lambda s: s["seconds"] >= SHORTEST and s["params"]["map"]["show"] != "off"
    able = [s for s in scenes if fit(s)]
    marked = {next((s["id"] for s in able if s["source"] == h["source"] and s["kind"] == "normal" and s["start"] < h["end"] and h["start"] < s["stop"]), None) for h in highlights}
    for i, s in enumerate(able):
        clock = clock_at(s, 0)
        here = track.at(clock) if clock is not None else None
        seen = seen or here is not None
        if here is None:
            if s["params"]["map"]["show"] == "on":
                raise SkillError(f"場面 {s['id']} の撮影の時刻が GPX の範囲に入らないので、地図を出せません。{_ranges(track, scenes)}")
            continue
        if not view.find(here):
            if s["params"]["map"]["show"] == "on":
                raise SkillError(f"場面 {s['id']} は、map.hide_ends_m で隠した所なので、地図を出せません。show を off にするか、隠す距離を見直してください")
            continue
        far = last is None or abs(here["metres"] - last) >= s["params"]["map"]["every_km"] * 1000
        sure = not i or s is able[-1] or s["id"] in marked or s["params"]["map"]["show"] == "on"
        if far or sure:
            if sure:
                # すぐ前に進んだだけで出した所があれば、必ず出す方だけにする。続けて出ると、うるさく感じる
                for scene, metres in passing:
                    if abs(here["metres"] - metres) < s["params"]["map"]["every_km"] * 1000:
                        shown.pop(scene, None)
            else:
                passing.append((s["id"], here["metres"]))
            shown[s["id"]], last = min(s["params"]["map"]["seconds"], s["seconds"]), here["metres"]
    if able and not seen:
        raise SkillError(f"動画の撮影の時刻と GPX の時刻が重なりません。{_ranges(track, scenes)}")
    return track, shown


def _ranges(track: Track, scenes: list) -> str:
    text = lambda c: "不明" if c is None else datetime.fromtimestamp(c).strftime("%Y-%m-%d %H:%M:%S")
    clocks = [c for s in scenes if (c := clock_at(s, 0)) is not None]
    return (f"GPX は {text(track.clock[0])} から {text(track.clock[-1])}、動画は {text(min(clocks, default=None))} から {text(max(clocks, default=None))} です。"
            "カメラの時計がずれていれば、map.offset_seconds で直してください")


# 地図の画像
def pixel(lat: float, lon: float, zoom: int, tile: int = 256) -> tuple:
    """ウェブメルカトル図法での、画像の中の位置。"""
    size = tile * 2 ** zoom
    return (lon + 180) / 360 * size, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * size


def frame(view: View) -> dict:
    """地図に入れる範囲と、使う縮尺を決める。隠した所は、範囲を決めるのに使わない。"""
    spec, points = MAPS[SOURCE], view.points
    for zoom in range(spec["zoom"][1], spec["zoom"][0] - 1, -1):
        xs, ys = zip(*(pixel(p[1], p[2], zoom, spec["tile"]) for p in points))
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        side = max(width, height, 200)
        # 細長いルートでも、読める形の地図にする
        w, h = max(width, side * 0.75) + 2 * MARGIN * side, max(height, side * 0.6) + 2 * MARGIN * side
        if max(w, h) <= PIXELS:
            break
    x, y = (max(xs) + min(xs) - w) / 2, (max(ys) + min(ys) - h) / 2
    return {"zoom": zoom, "x": int(x), "y": int(y), "width": int(w), "height": int(h)}


def tiles(area: dict) -> list:
    """要る地図の画像を、手元に無い分だけ取る。戻り値は [x, y, ファイル] の並び。"""
    spec, z, out = MAPS[SOURCE], area["zoom"], []
    folder, size = private_dir(cache_root() / "tiles" / SOURCE), spec["tile"]
    wanted = [(x, y) for y in range(area["y"] // size, (area["y"] + area["height"]) // size + 1)
              for x in range(area["x"] // size, (area["x"] + area["width"]) // size + 1)]
    missing = [t for t in wanted if not (folder / f"{z}-{t[0]}-{t[1]}.png").is_file()]
    if missing:
        info(f"地図の画像を {len(missing)} 枚、{spec['url'].split('/')[2]} から取ります。GPX は送りませんが、地図の範囲は伝わります")
    for x, y in wanted:
        file = folder / f"{z}-{x}-{y}.png"
        if not file.is_file():
            _fetch(spec["url"].format(z=z, x=x, y=y), file)
            time.sleep(0.1)  # 続けて取るときに、相手に負担をかけない
        out.append([x * size - area["x"], y * size - area["y"], str(file)])
    return out


def _fetch(url: str, file: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "davinci-resolve-skill"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise SkillError("この範囲の地図がありません。国土地理院の地図は、日本の範囲だけにあります") from e
        raise SkillError(f"地図の画像を取れませんでした ({e.code}): {url}") from e
    except OSError as e:
        raise SkillError(f"地図の画像を取れませんでした。ネットワークを確かめてください: {e}") from e
    part = file.with_suffix(".part")
    part.write_bytes(data)
    part.replace(file)
