"""テストを並べて実行する。`python3 -m test [-j 数] [--part 1/8] [名前の一部 …]`。

1 件ごとに空いているプロセスへ渡すので、長いテストがあっても、ほかが待たされない。
テストは環境変数を書き換えるので、スレッドではなくプロセスを分ける。
"""

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import sys
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECONDS = os.path.join(ROOT, "test", "seconds.json")  # `--times` で書き直す。古くなっても、組の長さがそろわなくなるだけである
LONG, USUAL = 5, 2  # 秒。書き残すテストの長さと、書かれていないテストの長さ


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def one(name):
    begin, result, said = time.monotonic(), unittest.TestResult(), io.StringIO()
    # 途中の知らせで、結果が埋もれないようにする
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        unittest.defaultTestLoader.loadTestsFromName(name).run(result)
    bad = [f"{kind}: {case}\n{text}{said.getvalue()[-1500:]}" for kind, found in (("FAIL", result.failures), ("ERROR", result.errors)) for case, text in found]
    if result.unexpectedSuccesses:
        bad.append(f"UNEXPECTED SUCCESS: {name}")
    return name, time.monotonic() - begin, result.testsRun, bad, [reason for _, reason in result.skipped]


def width(cpus):
    # CPU の少ない環境では、残しておくと 1 つずつになってしまう
    return max(min(cpus, 4), min(12, cpus * 2 // 3))


def known():
    try:
        with open(SECONDS, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def ordered(names):
    # 最後に、長い 1 件だけが残るのを防ぐ
    times = known()
    return sorted(names, key=lambda n: (-times.get(n, USUAL), n))


def part_of(names, text):
    # 全体の時間は、いちばん長い組で決まる
    number, total = (int(v) for v in text.split("/"))
    if not 1 <= number <= total:
        raise ValueError(text)
    times, parts, sums = known(), [[] for _ in range(total)], [0.0] * total
    for name in ordered(names):
        least = sums.index(min(sums))
        parts[least].append(name)
        sums[least] += times.get(name, USUAL)
    return parts[number - 1]


def main():
    p = argparse.ArgumentParser(prog="python3 -m test")
    p.add_argument("-j", type=int, default=width(os.cpu_count() or 2), help="並べる数")
    p.add_argument("--part", default="1/1", help="分けた組のうち、実行する組 (例: 1/8)")
    p.add_argument("--times", action="store_true", help="長いテストの時間を test/seconds.json に書き直す。組を分ける時間の目安になる")
    p.add_argument("names", nargs="*", help="名前にこれを含むテストだけを実行する")
    a = p.parse_args()
    found = [c.id() for c in cases(unittest.defaultTestLoader.discover(os.path.join(ROOT, "test"), top_level_dir=ROOT))]
    wanted = part_of([n for n in found if not a.names or any(part in n for part in a.names)], a.part)
    if not wanted:
        sys.exit("当てはまるテストがありません")
    begin, ran, bad, skipped, times = time.monotonic(), 0, [], [], []
    with ProcessPoolExecutor(a.j, mp_context=multiprocessing.get_context("spawn")) as pool:
        for done in as_completed([pool.submit(one, n) for n in wanted]):
            name, seconds, count, problems, reasons = done.result()
            # 飛ばしたテストを実行した数に入れるかは、Python の版によって違う
            ran, times = ran + bool(count or reasons), [*times, (seconds, name)]
            bad += problems
            skipped += [f"{name}: {r}" for r in reasons]
            print("F" if problems else "s" if reasons else ".", end="", flush=True)
    print()
    for text in [*(f"SKIP: {s}" for s in skipped), *bad]:
        print(text)
    if a.times and not a.names and a.part == "1/1":
        with open(SECONDS, "w", encoding="utf-8") as f:
            json.dump({name: round(seconds) for seconds, name in sorted(times, key=lambda t: t[1]) if seconds >= LONG}, f, ensure_ascii=False, indent=2)
            f.write("\n")
    for seconds, name in sorted(times, reverse=True)[:5]:
        print(f"{seconds:6.1f} 秒  {name}")
    # 読み込めないテストや、数え漏れを、合格とみなさない
    missing = len(wanted) - len(times)
    print(f"組 {a.part}: 全 {len(found)} 件のうち {ran} 件、失敗 {len(bad)}、飛ばし {len(skipped)}、{time.monotonic() - begin:.0f} 秒 ({a.j} 並列)")
    sys.exit(1 if bad or missing or ran < len(wanted) else 0)
