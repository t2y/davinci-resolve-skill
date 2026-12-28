"""テストを並べて実行する。`python3 -m test [-j 数] [名前の一部 …]`。

1 件ごとに空いているプロセスへ渡すので、長いテストがあっても、ほかが待たされない。
テストは環境変数を書き換えるので、スレッドではなくプロセスを分ける。
"""

import argparse
import contextlib
import io
import multiprocessing
import os
import sys
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def one(name):
    begin, result, said = time.monotonic(), unittest.TestResult(), io.StringIO()
    # 途中の知らせは、失敗したときだけ見せる
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        unittest.defaultTestLoader.loadTestsFromName(name).run(result)
    bad = [f"{kind}: {case}\n{text}{said.getvalue()[-1500:]}" for kind, found in (("FAIL", result.failures), ("ERROR", result.errors)) for case, text in found]
    if result.unexpectedSuccesses:
        bad.append(f"UNEXPECTED SUCCESS: {name}")
    return name, time.monotonic() - begin, result.testsRun, bad, [reason for _, reason in result.skipped]


def main():
    p = argparse.ArgumentParser(prog="python3 -m test")
    p.add_argument("-j", type=int, default=max(1, min(12, (os.cpu_count() or 2) * 2 // 3)), help="並べる数")
    p.add_argument("names", nargs="*", help="名前にこれを含むテストだけを実行する")
    a = p.parse_args()
    found = [c.id() for c in cases(unittest.defaultTestLoader.discover(os.path.join(ROOT, "test"), top_level_dir=ROOT))]
    wanted = [n for n in found if not a.names or any(part in n for part in a.names)]
    if not wanted:
        sys.exit("当てはまるテストがありません")
    begin, ran, bad, skipped, times = time.monotonic(), 0, [], [], []
    # 動画を作る重いテストを先に始め、最後に長い 1 件だけが残るのを防ぐ
    wanted.sort(key=lambda n: ("test_stabilize" not in n, "test_workflow" not in n))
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
    for seconds, name in sorted(times, reverse=True)[:5]:
        print(f"{seconds:6.1f} 秒  {name}")
    # 読み込めないテストや、数え漏れを、合格とみなさない
    missing = len(wanted) - len(times)
    print(f"{ran} 件、失敗 {len(bad)}、飛ばし {len(skipped)}、{time.monotonic() - begin:.0f} 秒 ({a.j} 並列)")
    sys.exit(1 if bad or missing or ran < len(wanted) else 0)
