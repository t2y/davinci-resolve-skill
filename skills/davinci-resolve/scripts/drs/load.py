"""並べすぎると、メモリーが足りずに失敗したり、PC のほかの作業が止まったりする。"""

import threading
from collections import deque
from concurrent.futures import FIRST_EXCEPTION, Executor, wait
from contextlib import contextmanager
from pathlib import Path

from .analyze import gpu
from .util import SkillError, run

RENDER_GPU = 2.2e9  # バイト。4K の書き出し 1 本で、約 1.9 GB 使った


def free_memory() -> float:
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0.0


def free_gpu() -> float:
    """空きが分からなくても、1 つずつなら進められる。"""
    try:
        found = run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture=True, check=False, timeout=30)
    except SkillError:
        return 0.0
    first = found.stdout.split()[:1]
    return int(first[0]) * 1024 ** 2 if found.returncode == 0 and first and first[0].isdigit() else 0.0


def renders() -> int:
    """GPU があっても、4K のコマの受け渡しで待つので、1 本では CPU も GPU も 2 割ほどしか使わない。"""
    return 2 if gpu() and free_gpu() >= 2 * RENDER_GPU else 1


class Stopped(Exception):
    """ほかの仕事が失敗したか、中断されたので、始めなかった。"""


class Halt:
    """仕事の中から別の仕事を並べると、取り消しただけでは、動いているほかの仕事が次を始めてしまう。"""

    def __init__(self):
        self.now, self.error, self.lock = False, None, threading.Lock()

    def call(self, error: BaseException) -> None:
        with self.lock:
            self.now = True
            if self.error is None and not isinstance(error, Stopped):
                self.error = error

    def check(self) -> None:
        if self.now:
            raise Stopped


def each(pool: Executor, do, items, halt: Halt | None = None) -> list:
    """1 つ失敗したら、まだ始めていない仕事を始めない。残りが終わるまで待つと、失敗が伝わるのが数十分遅れる。"""
    halt = halt or Halt()

    def one(item):
        halt.check()
        try:
            return do(item)
        except BaseException as e:
            halt.call(e)
            raise

    try:
        jobs = [pool.submit(one, item) for item in items]
        wait(jobs, return_when=FIRST_EXCEPTION)
        if failed := next((j for j in jobs if j.done() and j.exception()), None):
            # 先に止まった仕事の側から見ると、もとの失敗が分からない
            raise halt.error or failed.exception()
        return [j.result() for j in jobs]
    except BaseException as e:
        halt.call(e)
        raise


class Room:
    """1 つで上限を超える仕事も、ほかに何も動いていなければ通す。並んだ順に通さないと、大きい仕事がいつまでも待つ。"""

    def __init__(self, limit: float):
        self.limit, self.used, self.changed, self.queue = limit, 0.0, threading.Condition(), deque()

    @contextmanager
    def take(self, size: float):
        turn = object()
        with self.changed:
            self.queue.append(turn)
            try:
                self.changed.wait_for(lambda: self.queue[0] is turn and (not self.used or self.used + size <= self.limit))
                self.used += size
            finally:
                self.queue.remove(turn)
                self.changed.notify_all()
        try:
            yield
        finally:
            with self.changed:
                self.used -= size
                self.changed.notify_all()


class Crew:
    """場面をまたいで、区間を並べて進める。"""

    def __init__(self, pool: Executor, limit: float, looks: int):
        self.pool, self.room, self.looks, self.halt = pool, Room(limit), threading.BoundedSemaphore(looks), Halt()

    def run(self, do, items) -> list:
        return each(self.pool, do, items, self.halt)

    @contextmanager
    def look(self):
        with self.looks:
            self.halt.check()
            yield

    @contextmanager
    def take(self, size: float):
        with self.room.take(size):
            # 空きを待っている間に、止まっていることがある
            self.halt.check()
            yield
