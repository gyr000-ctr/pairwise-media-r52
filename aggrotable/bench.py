"""题面性能口径：10 万次更新不超过 300ms。

用法：``python bench.py``。分别测量几种典型 10 万次操作组合，任一组合超过
300ms 即以非零状态退出。仅使用标准库。
"""

import time

from aggrotable import AggroTable

LIMIT_MS = 300.0
N = 100_000


def bench_add_rotation():
    a = AggroTable(1.0)
    for i in range(N):
        a.add("e%d" % (i % 20), 1.0, float(i % 50))


def bench_add_distinct():
    a = AggroTable(1.0)
    for i in range(N):
        a.add("e%d" % i, 1.0, float(i % 50))


def bench_tick():
    a = AggroTable(1.0)
    for i in range(20):
        a.add("e%d" % i, 10.0, 0.0)
    for _ in range(N):
        a.tick(0.001)


def bench_mix():
    a = AggroTable(1.0)
    for i in range(20):
        a.add("e%d" % i, 5.0, 0.0)
    for i in range(N):
        a.add("e%d" % (i % 20), 0.5, float(i % 50))
        a.tick(0.005)
        a.target()


def bench_add_tick_target():
    a = AggroTable(1.0)
    for i in range(N):
        a.add("e%d" % (i % 50), 1.0, float(i % 80))
        a.tick(0.001)
        a.target()
        if i % 1000 == 0:
            a.taunt("e%d" % (i % 50), 0.5)


def main():
    cases = [
        ("add 轮转 20 目标", bench_add_rotation),
        ("add 10 万不同目标", bench_add_distinct),
        ("tick 10 万次(20 目标)", bench_tick),
        ("add+tick+target 混合", bench_mix),
        ("add+tick+target+taunt", bench_add_tick_target),
    ]
    worst = 0.0
    for name, fn in cases:
        fn()  # 预热
        start = time.perf_counter()
        fn()
        ms = (time.perf_counter() - start) * 1000.0
        worst = max(worst, ms)
        flag = "OK " if ms <= LIMIT_MS else "FAIL"
        print("[%s] %s: %6.1f ms (限 %.0f ms)" % (flag, name, ms, LIMIT_MS))
    if worst > LIMIT_MS:
        raise SystemExit("性能不达标：最差 %.1f ms > %.0f ms" % (worst, LIMIT_MS))
    print("\n全部 < %.0f ms，最差 %.1f ms" % (LIMIT_MS, worst))


if __name__ == "__main__":
    main()
