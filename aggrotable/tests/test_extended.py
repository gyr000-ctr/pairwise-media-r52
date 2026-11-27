"""题面约束的扩展验证（确定性部分）。

严格 300ms 性能口径用 ``python bench.py`` 单独测量；本文件只放一个宽松的
性能护栏，避免并行评测机高负载时把验收命令跑红。
"""

import math
import time

import pytest

import aggrotable
from aggrotable import (
    AggroTable,
    AggroTableError,
    InvalidAmount,
    InvalidDelta,
    InvalidDistance,
    InvalidDuration,
    InvalidHalfLife,
    InvalidTarget,
)

LN2 = math.log(2.0)


def analytic(v0, dt, hl):
    """解析式：v0 * 2 ** (-dt / hl)。"""
    return v0 * math.exp(-LN2 * dt / hl)


# ------------------------------------------------------------- 距离线性衰减 ≤1e-9
def test_distance_factor_closed_form():
    a = AggroTable(1.0, max_distance=10.0)
    for dist in (0.0, 0.5, 1.0, 3.3, 7.5, 9.999, 10.0, 15.0, 1e6):
        expected = max(0.0, 1.0 - dist / 10.0)
        assert abs(a.decay_factor(dist) - expected) <= 1e-9


def test_increment_matches_analytic_factor():
    a = AggroTable(1.0, max_distance=10.0)
    for dist in (0.0, 2.0, 5.0, 9.0):
        expected = 12.5 * max(0.0, 1.0 - dist / 10.0)
        assert abs(a.add("t%d" % dist, 12.5, dist) - expected) <= 1e-9


def test_default_max_distance():
    a = AggroTable(1.0)
    assert abs(a.add("t", 10.0, 10.0) - 9.0) <= 1e-9          # 1 - 10/100
    assert abs(a.add("u", 10.0, 50.0) - 5.0) <= 1e-9          # 1 - 50/100
    assert a.add("v", 10.0, 100.0) == 0.0                     # 射程边界
    assert a.add("w", 10.0, 3e9) == 0.0                       # 超出射程截断为 0


def test_out_of_range_target_gets_no_threat():
    a = AggroTable(1.0, max_distance=10.0)
    a.add("near", 1.0, 0.0)
    assert a.add("far", 100.0, 20.0) == 0.0
    assert a.target() == "near"


# ------------------------------------------------------------- 平局按加入序稳定
def test_tie_keeps_first_inserted():
    a = AggroTable(1.0)
    for name in ("a", "b", "c"):
        a.add(name, 5.0, 0.0)
    assert a.target() == "a"
    # 重复加仇恨不应改变加入序
    a.add("c", 0.0, 0.0)
    assert a.target() == "a"


def test_tie_after_challenger_touches_equal():
    a = AggroTable(1.0)
    a.add("a", 5.0, 0.0)
    a.add("b", 4.0, 0.0)
    a.add("b", 1.0, 0.0)  # b 追平 a，但 a 先加入
    assert a.target() == "a"
    a.add("b", 1e-9, 0.0)  # b 严格超过
    assert a.target() == "b"


def test_elapsed_time_does_not_change_ranking():
    a = AggroTable(2.0)
    a.add("a", 5.0, 0.0)
    a.add("b", 4.0, 0.0)
    for _ in range(50):
        a.tick(0.1)
        assert a.target() == "a"


# ------------------------------------------------------------- 嘲讽强制、最高优先级
def test_taunt_beats_higher_threat():
    a = AggroTable(1.0)
    a.add("a", 99.0, 0.0)
    a.taunt("b")
    assert a.target() == "b"
    a.add("a", 1000.0, 0.0)
    assert a.target() == "b"


def test_taunt_unknown_target_wins():
    a = AggroTable(1.0)
    a.add("a", 10.0, 0.0)
    a.taunt("ghost")
    assert a.target() == "ghost"


def test_taunt_duration_expires():
    a = AggroTable(1.0)
    a.add("a", 10.0, 0.0)
    a.taunt("b", 3.0)
    a.tick(2.9)
    assert a.target() == "b"
    a.tick(0.2)
    assert a.target() == "a"


def test_taunt_override_and_clear():
    a = AggroTable(1.0)
    a.taunt("x")
    a.taunt("y")
    assert a.target() == "y"
    a.clear_taunt()
    assert a.target() is None


def test_taunt_priority_only_wins_while_active():
    a = AggroTable(1.0)
    a.add("a", 10.0, 0.0)
    a.taunt("b", 1.0)
    a.tick(1.0)
    assert a.target() == "a"


# ------------------------------------------------------------- 半衰期精确 ≤1e-9
@pytest.mark.parametrize("hl", [0.1, 0.5, 1.0, 2.0, 3.333, 7.0])
@pytest.mark.parametrize("dt", [0.0, 0.1, 1.0, 2.5, 5.0, 20.0])
def test_decay_matches_analytic(hl, dt):
    a = AggroTable(hl)
    a.add("t", 10.0, 0.0)
    a.tick(dt)
    assert abs(a.threat("t") - analytic(10.0, dt, hl)) <= 1e-9


def test_exact_half_life():
    for hl in (0.5, 1.0, 2.5, 10.0):
        a = AggroTable(hl)
        a.add("t", 8.0, 0.0)
        a.tick(hl)
        assert abs(a.threat("t") - 4.0) <= 1e-12


def test_segmented_ticks_match_whole():
    whole = AggroTable(2.0)
    whole.add("a", 10.0, 0.0)
    whole.tick(6.0)

    pieces = AggroTable(2.0)
    pieces.add("a", 10.0, 0.0)
    for _ in range(60):
        pieces.tick(0.1)

    assert abs(pieces.threat("a") - whole.threat("a")) <= 1e-9


def test_many_targets_decay_to_zero_and_clear():
    a = AggroTable(1.0)
    a.add("t", 1.0, 0.0)
    a.tick(100.0)
    assert a.threat("t") == 0.0
    assert a.target() is None
    assert len(a) == 0


def test_add_after_decay_accumulates_on_decayed_value():
    a = AggroTable(1.0)
    a.add("t", 10.0, 0.0)
    a.tick(1.0)  # -> 5.0
    assert abs(a.add("t", 5.0, 0.0) - 10.0) <= 1e-12


# ------------------------------------------------------------- 非法输入可区分
def test_error_types_are_distinct():
    types = {
        InvalidHalfLife,
        InvalidDistance,
        InvalidAmount,
        InvalidDelta,
        InvalidDuration,
        InvalidTarget,
    }
    assert len(types) == 6
    for exc in types:
        assert issubclass(exc, ValueError)
        assert issubclass(exc, AggroTableError)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "x", None])
def test_bad_half_life(bad):
    with pytest.raises(InvalidHalfLife):
        AggroTable(bad)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "x", None])
def test_bad_distance(bad):
    with pytest.raises(InvalidDistance):
        AggroTable(1.0).add("t", 1.0, bad)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "x"])
def test_bad_amount(bad):
    with pytest.raises(InvalidAmount):
        AggroTable(1.0).add("t", bad, 0.0)


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "x"])
def test_bad_dt(bad):
    with pytest.raises(InvalidDelta):
        AggroTable(1.0).tick(bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), "x"])
def test_bad_duration(bad):
    with pytest.raises(InvalidDuration):
        AggroTable(1.0).taunt("t", bad)


def test_error_does_not_mutate_state():
    a = AggroTable(1.0)
    a.add("t", 10.0, 0.0)
    with pytest.raises(InvalidDistance):
        a.add("t", 5.0, -1.0)
    assert a.threat("t") == 10.0


def test_bad_max_distance():
    with pytest.raises(InvalidDistance):
        AggroTable(1.0, max_distance=0.0)


def test_non_hashable_target():
    with pytest.raises(InvalidTarget):
        AggroTable(1.0).add(["x"], 1.0, 0.0)


def test_errors_also_catchable_as_value_error():
    with pytest.raises(ValueError):
        AggroTable(0.0)


# ------------------------------------------------------------- 性能护栏（宽松）
def test_100k_updates_under_loose_limit():
    a = AggroTable(1.0)
    for i in range(20):
        a.add("e%d" % i, 1.0, float(i))

    start = time.perf_counter()
    for i in range(100_000):
        a.add("e%d" % (i % 20), 0.5, float(i % 50))
        a.tick(0.01)
        a.target()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    # 题面口径是 300ms（严格测量见 bench.py）；这里放宽到 2s 防误报。
    assert elapsed_ms < 2000.0
