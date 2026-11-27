"""abilitycost 规格补充测试：覆盖题面中可见用例之外的约束。"""

import math
import time

import pytest

import abilitycost
from abilitycost import (
    AbilityCost,
    AbilityCostError,
    CooldownError,
    InsufficientResourceError,
    InvalidCapError,
    InvalidCooldownError,
    InvalidCostError,
    UnknownResourceError,
)


# --------------------------------------------------------------- 多资源同时校验


def test_any_resource_insufficient_rejects_whole_cast():
    a = AbilityCost({"mana": 100.0, "rage": 50.0})
    assert a.cast({"mana": 10.0}, 0.0) is True
    # 法力充足、怒气不足：整体拒绝，法力一分不动
    assert a.cast({"mana": 5.0, "rage": 100.0}, 0.0) is False
    assert a.resource("mana") == 90.0
    assert a.resource("rage") == 50.0


def test_insufficient_reason_identifies_failing_resource():
    a = AbilityCost({"mana": 100.0, "rage": 50.0})
    assert a.cast({"rage": 100.0}, 0.0) is False
    reason = a.reason()
    assert reason.code == "insufficient"
    assert reason.resource == "rage"
    assert reason == "insufficient:rage"
    assert a.cast({"mana": 1000.0}, 0.0) is False
    assert a.reason().resource == "mana"
    assert a.reason() != "insufficient:rage"


def test_reason_is_none_after_success():
    a = AbilityCost({"mana": 100.0})
    assert a.cast({"mana": 1000.0}, 0.0) is False
    assert a.reason() is not None
    assert a.cast({"mana": 1.0}, 0.0) is True
    assert a.reason() is None


# --------------------------------------------------------- 扣除顺序 / 回滚


def test_cooldown_checked_before_resources():
    a = AbilityCost({"mana": 100.0})
    assert a.cast({"mana": 10.0}, 5.0, cd_key="fire") is True
    assert a.resource("mana") == 90.0
    # 冷却中：拒绝，且资源不被扣除
    assert a.cast({"mana": 10.0}, 5.0, cd_key="fire") is False
    assert a.resource("mana") == 90.0
    assert a.reason().code == "cooldown"


def test_cooldown_keys_are_independent():
    a = AbilityCost({"mana": 100.0})
    a.cast({"mana": 10.0}, 5.0, cd_key="fire")
    assert a.cast({"mana": 10.0}, 5.0, cd_key="ice") is True
    assert a.cooldown("fire") == 5.0
    assert a.cooldown("ice") == 5.0


def test_cooldown_expires_with_tick():
    a = AbilityCost({"mana": 100.0})
    assert a.cast({"mana": 10.0}, 2.0, cd_key="fire") is True
    a.tick(1.0)
    assert a.cast({"mana": 10.0}, 2.0, cd_key="fire") is False
    a.tick(1.0)
    assert a.cast({"mana": 10.0}, 2.0, cd_key="fire") is True


def test_default_cooldown_key_is_insertion_order_independent():
    # 同一实例内：先以 A 顺序施放，再以相反顺序施放同一份消耗，应命中同一冷却键
    a = AbilityCost({"mana": 10.0, "rage": 10.0})
    assert a.cast({"mana": 1.0, "rage": 1.0}, 5.0) is True
    assert a.cast({"rage": 1.0, "mana": 1.0}, 5.0) is False
    assert a.reason().code == "cooldown"
    # 两个新实例在相反顺序下也应得到相同的默认冷却键
    b = AbilityCost({"mana": 10.0, "rage": 10.0})
    c = AbilityCost({"mana": 10.0, "rage": 10.0})
    assert b._resolve_key(None, [("mana", 1.0), ("rage", 1.0)]) == c._resolve_key(
        None, [("rage", 1.0), ("mana", 1.0)]
    )


@pytest.mark.parametrize(
    "cost, cd",
    [
        ({"mana": 100.0 + 1e-9}, 0.0),   # 差一点点
        ({"mana": 200.0, "rage": 1e9}, 3.0),
    ],
)
def test_failed_cast_rolls_back_within_tolerance(cost, cd):
    a = AbilityCost({"mana": 100.0, "rage": 50.0})
    a.cast({"mana": 3.0, "rage": 2.0}, 0.0)
    before = (
        a.resource("mana"),
        a.resource("rage"),
        a.cooldown(()),
    )
    assert a.cast(cost, cd) is False
    after = (a.resource("mana"), a.resource("rage"), a.cooldown(()))
    assert max(abs(x - y) for x, y in zip(before, after)) <= 1e-12


def test_invalid_params_produce_no_state_change():
    a = AbilityCost({"mana": 100.0})
    a.cast({"mana": 10.0}, 0.0)
    before = a.resource("mana")
    for bad in (lambda: a.cast({"mana": math.nan}, 0.0),
                lambda: a.cast({"mana": 1.0}, -1.0),
                lambda: a.cast({"zzz": 1.0}, 0.0)):
        with pytest.raises(AbilityCostError):
            bad()
    assert a.resource("mana") == before


# --------------------------------------------------------------- 上下限钳制


def test_initial_resource_is_cap():
    a = AbilityCost({"mana": 100.0})
    assert a.resource("mana") == 100.0
    assert a.cap("mana") == 100.0


def test_resource_never_negative_even_with_oversized_negative_cost():
    a = AbilityCost({"mana": 100.0})
    assert a.cast({"mana": -1e9}, 0.0) is True
    assert a.resource("mana") == 100.0  # 回复溢出钳制到上限


def test_exhausted_resource_blocks_and_stays_at_zero():
    a = AbilityCost({"mana": 1.0})
    assert a.cast({"mana": 1.0}, 0.0) is True
    assert a.resource("mana") == 0.0
    assert a.cast({"mana": 0.001}, 0.0) is False
    assert a.resource("mana") == 0.0


def test_resource_is_float():
    a = AbilityCost({"mana": 100})
    assert isinstance(a.resource("mana"), float)
    assert isinstance(a.cap("mana"), float)


# ------------------------------------------------------------ 非法输入区分


@pytest.mark.parametrize(
    "factory, code",
    [
        (lambda: AbilityCost({}), "bad_caps"),
        (lambda: AbilityCost({"m": 0.0}), "bad_caps"),
        (lambda: AbilityCost({"m": -1.0}), "bad_caps"),
        (lambda: AbilityCost({"m": math.nan}), "bad_caps"),
        (lambda: AbilityCost({"m": math.inf}), "bad_caps"),
        (lambda: AbilityCost(["m"]), "bad_caps"),
        (lambda: AbilityCost({"m": 1.0}).cast({"zz": 1.0}, 0.0), "bad_cost"),
        (lambda: AbilityCost({"m": 1.0}).cast({"m": math.nan}, 0.0), "bad_cost"),
        (lambda: AbilityCost({"m": 1.0}).cast({"m": math.inf}, 0.0), "bad_cost"),
        (lambda: AbilityCost({"m": 1.0}).cast({"m": None}, 0.0), "bad_cost"),
        (lambda: AbilityCost({"m": 1.0}).cast({}, -1.0), "bad_cd"),
        (lambda: AbilityCost({"m": 1.0}).cast({}, math.nan), "bad_cd"),
        (lambda: AbilityCost({"m": 1.0}).cast({}, math.inf), "bad_cd"),
    ],
)
def test_invalid_inputs_raise_distinguishable_valueerror(factory, code):
    with pytest.raises(ValueError) as info:
        factory()
    assert isinstance(info.value, AbilityCostError)
    assert info.value.code == code


def test_error_taxonomy_relationship():
    assert issubclass(UnknownResourceError, InvalidCostError)
    assert issubclass(InsufficientResourceError, AbilityCostError)
    assert issubclass(CooldownError, AbilityCostError)
    assert issubclass(InvalidCapError, ValueError)
    assert issubclass(InvalidCooldownError, ValueError)


def test_unknown_resource_in_query_raises():
    a = AbilityCost({"mana": 100.0})
    with pytest.raises(UnknownResourceError):
        a.resource("zz")


# ----------------------------------------------------------------- 语义/确定


def test_zero_cost_is_allowed_and_returns_bool():
    a = AbilityCost({"mana": 100.0})
    result = a.cast({}, 0.0)
    assert result is True
    assert isinstance(result, bool)
    assert a.resource("mana") == 100.0


def test_deterministic_across_instances():
    def run():
        a = AbilityCost({"mana": 100.0, "rage": 50.0})
        a.cast({"mana": 10.0, "rage": 5.0}, 0.0)
        a.cast({"mana": 100.0}, 0.0)
        return a.resource("mana"), a.resource("rage"), str(a.reason())

    assert run() == run()


def test_no_alias_between_caps_and_state():
    caps = {"mana": 100.0}
    a = AbilityCost(caps)
    a.cast({"mana": 50.0}, 0.0)
    assert caps == {"mana": 100.0}
    assert a.cap("mana") == 100.0


# --------------------------------------------------------------------- 性能


def test_100k_casts_under_300ms():
    a = AbilityCost({"mana": 1e9, "rage": 1e9})
    start = time.perf_counter()
    for _ in range(100_000):
        a.cast({"mana": 1.0, "rage": 0.5}, 0.0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 300.0, "100k casts took %.1f ms" % elapsed_ms
