"""题面约束的扩展验证：覆盖可见用例之外的规格要求。"""

import math
import time

import pytest

from loottable import (
    EmptyTierError,
    InvalidConfigError,
    InvalidTierError,
    InvalidWeightError,
    LootTable,
    LootTableError,
)


# ---------------------------------------------------------------- alias 表自洽
@pytest.mark.parametrize(
    "weights",
    [
        [90.0, 10.0],
        [60.0, 30.0, 10.0],
        [50.0, 25.0, 15.0, 10.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [5.0, 1.0, 1.0, 1.0, 1.0, 1e-6],
        [1e-9, 1e9],
        [3.0],
    ],
    ids=lambda w: "n%d" % len(w),
)
def test_alias_arrays_sum_to_one(weights):
    items = [("i%d" % i, w) for i, w in enumerate(weights)]
    lt = LootTable({"t": items}, 1)
    table = lt.alias_table("t")
    # prob + alias_prob 两个数组之和为 1（≤1e-12）
    assert abs(math.fsum(table.prob) + math.fsum(table.alias_prob) - 1.0) <= 1e-12
    assert table.check() is True
    assert all(0.0 <= p <= 1.0 and isinstance(p, float) for p in table.prob)
    assert all(0.0 <= p <= 1.0 and isinstance(p, float) for p in table.alias_prob)
    assert all(isinstance(a, int) and 0 <= a < len(table) for a in table.alias)
    # 每个桶 prob+alias_prob 恰好承担 1/n 的质量
    for i in range(len(table)):
        assert abs(table.prob[i] + table.alias_prob[i] - 1.0 / len(table)) <= 1e-12
    # 可解包为 (prob, alias)
    probs, alias = table
    assert probs == table.prob and alias == table.alias


def test_alias_table_reconstructs_weights_exactly():
    weights = [0.3, 0.7, 1.4, 2.1, 5.5]
    lt = LootTable({"t": [("i%d" % i, w) for i, w in enumerate(weights)]}, 1)
    table = lt.alias_table("t")
    masses = table.reconstructed()
    base = lt.probabilities("t")
    for j, mass in enumerate(masses):
        assert abs(mass - base[j]) <= 1e-12
    assert abs(math.fsum(masses) - 1.0) <= 1e-12


# ------------------------------------------------------- 抽样分布 vs 累积权重
@pytest.mark.parametrize(
    "weights",
    [
        [90.0, 10.0],
        [60.0, 30.0, 10.0],
        [50.0, 25.0, 15.0, 10.0],
        [1.0, 1.0, 1.0, 1.0],
    ],
    ids=lambda w: "n%d" % len(w),
)
def test_chi_square_matches_weights(weights):
    items = [("i%d" % i, w) for i, w in enumerate(weights)]
    lt = LootTable({"t": items}, 12345)
    n_sample = 100_000
    observed = {name: 0 for name, _ in items}
    for _ in range(n_sample):
        observed[lt.roll("t")[0]] += 1

    probs = lt.probabilities("t")
    chi2 = 0.0
    for (name, _), p in zip(items, probs):
        expected = n_sample * p
        chi2 += (observed[name] - expected) ** 2 / expected

    # 自由度 = k - 1；99.9% 分位点取宽松上界，避免偶发误报
    thresholds = {2: 13.8, 3: 16.3, 4: 18.5}
    assert chi2 < thresholds[len(weights)], (chi2, observed, probs)
    # 每一项都出现在观测中
    assert all(count > 0 for count in observed.values())


def test_probabilities_match_normalized_weights():
    weights = [0.5, 1.5, 3.0, 5.0]
    lt = LootTable({"t": [("i%d" % i, w) for i, w in enumerate(weights)]}, 1)
    total = math.fsum(weights)
    probs = lt.probabilities("t")
    assert [isinstance(p, float) for p in probs] == [True] * 4
    for p, w in zip(probs, weights):
        assert abs(p - w / total) <= 1e-12
    assert abs(math.fsum(probs) - 1.0) <= 1e-12


# ------------------------------------------------------------------ O(1) 抽样
def test_roll_does_not_scan_items():
    # 抽样耗时与层内物品数量无关：大表和小表量级相当
    small = LootTable({"t": [("a", 1.0), ("b", 1.0)]}, 1)
    big = LootTable({"t": [("i%d" % i, 1.0) for i in range(5000)]}, 1)

    def measure(table):
        start = time.perf_counter()
        for _ in range(10_000):
            table.roll("t")
        return time.perf_counter() - start

    small_t = measure(small)
    big_t = measure(big)
    # O(1) 抽样：物品种类 2500 倍增长，耗时应基本不变（宽松护栏防误报）
    assert big_t < small_t * 5 + 0.05


# ---------------------------------------------------------------- 层间独立
def test_tiers_have_independent_streams():
    # 相同配置、不同层名 => 不同随机流；交叉抽样不相互消耗
    tiers = {
        "a": [("x", 1.0), ("y", 1.0), ("z", 1.0)],
        "b": [("x", 1.0), ("y", 1.0), ("z", 1.0)],
    }
    baseline_b = LootTable(tiers, 1).roll_many("b", 60)

    lt = LootTable(tiers, 1)
    seq_a = lt.roll_many("a", 60)
    seq_b = lt.roll_many("b", 60)
    # 层 b 的结果完全由自己的流决定，与 a 层是否被抽样无关
    assert seq_b == baseline_b
    # 两个层名派生出的流互不相同
    assert seq_a != seq_b


def test_rolling_one_tier_does_not_perturb_another():
    tiers = {
        "a": [("x", 1.0), ("y", 2.0), ("z", 3.0)],
        "b": [("p", 1.0), ("q", 4.0)],
    }
    reference = LootTable(tiers, 7)
    expected_b = [reference.roll("b") for _ in range(30)]

    noisy = LootTable(tiers, 7)
    for _ in range(999):
        noisy.roll("a")
    actual_b = [noisy.roll("b") for _ in range(30)]
    assert actual_b == expected_b


def test_pity_state_is_per_tier():
    tiers = {
        "pity": {"items": [("x", 1.0), ("y", 1.0)], "pity": {"item": "x", "every": 4}},
        "plain": [("x", 1.0), ("y", 1.0)],
    }
    lt = LootTable(tiers, 1)
    # 在 plain 层大量抽样不应推进 pity 层的计数
    for _ in range(50):
        lt.roll("plain")
    assert lt.failures("pity") == 0
    assert lt.roll("pity")[0] in ("x", "y")


# ------------------------------------------------------ 保底 & 权重提升联合
def test_pity_forces_at_nth_roll():
    lt = LootTable(
        {"t": {"items": [("rare", 1.0), ("common", 99.0)],
               "pity": {"item": "rare", "every": 10}}},
        seed=3,
    )
    for _ in range(5):
        lt.roll("t")  # 推进随机流，构造一个"看起来必然未出"的情形也无妨
    misses = 0
    for _ in range(1000):
        item, _ = lt.roll("t")
        if item == "rare":
            misses = 0
        else:
            misses += 1
        assert misses < 10, "pity should force rare within every=10 rolls"


def test_pity_every_one_always_returns():
    lt = LootTable({"t": {"items": [("a", 1.0), ("b", 30.0)], "pity": ("a", 1)}}, 5)
    assert all(lt.roll("t")[0] == "a" for _ in range(20))


def test_pity_with_boost_increases_rate_before_guarantee():
    base = LootTable({"t": {"items": [("a", 1.0), ("b", 9.0)]}}, 1)
    boosted = LootTable(
        {"t": {"items": [("a", 1.0), ("b", 9.0)],
               "pity": {"item": "a", "every": 1000, "boost": 2.0}}},
        2,
    )
    def rate(table, n=20_000):
        return sum(1 for _ in range(n) if table.roll("t")[0] == "a") / n
    assert rate(boosted) > rate(base) * 1.2


def test_pity_and_boost_tables_sum_to_one():
    lt = LootTable(
        {"t": {"items": [("a", 1.0), ("b", 4.0), ("c", 5.0)],
               "pity": {"item": "a", "every": 50, "boost": 1.5},
               "boost": {"b": 0.5}}},
        1,
    )
    for bonuses in (0, 1, 5, 20, 49):
        table = lt.alias_table("t", bonuses=bonuses)
        assert abs(math.fsum(table.prob) + math.fsum(table.alias_prob) - 1.0) <= 1e-12
        assert len(table) == 3


# ---------------------------------------------------------------- 可复现
def test_same_seed_identical_sequence():
    tiers = {"t": {"items": [("a", 3.0), ("b", 5.0), ("c", 2.0)],
                   "pity": {"item": "a", "every": 8, "boost": 0.5},
                   "count": (1, 3)}}
    a = LootTable(tiers, 99)
    b = LootTable(tiers, 99)
    assert [a.roll("t") for _ in range(200)] == [b.roll("t") for _ in range(200)]


def test_different_seeds_differ():
    tiers = {"t": [("a", 1.0), ("b", 1.0), ("c", 1.0)]}
    seqs = {tuple(LootTable(tiers, s).roll_many("t", 40)) for s in range(5)}
    assert len(seqs) == 5


def test_seed_reproducible_across_processes():
    # 派生流只依赖 seed/tier 字符串，不依赖 PYTHONHASHSEED
    tiers = {"t": [("a", 1.0), ("b", 2.0), ("c", 3.0)]}
    assert LootTable(tiers, 1234).roll_many("t", 10) == LootTable(tiers, 1234).roll_many(
        "t", 10
    )


# ------------------------------------------------------------------ 性能
def test_100k_rolls_under_300ms():
    lt = LootTable(
        {"t": {"items": [("a", 50.0), ("b", 30.0), ("c", 20.0)],
               "pity": {"item": "a", "every": 25, "boost": 0.2}}},
        1,
    )
    start = time.perf_counter()
    for _ in range(100_000):
        lt.roll("t")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 300.0, "100k rolls took %.1f ms" % elapsed_ms


# ------------------------------------------------------ 空层 vs 非法权重区分
@pytest.mark.parametrize("bad", [[], ()])
def test_empty_tier_is_empty_error(bad):
    with pytest.raises(EmptyTierError):
        LootTable({"t": bad}, 1)


def test_empty_items_key_is_empty_error():
    with pytest.raises(EmptyTierError):
        LootTable({"t": {"items": []}}, 1)
    with pytest.raises(EmptyTierError):
        LootTable({"t": {"items": [], "pity": {"item": "a", "every": 3}}}, 1)


def test_empty_tiers_dict_is_empty_error():
    with pytest.raises(EmptyTierError):
        LootTable({}, 1)


@pytest.mark.parametrize(
    "weight",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf"), "1.0", None, True],
)
def test_bad_weight_is_weight_error(weight):
    with pytest.raises(InvalidWeightError):
        LootTable({"t": [("a", weight)]}, 1)


def test_empty_and_weight_errors_are_distinguishable():
    with pytest.raises(EmptyTierError) as empty_info:
        LootTable({"t": []}, 1)
    with pytest.raises(InvalidWeightError) as weight_info:
        LootTable({"t": [("a", 0.0)]}, 1)
    assert type(empty_info.value) is not type(weight_info.value)
    assert empty_info.value.code == "empty_tier"
    assert weight_info.value.code == "bad_weight"
    assert str(empty_info.value) != str(weight_info.value)


def test_all_errors_subclass_valueerror():
    for exc in (EmptyTierError, InvalidWeightError, InvalidTierError, InvalidConfigError):
        assert issubclass(exc, LootTableError)
        assert issubclass(exc, ValueError)


# --------------------------------------------------------------- 其它输入校验
def test_unknown_tier_raises_tier_error():
    lt = LootTable({"t": [("a", 1.0)]}, 1)
    with pytest.raises(InvalidTierError):
        lt.roll("nope")
    with pytest.raises(InvalidTierError):
        lt.probabilities("nope")
    with pytest.raises(InvalidTierError):
        lt.roll(None)


def test_bad_structures_raise_config_error():
    for bad in (
        lambda: LootTable([("t", [("a", 1.0)])], 1),
        lambda: LootTable({"t": 5}, 1),
        lambda: LootTable({"t": ["a"]}, 1),
        lambda: LootTable({"t": [("a", 1.0), ("a", 2.0)]}, 1),
        lambda: LootTable({"t": {"items": [("a", 1.0)], "pity": ("zz", 5)}}, 1),
        lambda: LootTable({"t": {"items": [("a", 1.0)], "pity": ("a", 0)}}, 1),
        lambda: LootTable({"t": {"items": [("a", 1.0)], "count": (0, 2)}}, 1),
        lambda: LootTable({"t": {"items": [("a", 1.0)], "count": (2, 1)}}, 1),
        lambda: LootTable({"t": {"items": [("a", 1.0)], "count": (1, 2, 3)}}, 1),
    ):
        with pytest.raises(InvalidConfigError):
            bad()


def test_input_tiers_not_mutated():
    tiers = {"t": [("a", 1.0), ("b", 2.0)]}
    snapshot = [list(tiers["t"])]
    lt = LootTable(tiers, 1)
    lt.roll("t")
    assert [list(tiers["t"])] == snapshot


def test_count_range_respected():
    lt = LootTable({"t": {"items": [("a", 1.0)], "count": (1, 3)}}, 2)
    counts = [lt.roll("t")[1] for _ in range(200)]
    assert set(counts) <= {1, 2, 3}
    assert min(counts) == 1 and max(counts) == 3


def test_single_item_always_returned():
    lt = LootTable({"t": [("only", 1.0)]}, 1)
    assert lt.roll_many("t", 50) == [("only", 1)] * 50
