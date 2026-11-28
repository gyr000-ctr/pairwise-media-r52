"""loottable 核心 API：分层掉落表（alias method，仅标准库）。

设计要点
--------
* 每层在构造时独立构建 alias 表；抽样 O(1)：两次 ``random()`` 与一次比较。
* 每层由 ``seed`` + 层名经 SHA-256 派生**独立随机流**，层与层之间互不污染，
  同种子同配置完全可复现（不依赖 PYTHONHASHSEED）。
* ``probabilities(tier)`` 返回基础分布（归一化权重），和恒为 1（误差 ≤1e-12）。
* ``alias_table(tier)`` 返回 :class:`AliasTable`：``prob`` 为「直接取本桶主项」的
  概率，``alias_prob`` 为「转发给别名项」的概率；两个概率数组之和为 1（≤1e-12），
  且按 ``prob[i] + alias_prob[i]`` 逐桶重建可还原归一化权重分布。
* 保底（pity）与权重提升（boost）可联合配置：连续未出保底物品时其有效权重按
  ``1 + boost * failures`` 放大；连续 ``every - 1`` 次未出后第 ``every`` 次必出。
* 空层抛 ``EmptyTierError``，非法权重抛 ``InvalidWeightError``，两者互不混淆；
  它们都是 ``ValueError`` 的子类，且带 ``code`` 属性便于区分。
"""

import hashlib
import math
import random

__all__ = [
    "LootTable",
    "AliasTable",
    "LootTableError",
    "EmptyTierError",
    "InvalidWeightError",
    "InvalidTierError",
    "InvalidConfigError",
]

# 概率求和允许误差
_SUM_TOL = 1e-12

# 无保底时权重提升的连续未出次数上限，避免变体表无限增长
_MAX_BOOST_FAILURES = 100


class LootTableError(ValueError):
    """所有配置/输入错误的基类（仍属于 ValueError）。"""

    code = "loottable_error"


class EmptyTierError(LootTableError):
    """空层：层内没有任何掉落项（与非法权重可区分）。"""

    code = "empty_tier"


class InvalidWeightError(LootTableError):
    """非法权重：非数值、NaN、inf、<= 0 或权重和不为正。"""

    code = "bad_weight"


class InvalidTierError(LootTableError):
    """请求了不存在的层。"""

    code = "bad_tier"


class InvalidConfigError(LootTableError):
    """其它配置错误（结构、保底参数、数量区间等）。"""

    code = "bad_config"


# ---------------------------------------------------------------------------
# alias 表
# ---------------------------------------------------------------------------
def _scaled_weights(weights):
    """按最大权重缩放，返回 (scaled, total)，避免极大权重导致溢出。"""
    if not weights:
        raise EmptyTierError("tier must contain at least one item")
    scale = max(weights)
    if not math.isfinite(scale) or scale <= 0.0:
        raise InvalidWeightError("tier weight sum must be finite and > 0")
    scaled = [w / scale for w in weights]
    total = math.fsum(scaled)
    if not math.isfinite(total) or total <= 0.0:
        raise InvalidWeightError("tier weight sum must be finite and > 0")
    return scaled, total


def _build_accept(weights):
    """Walker alias 表：返回 ``(accept, alias)``。

    ``accept[i]`` 是桶 i 直接取主项的概率（∈[0, 1]）；另 ``1 - accept[i]`` 的
    质量转发给 ``alias[i]``。每个桶的总质量恰为 ``1 / n``。
    """
    n = len(weights)
    scaled, total = _scaled_weights(weights)
    accept = [(s * n) / total for s in scaled]
    alias = [0] * n
    small = []
    large = []
    for i, p in enumerate(accept):
        if p < 1.0:
            small.append(i)
        else:
            large.append(i)

    while small and large:
        s = small.pop()
        l = large.pop()
        alias[s] = l
        accept[l] = accept[l] + accept[s] - 1.0
        if accept[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    # 收尾：剩余项理论上恰为 1.0；夹紧吸收浮点误差
    for i in small:
        accept[i] = 1.0
    for i in large:
        accept[i] = 1.0

    return accept, alias


class AliasTable:
    """单层 alias 表的只读视图（概率与别名两个数组）。

    两个概率数组之和恒为 1::

        prob[i]        : P(桶 i 直接产出主项)
        alias_prob[i]  : P(桶 i 转发给 alias[i])
        prob[i] + alias_prob[i] == 1 / n
        sum(prob) + sum(alias_prob) == 1     (≤ 1e-12)

    且对任意物品 j，``prob[j] + sum_{i: alias[i]==j} alias_prob[i]`` 等于其
    归一化权重。``accept`` 为标准 Walker 形式（``u < accept[i]`` 取主项）。
    """

    __slots__ = ("prob", "alias", "alias_prob", "accept", "n")

    def __init__(self, accept, alias):
        n = len(accept)
        if n == 0:
            raise EmptyTierError("tier must contain at least one item")
        self.n = n
        self.accept = list(accept)
        self.alias = list(alias)
        self.prob = [p / n for p in accept]
        self.alias_prob = [(1.0 - p) / n for p in accept]

    # 兼容 ``prob, alias = table.alias_table(tier)`` 的解包写法
    def __iter__(self):
        return iter((self.prob, self.alias))

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if index == 0:
            return self.prob
        if index == 1:
            return self.alias
        raise IndexError("AliasTable index out of range")

    def __repr__(self):
        return "AliasTable(n=%d)" % self.n

    def total(self):
        """两个概率数组之和（应为 1）。"""
        return math.fsum(self.prob) + math.fsum(self.alias_prob)

    def reconstructed(self):
        """按 alias 表重建每个物品的概率质量列表（和为 1）。"""
        n = self.n
        masses = [self.prob[i] for i in range(n)]
        for i in range(n):
            masses[self.alias[i]] += self.alias_prob[i]
        return masses

    # 语义化别名
    def per_item(self):
        """每个物品的总概率（等价于 :meth:`reconstructed`）。"""
        return self.reconstructed()

    def check(self):
        """校验题目要求的不变量，返回 ``True``（否则抛 AssertionError）。"""
        if abs(self.total() - 1.0) > _SUM_TOL:
            raise AssertionError("prob arrays do not sum to 1: %r" % (self.total(),))
        if any(not (0.0 <= p <= 1.0) for p in self.accept):
            raise AssertionError("accept out of range")
        if any(not (0 <= a < self.n) for a in self.alias):
            raise AssertionError("alias out of range")
        return True


def _normalize(weights):
    """归一化权重为概率列表，并保证 ``abs(sum - 1.0) <= 1e-12``。"""
    if not weights:
        raise EmptyTierError("tier must contain at least one item")
    scaled, divisor = _scaled_weights(weights)
    probs = [s / divisor for s in scaled]
    delta = 1.0 - math.fsum(probs)
    if delta:
        # 把余差并入最大项，避免破坏其余项的精度
        probs[max(range(len(probs)), key=probs.__getitem__)] += delta
    return probs


def _derived_seed(seed, tier):
    """由用户种子与层名派生独立的随机流种子（稳定于 PYTHONHASHSEED）。"""
    raw = "loottable:%s:%s" % (seed, tier)
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest(), "big")


# ---------------------------------------------------------------------------
# 配置解析
# ---------------------------------------------------------------------------
def _check_weight(weight, item, tier):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise InvalidWeightError(
            "tier %r item %r: weight must be a number, got %r" % (tier, item, weight)
        )
    value = float(weight)
    if not math.isfinite(value):
        raise InvalidWeightError(
            "tier %r item %r: weight must be finite, got %r" % (tier, item, weight)
        )
    if value <= 0.0:
        raise InvalidWeightError(
            "tier %r item %r: weight must be > 0, got %r" % (tier, item, weight)
        )
    return value


def _check_boost(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidConfigError("%s: boost must be a number" % (where,))
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise InvalidConfigError("%s: boost must be finite and >= 0" % (where,))
    return value


_PITY_KEYS = {"item", "target", "every", "n", "after", "boost", "multiplier"}


def _parse_pity(raw, tier):
    """接受 ``(item, every[, boost])`` 或 ``{"item"/..., "every"/..., "boost":...}``。"""
    if raw is None:
        return None
    if isinstance(raw, (tuple, list)):
        if len(raw) not in (2, 3):
            raise InvalidConfigError(
                "tier %r: pity tuple must be (item, every[, boost])" % (tier,)
            )
        item, every = raw[0], raw[1]
        boost = raw[2] if len(raw) == 3 else 0.0
    elif isinstance(raw, dict):
        item = raw.get("item", raw.get("target"))
        every = raw.get("every", raw.get("n", raw.get("after")))
        boost = raw.get("boost", raw.get("multiplier", 0.0))
        if item is None or every is None:
            raise InvalidConfigError(
                "tier %r: pity requires an item and an every/n value" % (tier,)
            )
        unknown = set(raw) - _PITY_KEYS
        if unknown:
            raise InvalidConfigError(
                "tier %r: unknown pity keys %s" % (tier, sorted(unknown))
            )
    else:
        raise InvalidConfigError("tier %r: pity must be tuple or dict" % (tier,))

    if not isinstance(item, str) or not item:
        raise InvalidConfigError("tier %r: pity item must be a non-empty str" % (tier,))
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise InvalidConfigError("tier %r: pity 'every' must be int >= 1" % (tier,))
    return {
        "item": item,
        "every": every,
        "boost": _check_boost(boost, "tier %r pity" % (tier,)),
    }


def _parse_count(raw, tier):
    if raw is None:
        return (1, 1)
    if (
        not isinstance(raw, (tuple, list))
        or len(raw) != 2
        or isinstance(raw[0], bool)
        or isinstance(raw[1], bool)
        or not isinstance(raw[0], int)
        or not isinstance(raw[1], int)
    ):
        raise InvalidConfigError("tier %r: 'count' must be a (min, max) int pair" % (tier,))
    lo, hi = raw
    if lo < 1 or hi < lo:
        raise InvalidConfigError("tier %r: count must satisfy 1 <= min <= max" % (tier,))
    return (lo, hi)


class _TierSpec:
    __slots__ = ("items", "weights", "boosts", "pity", "count")

    def __init__(self, items, weights, boosts, pity, count):
        self.items = items
        self.weights = weights
        self.boosts = boosts
        self.pity = pity
        self.count = count


_TIER_KEYS = {"items", "pity", "count", "boost", "guarantee"}
_ITEM_KEYS = {"name", "id", "item", "weight", "w", "boost"}


def _entry_to_pair(entry, tier):
    """把单条掉落项规整为 ``(id, weight[, boost])`` 三元组。"""
    if isinstance(entry, dict):
        unknown = set(entry) - _ITEM_KEYS
        if unknown:
            raise InvalidConfigError(
                "tier %r: unknown item keys %s" % (tier, sorted(unknown))
            )
        name = entry.get("name", entry.get("id", entry.get("item")))
        if name is None or ("weight" not in entry and "w" not in entry):
            raise InvalidConfigError(
                "tier %r: item dict needs name/id and weight" % (tier,)
            )
        weight = entry["weight"] if "weight" in entry else entry["w"]
        boost = entry.get("boost")
        return (name, weight, boost) if boost is not None else (name, weight)
    if isinstance(entry, (list, tuple)):
        if len(entry) == 3:
            return (entry[0], entry[1], entry[2])
        if len(entry) == 2:
            return (entry[0], entry[1])
    raise InvalidConfigError(
        "tier %r: each item must be (id, weight[, boost]), got %r" % (tier, entry)
    )


def _split_tier_dict(spec):
    """区分「结构化层配置」与「item -> weight 映射」两种字典写法。"""
    if "items" in spec or set(spec) & {"pity", "count", "boost", "guarantee"}:
        unknown = set(spec) - _TIER_KEYS
        if unknown:
            raise InvalidConfigError("unknown tier keys %s" % (sorted(unknown),))
        return spec.get("items"), spec
    # 纯映射：{"gold": 90.0, "gem": 10.0}
    return [(name, weight) for name, weight in spec.items()], None


def _parse_tier(name, spec):
    pity = None
    count = (1, 1)
    boost_map = {}

    if isinstance(spec, dict):
        raw_items, structured = _split_tier_dict(spec)
        if structured is None:
            if not raw_items:
                raise EmptyTierError("tier %r: empty tier (no drop items)" % (name,))
        else:
            pity = _parse_pity(
                structured.get("pity", structured.get("guarantee")), name
            )
            count = _parse_count(structured.get("count"), name)
            raw_boost = structured.get("boost")
            if raw_boost is not None:
                if isinstance(raw_boost, dict):
                    for key, value in raw_boost.items():
                        boost_map[key] = _check_boost(
                            value, "tier %r item %r" % (name, key)
                        )
                else:
                    boost_map[""] = _check_boost(raw_boost, "tier %r" % (name,))
    else:
        raw_items = spec

    if raw_items is None:
        raise EmptyTierError("tier %r: items must not be None" % (name,))
    if not isinstance(raw_items, (list, tuple)):
        raise InvalidConfigError(
            "tier %r: items must be a sequence, got %r" % (name, type(raw_items).__name__)
        )
    if len(raw_items) == 0:
        raise EmptyTierError("tier %r: empty tier (no drop items)" % (name,))

    items = []
    weights = []
    seen = set()
    for entry in raw_items:
        pair = _entry_to_pair(entry, name)
        item, weight = pair[0], pair[1]
        if not isinstance(item, str) or not item:
            raise InvalidConfigError(
                "tier %r: item id must be a non-empty str, got %r" % (name, item)
            )
        if item in seen:
            raise InvalidConfigError("tier %r: duplicate item id %r" % (name, item))
        seen.add(item)
        items.append(item)
        weights.append(_check_weight(weight, item, name))
        if len(pair) == 3:
            boost_map[item] = _check_boost(pair[2], "tier %r item %r" % (name, item))

    if pity is not None:
        if pity["item"] not in seen:
            raise InvalidConfigError(
                "tier %r: pity item %r not present in tier" % (name, pity["item"])
            )
        if pity["boost"] > 0.0:
            boost_map.setdefault(pity["item"], pity["boost"])

    # 数值形式的 boost 必须归属到保底物品
    if "" in boost_map:
        if pity is None:
            raise InvalidConfigError(
                "tier %r: numeric boost requires a pity item" % (name,)
            )
        boost_map.setdefault(pity["item"], boost_map.pop(""))

    for item_key in boost_map:
        if item_key not in seen:
            raise InvalidConfigError(
                "tier %r: boost item %r not present in tier" % (name, item_key)
            )

    return _TierSpec(items, weights, boost_map, pity, count)


def _parse_tiers(tiers):
    if not isinstance(tiers, dict):
        raise InvalidConfigError("tiers must be a dict, got %r" % (type(tiers).__name__,))
    if len(tiers) == 0:
        raise EmptyTierError("empty tier table: LootTable requires at least one tier")
    parsed = {}
    for name, spec in tiers.items():
        if not isinstance(name, str) or not name:
            raise InvalidConfigError("tier names must be non-empty str, got %r" % (name,))
        parsed[name] = _parse_tier(name, spec)
    return parsed


# ---------------------------------------------------------------------------
# 单层运行时状态
# ---------------------------------------------------------------------------
class _TierState:
    __slots__ = (
        "items",
        "weights",
        "base_probs",
        "base_accept",
        "base_alias",
        "rng",
        "pity_item",
        "pity_index",
        "pity_every",
        "boost_indices",
        "failures",
        "count_min",
        "count_max",
        "variant_cache",
    )

    def __init__(self, spec, seed, tier):
        self.items = spec.items
        self.weights = spec.weights
        # 对外公布的基础分布（和为 1）
        self.base_probs = _normalize(spec.weights)
        # 内部 alias 表：标准 Walker 形式（u < accept[i] 时取主项）
        self.base_accept, self.base_alias = _build_accept(spec.weights)

        self.rng = random.Random(_derived_seed(seed, tier))
        self.count_min, self.count_max = spec.count
        self.variant_cache = {}

        self.pity_item = None
        self.pity_index = None
        self.pity_every = None
        self.failures = 0

        boosts = dict(spec.boosts)
        if spec.pity is not None:
            self.pity_item = spec.pity["item"]
            self.pity_index = self.items.index(self.pity_item)
            self.pity_every = spec.pity["every"]
            if spec.pity["boost"] > 0.0:
                boosts[self.pity_item] = spec.pity["boost"]
        self.boost_indices = [
            (self.items.index(item), per_miss)
            for item, per_miss in boosts.items()
            if per_miss > 0.0
        ]

    # -- alias 表（按连续未出次数惰性构建并缓存，抽样本身 O(1)）-------------
    def table_for(self, failures):
        if not self.boost_indices or failures <= 0:
            return self.base_accept, self.base_alias
        # 提升表按连续未出次数分档缓存；封顶避免 every 很大时缓存无限膨胀
        failures = min(failures, _MAX_BOOST_FAILURES)
        cached = self.variant_cache.get(failures)
        if cached is None:
            weights = list(self.weights)
            for idx, per_miss in self.boost_indices:
                weights[idx] *= 1.0 + per_miss * failures
            cached = _build_accept(weights)
            self.variant_cache[failures] = cached
        return cached


# ---------------------------------------------------------------------------
# 公开接口
# ---------------------------------------------------------------------------
class LootTable:
    """分层掉落表。

    最简形式（层为 ``[(item, weight), ...]``）::

        LootTable({"common": [("gold", 90.0), ("gem", 10.0)]}, seed=1)

    也接受 ``{"common": {"gold": 90.0, "gem": 10.0}}`` 的映射写法。单层写成
    字典以启用保底 / 权重提升 / 数量区间::

        {
            "rare": {
                "items": [("sword", 1.0), ("shield", 2.0)],
                "pity": {"item": "sword", "every": 10, "boost": 1.0},
                "count": (1, 2),
            }
        }

    ``roll(tier)`` 返回 ``(item_id, count)``；``probabilities(tier)`` 返回该层
    基础权重归一化后的概率列表（和恒为 1）；``alias_table(tier)`` 返回
    :class:`AliasTable`。
    """

    def __init__(self, tiers, seed=0):
        parsed = _parse_tiers(tiers)
        self._seed = seed
        self._tiers = {}
        for name, spec in parsed.items():
            self._tiers[name] = _TierState(spec, seed, name)

    # -- 抽样 ---------------------------------------------------------
    def roll(self, tier):
        """抽取该层的一个掉落项，返回 ``(item_id, count)``，O(1)。"""
        state = self._tier_state(tier)
        rng = state.rng

        # 保底：连续 every-1 次未出后，第 every 次强制命中
        if state.pity_every is not None and state.failures >= state.pity_every - 1:
            item = state.pity_item
            state.failures = 0
        else:
            accept, alias = state.table_for(state.failures)
            n = len(accept)
            u = rng.random()   # 接受 / 走别名
            v = rng.random()   # 选桶
            idx = int(v * n)
            if idx >= n:       # 防御 v 落在 [1, n] 的浮点边界
                idx = n - 1
            if u < accept[idx]:
                item = state.items[idx]
            else:
                item = state.items[alias[idx]]
            if item == state.pity_item:
                state.failures = 0
            else:
                state.failures += 1

        count = (
            state.count_min
            if state.count_min == state.count_max
            else rng.randint(state.count_min, state.count_max)
        )
        return item, count

    def roll_many(self, tier, times):
        """连续抽样 ``times`` 次，返回结果列表。"""
        return [self.roll(tier) for _ in range(times)]

    # -- 概率与 alias 表 ----------------------------------------------
    def probabilities(self, tier):
        """该层基础分布的概率列表（与 ``items(tier)`` 顺序一致，和为 1）。"""
        return list(self._tier_state(tier).base_probs)

    def items(self, tier):
        """该层物品 id 列表，用于与 ``probabilities`` 对照。"""
        return list(self._tier_state(tier).items)

    def weights(self, tier):
        """该层原始权重列表（与 ``items(tier)`` 顺序一致）。"""
        return list(self._tier_state(tier).weights)

    def alias_table(self, tier, bonuses=0):
        """返回该层 :class:`AliasTable`（可为可解包的 ``(prob, alias)``）。

        ``bonuses`` 为连续未出保底物品的次数，取带权重提升的变体表。
        """
        state = self._tier_state(tier)
        if isinstance(bonuses, bool) or not isinstance(bonuses, int) or bonuses < 0:
            raise InvalidConfigError("bonuses must be an int >= 0")
        accept, alias = state.table_for(bonuses)
        return AliasTable(accept, alias)

    # 常用别名
    def table(self, tier, bonuses=0):
        return self.alias_table(tier, bonuses)

    def failures(self, tier):
        """该层自上次出保底物品以来连续未出的次数（无保底时只增不减）。"""
        return self._tier_state(tier).failures

    def _tier_state(self, tier):
        try:
            return self._tiers[tier]
        except (KeyError, TypeError):
            raise InvalidTierError("unknown tier %r" % (tier,))
