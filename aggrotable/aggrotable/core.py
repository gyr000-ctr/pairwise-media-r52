"""aggrotable：仇恨表与距离衰减（仅使用 Python 标准库）。

模型约定
--------
1. **距离线性衰减**
   加入仇恨时，增量按距离线性衰减：

   ``factor(dist) = max(0, 1 - dist / max_distance)``

   ``increment = amount * factor(dist)``。``max_distance`` 可在构造时用关键字
   参数配置（默认 ``DEFAULT_MAX_DISTANCE = 100.0``）。实现与解析式使用同一
   表达式，误差为 0（远小于题面 1e-9 的容差）。距离超过 ``max_distance`` 时
   因子截断为 0，不再产生仇恨；距离本身没有上界，非法（负数 / NaN / Inf /
   非数值）距离抛 ``InvalidDistance``。

2. **目标选择**
   取当前仇恨最大的目标；平局按**首次加入顺序**稳定（先加入者优先）。
   目标一旦加入，“加入序”不会因重复加仇恨或衰减而改变。

3. **嘲讽（taunt）**
   ``taunt(target)`` 立即把目标强制切换为 ``target``，且优先级最高：只要嘲讽
   生效，``target()`` 就返回被嘲讽目标，即使它没有任何仇恨或仇恨低于他人。
   ``taunt(target, duration)`` 可附带持续时间，经过 ``duration`` 秒的 ``tick``
   后自动失效并恢复常规选择；``duration=None``（默认）时持续到
   ``clear_taunt()`` 或被下一次嘲讽覆盖。

4. **时间指数衰减（半衰期精确）**
   仇恨随时间指数衰减，半衰期为 ``half_life``：

   ``threat(t) = v0 * 2 ** (-(t - t0) / half_life)``

   实现采用**惰性解析求值**：每个目标只保存基准值与基准时刻，读取时按上式
   求值；因此多次 ``tick`` 不会逐步累积舍入误差（相对解析式的误差在机器精度
   量级，远小于 1e-9），``tick`` 也与目标数无关（O(1) 推进时钟）。
   ``tick(half_life)`` 后仇恨精确减半（``math.pow(0.5, 1.0)`` 恰为 0.5）。
   仇恨低于 ``min_threat``（默认 1e-12）时视为衰减到 0 并自动移除；单目标
   仇恨上限 ``MAX_HATE``（1e12）用于溢出钳制，防止极大增量溢出成 ``inf`` 后
   与衰减因子相乘产生 ``nan``。

5. **复杂度**
   全体目标共享同一衰减比例，故两次 ``add`` 之间目标排序不变：最大值目标
   只会被“加仇恨”改变。实现因此缓存当前最大值目标，``target()`` 为 O(1)；
   仅当最大值目标被移除时重新扫描一次（且因共享阈值，最大值目标总是最后
   死亡，这种情况很少发生）。到期移除用按“死亡时刻”排序的小顶堆惰性清理，
   ``tick`` 代价与到期目标数成比例。10 万次更新远低于 300 ms。

6. **非法输入可区分报错**
   所有参数错误都抛 ``ValueError`` 的子类，且不同参数有独立类型：

   * ``InvalidHalfLife``：半衰期非正 / NaN / Inf / 非数值
   * ``InvalidDistance``：距离为负 / NaN / Inf / 非数值（含非法 ``max_distance``）
   * ``InvalidAmount``：仇恨增量为负 / NaN / Inf / 非数值
   * ``InvalidDelta``：时间步长为负 / NaN / Inf / 非数值
   * ``InvalidDuration``：嘲讽时长非正 / NaN / Inf / 非数值
   * ``InvalidTarget``：目标为 ``None`` 或不可哈希

   以上均继承自 ``AggroTableError(ValueError)``，可按类型区分捕获，也可统一
   按 ``ValueError`` 捕获。校验失败不会改动任何状态。
"""

import heapq
import math
import numbers

__all__ = [
    "AggroTable",
    "AggroTableError",
    "InvalidHalfLife",
    "InvalidDistance",
    "InvalidAmount",
    "InvalidDelta",
    "InvalidDuration",
    "InvalidTarget",
    "DEFAULT_MAX_DISTANCE",
    "MIN_THREAT",
    "MAX_HATE",
]

#: 缺省的距离衰减射程。距离 >= 该值时仇恨增量因子为 0。
DEFAULT_MAX_DISTANCE = 100.0

#: 低于该值的仇恨视为衰减到 0 并从表中移除。
MIN_THREAT = 1e-12

#: 单目标仇恨上限：极大增量被钳制到该值，避免出现 ``inf`` 后再与衰减因子
#: 相乘产生 ``nan``。远大于常规游戏数值，不影响常规语义。
MAX_HATE = 1e12

_pow = math.pow
_log2 = math.log2
_isfinite = math.isfinite
_INF = math.inf


# --------------------------------------------------------------------------- #
# 异常体系
# --------------------------------------------------------------------------- #
class AggroTableError(ValueError):
    """aggrotable 参数错误的共同基类（本身是 ValueError）。"""


class InvalidHalfLife(AggroTableError):
    """半衰期非法：必须是有限的正实数。"""


class InvalidDistance(AggroTableError):
    """距离非法：必须是有限的非负实数。"""


class InvalidAmount(AggroTableError):
    """仇恨增量非法：必须是有限的非负实数。"""


class InvalidDelta(AggroTableError):
    """时间步长非法：必须是有限的非负实数。"""


class InvalidDuration(AggroTableError):
    """嘲讽时长非法：必须是有限的正实数（或 None）。"""


class InvalidTarget(AggroTableError):
    """目标非法：不能为 None，且必须可哈希。"""


# --------------------------------------------------------------------------- #
# 校验辅助
# --------------------------------------------------------------------------- #
def _real(value, exc, what):
    """把实数校验并转换为有限 float；bool 不算合法数值。"""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise exc("%s must be a real number, got %s" % (what, type(value).__name__))
    result = float(value)
    if not _isfinite(result):
        raise exc("%s must be finite, got %r" % (what, result))
    return result


def _non_negative(value, exc, what):
    result = _real(value, exc, what)
    if result < 0.0:
        raise exc("%s must be >= 0, got %r" % (what, result))
    return result


def _positive(value, exc, what):
    result = _real(value, exc, what)
    if result <= 0.0:
        raise exc("%s must be > 0, got %r" % (what, result))
    return result


def _check_target(target):
    if target is None:
        raise InvalidTarget("target must not be None")
    try:
        hash(target)
    except TypeError as exc:  # 不可哈希，不能用作字典键
        raise InvalidTarget(
            "target must be hashable, got %s" % type(target).__name__
        ) from exc
    return target


class AggroTable:
    """仇恨表。

    参数
    ----
    half_life: float
        仇恨指数衰减的半衰期，必须为正的有限实数。
    max_distance: float, 可选（关键字）
        线性距离衰减的射程，必须为正的有限实数；距离达到该值时仇恨增量因子
        为 0。默认为 ``DEFAULT_MAX_DISTANCE``（100.0）。
    min_threat: float, 可选（关键字）
        低于该值的仇恨视为 0 并移除；默认 ``MIN_THREAT``（1e-12）。
    """

    __slots__ = (
        "_half_life",
        "_max_distance",
        "_min_threat",
        "_entries",
        "_now",
        "_next_order",
        "_next_gen",
        "_best_target",
        "_best_valid",
        "_death_heap",
        "_taunt_target",
        "_taunt_left",
        "_taunting",
    )

    def __init__(self, half_life, max_distance=DEFAULT_MAX_DISTANCE, min_threat=MIN_THREAT):
        self._half_life = _positive(half_life, InvalidHalfLife, "half_life")
        self._max_distance = _positive(max_distance, InvalidDistance, "max_distance")
        self._min_threat = _positive(min_threat, InvalidAmount, "min_threat")

        # target -> [value_at_t0, t0, order, generation]
        self._entries = {}
        self._now = 0.0
        self._next_order = 0
        self._next_gen = 0

        # 缓存的最大值目标（排序在两次 add 之间不变）。
        self._best_target = None
        self._best_valid = False

        # 死亡时刻小顶堆：(death_time, generation, target)
        self._death_heap = []

        # 嘲讽状态
        self._taunt_target = None
        self._taunt_left = None  # None = 无限持续
        self._taunting = False

    # ------------------------------------------------------------------ 只读属性
    @property
    def half_life(self):
        """仇恨衰减半衰期（秒）。"""
        return self._half_life

    @property
    def max_distance(self):
        """距离线性衰减射程。"""
        return self._max_distance

    @property
    def min_threat(self):
        """仇恨移除阈值。"""
        return self._min_threat

    @property
    def elapsed(self):
        """自构造以来经过的总时间（秒）。"""
        return self._now

    def __len__(self):
        return len(self._entries)

    def __contains__(self, target):
        return target in self._entries

    # ------------------------------------------------------------------ 衰减因子
    def decay_factor(self, dist):
        """距离 ``dist`` 处的仇恨增量衰减因子，取值 ``[0, 1]``。

        解析式：``max(0, 1 - dist / max_distance)``。
        """
        dist = _non_negative(dist, InvalidDistance, "dist")
        factor = 1.0 - dist / self._max_distance
        if factor < 0.0:
            factor = 0.0
        return factor

    # ------------------------------------------------------------------ 内部求值
    def _materialize(self, entry, now):
        """把 ``entry`` 的基准值推进到时刻 ``now``，并就地更新基准。

        读数低于 ``min_threat`` 时归零（视为已衰减到 0），与 ``target()``
        的存活判定保持一致。
        """
        t0 = entry[1]
        if now != t0:
            value = entry[0] * _pow(0.5, (now - t0) / self._half_life)
            if value < self._min_threat:
                value = 0.0
            entry[0] = value
            entry[1] = now
        return entry[0]

    def _death_time(self, value, t0):
        """仇恨从 ``t0`` 的 ``value`` 衰减到低于阈值所需到达的时刻。"""
        if value < self._min_threat:
            return -_INF
        try:
            return t0 + self._half_life * _log2(value / self._min_threat)
        except OverflowError:  # value / min_threat 溢出为 inf
            return _INF

    def _record(self, target, entry):
        """把记录当前（已物化的）基准值对应的死亡时刻入堆。"""
        heapq.heappush(
            self._death_heap,
            (self._death_time(entry[0], entry[1]), entry[3], target),
        )

    def _invalidate_best(self):
        self._best_valid = False
        self._best_target = None

    def _rescan_best(self):
        """重新扫描全部目标求最大仇恨（仅当缓存失效时发生）。"""
        now = self._now
        best_target = None
        best_value = 0.0
        best_order = 0
        found = False
        for target, entry in self._entries.items():
            value = self._materialize(entry, now)
            if value <= 0.0:
                continue
            if not found or value > best_value or (
                value == best_value and entry[2] < best_order
            ):
                found = True
                best_target = target
                best_value = value
                best_order = entry[2]
        self._best_target = best_target
        self._best_valid = found
        return found

    def _consider_best(self, target, entry, now):
        """加入仇恨后，用 O(1) 更新缓存的最大值目标。"""
        if not self._best_valid:
            return  # 留给下一次 target() 重新扫描
        if target == self._best_target:
            return
        best_entry = self._entries.get(self._best_target)
        if best_entry is None:
            self._invalidate_best()
            return
        value = entry[0]  # 已推进到 now
        best_value = self._materialize(best_entry, now)
        if value > best_value or (value == best_value and entry[2] < best_entry[2]):
            self._best_target = target

    # ------------------------------------------------------------------ 公共 API
    def add(self, target, amount, dist):
        """为目标增加仇恨（先按 ``dist`` 线性衰减），返回加后当前的仇恨值。"""
        _check_target(target)
        amount = _non_negative(amount, InvalidAmount, "amount")
        factor = self.decay_factor(dist)
        increment = amount * factor

        now = self._now
        entry = self._entries.get(target)
        if entry is None:
            entry = [increment, now, self._next_order, self._next_gen]
            self._next_order += 1
            self._next_gen += 1
            self._entries[target] = entry
        else:
            value = self._materialize(entry, now)  # 旧值推进到 now 再叠加
            entry[0] = value + increment
            self._next_gen += 1
            entry[3] = self._next_gen
        if entry[0] > MAX_HATE:  # 溢出钳制（含 inf）
            entry[0] = MAX_HATE

        self._record(target, entry)
        self._consider_best(target, entry, now)
        return float(entry[0])

    def taunt(self, target, duration=None):
        """强制把目标切换为 ``target``，并置于最高优先级。

        ``duration`` 为 ``None``（默认）时持续到 ``clear_taunt()`` 或被覆盖；
        为正数时经过 ``duration`` 秒后自动失效。被嘲讽目标无需先有仇恨。
        """
        _check_target(target)
        if duration is not None:
            duration = _positive(duration, InvalidDuration, "duration")
        self._taunt_target = target
        self._taunt_left = duration
        self._taunting = True
        return target

    def clear_taunt(self):
        """取消嘲讽。"""
        self._taunting = False
        self._taunt_target = None
        self._taunt_left = None

    def remove(self, target):
        """从表中移除目标，返回其移除前的剩余仇恨（不在表中则为 0.0）。"""
        _check_target(target)
        entry = self._entries.pop(target, None)
        if entry is None:
            return 0.0
        if target == self._best_target:
            self._invalidate_best()
        return float(self._materialize(entry, self._now))

    def clear(self):
        """清空仇恨表与嘲讽状态。"""
        self._entries.clear()
        self._death_heap.clear()
        self.clear_taunt()
        self._invalidate_best()

    def threat(self, target):
        """目标当前仇恨；不在表中（或已衰减移除）时返回 0.0。"""
        _check_target(target)
        entry = self._entries.get(target)
        if entry is None:
            return 0.0
        return float(self._materialize(entry, self._now))

    #: ``threat`` 的别名，便于按常见叫法访问。
    hate = threat

    def taunt_remaining(self):
        """嘲讽剩余时间（秒）；未处于嘲讽时为 0.0，无限嘲讽返回 ``inf``。"""
        if not self._taunting:
            return 0.0
        if self._taunt_left is None:
            return _INF
        return float(self._taunt_left)

    def targets(self):
        """按首次加入顺序返回当前所有目标名。"""
        return list(self._entries)

    def all(self):
        """按仇恨降序、平局按加入序升序返回 ``{target: threat}``。"""
        now = self._now
        items = sorted(
            ((t, self._materialize(e, now), e[2]) for t, e in self._entries.items()),
            key=lambda item: (-item[1], item[2]),
        )
        return {target: float(value) for target, value, _ in items}

    # ------------------------------------------------------------------ 内部清理
    def _purge_dead(self):
        """移除已衰减到阈值以下的目标（惰性清理堆顶）。"""
        now = self._now
        heap = self._death_heap
        entries = self._entries
        while heap and heap[0][0] <= now:
            _, generation, target = heapq.heappop(heap)
            entry = entries.get(target)
            if entry is None or entry[3] != generation:
                continue  # 过期堆项（该目标此后又被更新 / 已移除）
            # 代号一致 ⇒ 自入堆后未再更新 ⇒ 其死亡时刻仍然成立。
            del entries[target]
            if target == self._best_target:
                self._invalidate_best()

    def tick(self, dt):
        """经过 ``dt`` 秒：推进时间、衰减仇恨、移除归零目标；返回存活目标数。"""
        dt = _non_negative(dt, InvalidDelta, "delta")
        if dt == 0.0:
            return len(self._entries)

        self._now += dt
        self._purge_dead()

        # 嘲讽计时
        if self._taunting and self._taunt_left is not None:
            self._taunt_left -= dt
            if self._taunt_left <= 0.0:
                self._taunting = False
                self._taunt_target = None
                self._taunt_left = None

        return len(self._entries)

    def target(self):
        """当前目标。

        嘲讽生效时返回被嘲讽目标（最高优先级）；否则返回仇恨最大者，
        平局按首次加入顺序（先加入者优先）。空表或仇恨全为 0 时返回 ``None``。
        """
        if self._taunting:
            return self._taunt_target
        if not self._entries:
            return None

        if self._best_valid and self._best_target is not None:
            entry = self._entries.get(self._best_target)
            if entry is not None:
                value = self._materialize(entry, self._now)
                if value > 0.0:
                    return self._best_target
            # 缓存目标已消失或已归零，需要重算。
            self._invalidate_best()

        if self._rescan_best():
            return self._best_target
        return None
