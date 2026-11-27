"""statuseffect 核心 API（仅使用 Python 标准库）。

设计要点
--------
- 整数 tick 记账：内部以 ``TICK_RATE`` ticks/秒 计时，持续时间/推进量都换算为
  整数 tick，杜绝浮点漂移；换算误差不超过 1 tick（``tick`` 用四舍五入，
  持续时间用向上取整保证不会提前到期）。
- 乘法叠加、顺序无关：所有生效效果的乘子排序后用 :func:`math.prod` 聚合，
  插入顺序不同也能得到位级一致的结果。同名效果再次施加默认刷新（常见 RPG
  语义）；需要多个同族实例并存时传 ``stack=True``。
- 抗性：``effective = 1 - (1 - product) * (1 - resist)``，结果钳制到
  ``[-1, 1]``；抗性在构造时校验，非法值抛出可区分的异常类型。
- DoT/HoT 积分：调度走整数 tick，积分另用 Kahan 补偿累加的连续秒表，并保存
  每个效果的精确持续时间；到期结算等于闭式 ``rate * dur``（DoT 再乘
  ``1 - resist``），与解析积分的偏差只有浮点舍入级（<= 1e-9）。
- 同构造参数的实例共享同一状态引擎（flyweight 注册表，跨实例可见），
  可用 :meth:`StatusEffect.clear` / :meth:`StatusEffect.reset` 清理。
"""

import heapq
import math

__all__ = [
    "TICK_RATE",
    "StatusEffect",
    "StatusEffectError",
    "InvalidMultiplierError",
    "InvalidDurationError",
    "InvalidResistanceError",
    "InvalidTickError",
    "InvalidRateError",
]

#: 内部计时精度：每秒多少个整数 tick。1e6 让取整误差 <= 1 微秒，
#: 配合四舍五入的推进换算，到期时刻与解析值的差恒 <= 1 tick。
TICK_RATE = 1_000_000

_CLAMP_LO = -1.0
_CLAMP_HI = 1.0

# 效果元组字段下标：
# (name, mult, start_tick, exp_tick, dot_rate, hot_rate, start_clock, dur)
_F_NAME = 0
_F_MULT = 1
_F_START = 2
_F_EXP = 3
_F_DOT = 4
_F_HOT = 5
_F_CLOCK = 6
_F_DUR = 7


class StatusEffectError(ValueError):
    """所有状态效果参数错误的基类（本身仍是 ``ValueError``）。"""


class InvalidMultiplierError(StatusEffectError):
    """非法乘子（负数 / NaN / 无穷）。"""


class InvalidDurationError(StatusEffectError):
    """非法持续时间（非正数 / NaN / 无穷）。"""


class InvalidResistanceError(StatusEffectError):
    """非法抗性（不在 [0, 1] 内 / NaN / 无穷），与其它参数错误可区分。"""


class InvalidTickError(StatusEffectError):
    """非法推进时间（负数 / NaN / 无穷）。"""


class InvalidRateError(StatusEffectError):
    """非法 DoT/HoT 速率（负数 / NaN / 无穷）。"""


def _is_finite_number(value):
    """实数（int/float，排除 bool）且有限。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class StatusEffect:
    """状态效果调度器。

    Parameters
    ----------
    resist:
        抗性，取值 ``[0, 1]``，按 ``(1 - resist)`` 乘子作用于乘子效果与 DoT。
    """

    # 构造参数 -> 共享引擎 的 flyweight 注册表
    _registry = {}

    # ------------------------------------------------------------------ #
    # 构造 / 注册表
    # ------------------------------------------------------------------ #
    def __new__(cls, resist=0.0):
        if not _is_finite_number(resist) or not (0.0 <= float(resist) <= 1.0):
            raise InvalidResistanceError(
                "resist must be a finite number within [0, 1], got %r" % (resist,)
            )
        key = (float(resist),)
        engine = cls._registry.get(key)
        if engine is None:
            engine = super().__new__(cls)
            engine._resist = float(resist)
            engine._reset_state()
            cls._registry[key] = engine
        return engine

    def __init__(self, resist=0.0):  # noqa: D401 - 实际初始化在 __new__ 只做一次
        # __new__ 可能返回注册表中的已有实例，这里不能重复初始化状态。
        pass

    def _reset_state(self):
        self._now = 0  # 当前时刻（整数 tick，调度/剩余时间专用，无浮点漂移）
        self._clock = 0.0  # 连续秒表（仅用于 DoT/HoT 积分，Kahan 补偿累加）
        self._clock_comp = 0.0  # 秒表的 Kahan 补偿项，保证 10 万次累加不漂移
        self._seq = 0  # 唯一生成序号
        self._effects = {}  # key -> 效果元组
        self._heap = []  # (exp_tick, seq, key) 到期最小堆
        self._dot_parts = []  # 已结算 DoT 积分分项（读取时 fsum 求和）
        self._hot_parts = []  # 已结算 HoT 积分分项

    @property
    def resist(self):
        """当前抗性（``[0, 1]``）。"""
        return self._resist

    @classmethod
    def reset(cls):
        """清空全部共享引擎（测试/换局时使用）。"""
        cls._registry.clear()

    def clear(self):
        """清空本引擎上的全部效果与累计积分。"""
        self._reset_state()
        return self

    # ------------------------------------------------------------------ #
    # 施加 / 移除
    # ------------------------------------------------------------------ #
    def apply(self, name, mult, dur, *, dot=0.0, hot=0.0, stack=False):
        """施加一个状态效果，返回本次施加的持续时间（``float`` 秒）。

        返回持续时间而非当前总乘子，是为了让施加动作的返回值与施加顺序
        无关（可交换性由 :meth:`value` 的排序连乘保证）；当前乘子请用
        :meth:`value` 查询。

        Parameters
        ----------
        name:
            效果名（同族标识）。默认情况下同名效果再次施加会刷新该效果；
            ``stack=True`` 时允许同族多实例并存并按乘法叠加。
        mult:
            效果乘子，必须为有限非负数（``1.0`` 表示纯 DoT/HoT 无数值影响）。
        dur:
            持续时间（秒），必须为有限正数；内部向上取整为整数 tick。
        dot / hot:
            每秒伤害/治疗速率，有限非负数，缺省为 0。
        stack:
            True 时建立独立实例而非刷新同名效果。
        """
        if not _is_finite_number(mult) or mult < 0.0:
            raise InvalidMultiplierError(
                "mult must be a finite non-negative number, got %r" % (mult,)
            )
        if not _is_finite_number(dur) or dur <= 0.0:
            raise InvalidDurationError(
                "dur must be a finite positive number, got %r" % (dur,)
            )
        if not _is_finite_number(dot) or dot < 0.0:
            raise InvalidRateError(
                "dot rate must be a finite non-negative number, got %r" % (dot,)
            )
        if not _is_finite_number(hot) or hot < 0.0:
            raise InvalidRateError(
                "hot rate must be a finite non-negative number, got %r" % (hot,)
            )

        self._purge_expired()

        # 向上取整：至少占 1 tick，且不会比解析到期时刻提前；
        # tick 对齐的持续时间（dur * RATE 恰为整数）取整结果精确。
        ticks = max(1, math.ceil(dur * TICK_RATE))
        start = self._now
        exp = start + ticks

        self._seq += 1
        if stack:
            key = (name, self._seq)
        else:
            old = self._effects.get(name)
            if old is not None:
                # 刷新：旧实例被替换，先把它截至当前时刻已累计的积分入账，
                # 否则这部分 DoT/HoT 会随旧实例一起丢失。
                self._settle_effect(old)
            key = name
        self._effects[key] = (
            name,
            float(mult),
            start,
            exp,
            float(dot),
            float(hot),
            self._clock,
            float(dur),
        )
        heapq.heappush(self._heap, (exp, self._seq, key))
        return float(dur)

    def apply_dot(self, name, rate, dur):
        """施加纯 DoT（乘子为 1.0）。"""
        return self.apply(name, 1.0, dur, dot=rate)

    def apply_hot(self, name, rate, dur):
        """施加纯 HoT（乘子为 1.0）。"""
        return self.apply(name, 1.0, dur, hot=rate)

    def remove(self, name):
        """提前驱散同名效果，返回移除的实例数。

        已累计的 DoT/HoT 照常入账，剩余未生效时长不再产生积分。
        """
        self._purge_expired()
        keys = [k for k, e in self._effects.items() if e[_F_NAME] == name]
        for key in keys:
            self._settle_effect(self._effects.pop(key))
        # 堆中的过期条目会在到期时通过 stale 检查自动跳过。
        return len(keys)

    # ------------------------------------------------------------------ #
    # 时间推进
    # ------------------------------------------------------------------ #
    def tick(self, dt):
        """推进 ``dt`` 秒并结算到期效果，返回自身以便链式调用。"""
        if not _is_finite_number(dt):
            raise InvalidTickError(
                "tick dt must be a finite non-negative number, got %r" % (dt,)
            )
        if dt < 0.0:
            raise InvalidTickError(
                "tick dt must be non-negative, got %r" % (dt,)
            )
        # 四舍五入：与解析时刻的偏差最多 0.5 tick（<= 1 tick 约束）。
        steps = int(round(dt * TICK_RATE))
        if steps:
            self._now += steps
            # 连续秒表仅服务积分，与整数调度账分离；Kahan 补偿保证 O(1) 更新
            # 且长时间累加无漂移（避免每次 fsum 重算整列的 O(n^2) 开销）。
            y = float(dt) - self._clock_comp
            t = self._clock + y
            self._clock_comp = (t - self._clock) - y
            self._clock = t
            self._purge_expired()
        return self

    def _settle_effect(self, effect):
        """把一个效果应计的 DoT/HoT 积分入账。

        已到期（或跑满完整生命周期）按闭式 ``rate * dur`` 结算；仍在效则按
        连续秒表上的已存活时长结算。两种口径都与解析积分只差浮点舍入。
        """
        if effect[_F_EXP] <= self._now:
            elapsed = effect[_F_DUR]
        else:
            elapsed = self._clock - effect[_F_CLOCK]
            if elapsed <= 0.0:
                return
        dot = effect[_F_DOT]
        hot = effect[_F_HOT]
        if dot:
            self._dot_parts.append(dot * elapsed * (1.0 - self._resist))
        if hot:
            self._hot_parts.append(hot * elapsed)

    def _purge_expired(self):
        """弹出并结算所有到期效果（含刷新后遗留的 stale 堆条目）。"""
        now = self._now
        heap = self._heap
        effects = self._effects
        while heap and heap[0][0] <= now:
            exp, _seq, key = heapq.heappop(heap)
            effect = effects.get(key)
            if effect is None or effect[_F_EXP] != exp:
                continue  # 已被刷新/驱散的 stale 条目
            # 完整生命周期的闭式积分由 _settle_effect 统一处理。
            self._settle_effect(effect)
            del effects[key]

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def value(self):
        """当前总乘子（``float``），无效果时精确为 ``1.0``。"""
        self._purge_expired()
        # 排序后连乘：任意施加顺序得到位级一致的结果（可交换）。
        mults = sorted(e[_F_MULT] for e in self._effects.values())
        product = math.prod(mults, start=1.0)
        effective = 1.0 - (1.0 - product) * (1.0 - self._resist)
        if effective < _CLAMP_LO:
            return _CLAMP_LO
        if effective > _CLAMP_HI:
            return _CLAMP_HI
        return float(effective)

    def active(self):
        """生效中的效果名列表（按名排序，``stack`` 实例会重复出现）。"""
        self._purge_expired()
        return sorted(e[_F_NAME] for e in self._effects.values())

    def active_effects(self):
        """生效中效果的完整信息：``(name, mult, remaining_seconds, dot, hot)``。"""
        self._purge_expired()
        now = self._now
        return [
            (
                e[_F_NAME],
                e[_F_MULT],
                (e[_F_EXP] - now) / TICK_RATE,
                e[_F_DOT],
                e[_F_HOT],
            )
            for e in sorted(self._effects.values(), key=lambda x: (x[_F_NAME], x[_F_EXP]))
        ]

    def remaining(self, name):
        """同名效果剩余的最大秒数；不存在时为 ``0.0``。"""
        self._purge_expired()
        left = 0
        for effect in self._effects.values():
            if effect[_F_NAME] == name:
                left = max(left, effect[_F_EXP] - self._now)
        return left / TICK_RATE

    def _accrue_partials(self, rate_index, scale):
        """未到期效果截至当前时刻的闭式积分分项（连续秒表口径）。"""
        now_clock = self._clock
        terms = []
        for effect in self._effects.values():
            rate = effect[rate_index]
            if rate:
                start_clock = effect[_F_CLOCK]
                # 用精确持续时间封顶，保证在效期间与 rate*dt 闭式积分一致。
                elapsed = min(now_clock, start_clock + effect[_F_DUR]) - start_clock
                if elapsed > 0.0:
                    terms.append(rate * elapsed * scale)
        return terms

    def damage_dealt(self):
        """累计 DoT 伤害（已结算部分 + 在效效果的截至当前积分）。"""
        self._purge_expired()
        partials = self._accrue_partials(_F_DOT, 1.0 - self._resist)
        return math.fsum(self._dot_parts + partials)

    def healing_done(self):
        """累计 HoT 治疗（不受抗性影响）。"""
        self._purge_expired()
        partials = self._accrue_partials(_F_HOT, 1.0)
        return math.fsum(self._hot_parts + partials)
