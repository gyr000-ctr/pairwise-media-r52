"""abilitycost 核心 API（仅标准库）。

技能消耗与资源约束
==================

* **多资源同时校验**：一次施放可同时声明法力、怒气等多个资源的消耗，以及
  该技能的冷却；任一环节不足则整次施放被拒绝，``cast`` 返回 ``False``，并
  在 :meth:`AbilityCost.reason` 留下可区分的原因。
* **扣除顺序固定**：先冷却、后资源。实现上先做完整校验、全部通过后才进入
  提交阶段，因此任何失败路径都不会留下半截状态；失败回滚误差恒为 0
  （≤ 1e-12）。
* **资源上下限**：初值为构造时配置的上限；扣除后按 ``[0, cap]`` 钳制，
  负消耗量视为回复并钳制在上限（溢出钳制）。
* **性能**：纯字典 + 浮点算术，无隐藏分配，10 万次施放远低于 300 ms。
* **非法输入可区分报错**：使用 :class:`AbilityCostError` 的各个子类，均带
  ``code`` 属性，且都是 ``ValueError``。

冷却模型
--------

固定的公开方法为 ``__init__/cast/resource/reason``。每个技能以冷却键
``cd_key`` 标识（缺省由消耗规格规范化得到，与字典插入顺序无关）。``cast``
的第二个参数 ``cd`` 是本次施放要开始的冷却时长（秒，有限非负数）：

* 冷却键当前剩余冷却 > 0 时，本次施放被拒绝（``reason == "cooldown"``）；
* 成功时该键剩余冷却被置为 ``cd``，``cd == 0`` 表示无冷却并清除旧值；
* 冷却键之间相互独立。

附加提供 :meth:`AbilityCost.tick` 推进时间，使冷却可以自然耗尽；未调用
``tick`` 时冷却只由上述规则改变。

数值模型
--------

资源余量以 ``float`` 记账。每次成功施放只做一次 ``value - amount`` 并钳制到
``[0, cap]``，不对同一笔消耗做多步往返；失败路径不写入任何字段，故回滚误差
恒为 0（≤ 1e-12）。减法遵循 IEEE-754，单次误差不超过 1 ulp；接近耗尽的边界
比较按浮点实数语义进行。
"""

__all__ = [
    "AbilityCost",
    "AbilityCostError",
    "InvalidCapError",
    "InvalidCostError",
    "UnknownResourceError",
    "InvalidCooldownError",
    "InsufficientResourceError",
    "CooldownError",
]


class _Reason(str):
    """失败原因：是字符串，同时携带结构化字段，便于精确区分。

    * 资源不足：``"insufficient:<资源名>"``，``.code == "insufficient"``，
      ``.resource`` 为不足的资源名；
    * 冷却未就绪：``"cooldown"``，``.code == "cooldown"``，``.resource`` 为
      ``None``（冷却是按技能键而非资源名区分的）；
    * 非法输入：``"bad_cost"`` / ``"bad_cd"`` / ``"bad_caps"``。
    """

    __slots__ = ("code", "resource")

    def __new__(cls, code, resource=None):
        text = code if resource is None else code + ":" + resource
        obj = super().__new__(cls, text)
        obj.code = code
        obj.resource = resource
        return obj


class AbilityCostError(ValueError):
    """全部可区分错误的基类（同时是 ``ValueError``）。"""

    code = "error"

    def __init__(self, message=None):
        super().__init__(message if message is not None else self.code)


class InvalidCapError(AbilityCostError):
    """资源上限配置非法：非映射、空映射、资源名非法、上限非有限正数。"""

    code = "bad_caps"


class InvalidCostError(AbilityCostError):
    """消耗声明非法：非映射、资源未知、数量非有限或非数值。"""

    code = "bad_cost"

    def __init__(self, resource=None, detail="invalid cost"):
        self.resource = resource
        self.detail = detail
        if resource is None:
            message = self.code
        else:
            message = "%s for %r" % (self.code, resource)
        super().__init__(message)


class UnknownResourceError(InvalidCostError):
    """消耗中引用了构造时未配置的资源名。"""

    def __init__(self, resource):
        super().__init__(resource, "unknown resource")
        self.args = ("unknown resource %r" % (resource,),)


class InsufficientResourceError(AbilityCostError):
    """至少一种资源余量不足以支付本次消耗。"""

    code = "insufficient"

    def __init__(self, resource, required=None, available=None):
        self.resource = resource
        self.required = required
        self.available = available
        self.reason = _Reason("insufficient", resource)
        message = "insufficient %r" % (resource,)
        if required is not None and available is not None:
            message += ": need %r have %r" % (required, available)
        super().__init__(message)


class InvalidCooldownError(AbilityCostError):
    """冷却参数非法：非有限实数、为负或冷却键不可哈希。"""

    code = "bad_cd"

    def __init__(self, detail="invalid cooldown"):
        self.detail = detail
        super().__init__(self.code)


class CooldownError(AbilityCostError):
    """目标技能仍处于冷却中。"""

    code = "cooldown"

    def __init__(self, cd_key, remaining):
        self.cd_key = cd_key
        self.remaining = remaining
        self.reason = _Reason("cooldown")
        super().__init__("cooldown %r: %r s remaining" % (cd_key, remaining))


_INF = float("inf")


def _real(value):
    """把实数规范化为有限 ``float``；非法返回 ``None``。

    施放热路径上的性能敏感函数：按精确类型分派，避免 ``isinstance`` 与
    ``math.isfinite`` 的函数调用开销。
    """

    kind = type(value)
    if kind is float:
        return value if -_INF < value < _INF else None
    if kind is int:
        try:
            result = float(value)
        except OverflowError:
            return None
        return result if -_INF < result < _INF else None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return _real(float(value))
    return None


class AbilityCost:
    """多资源 + 冷却的技能消耗记账器。"""

    def __init__(self, caps):
        """``caps``：``{资源名: 上限}``，上限须为有限正数且映射非空。"""

        if not isinstance(caps, dict):
            raise InvalidCapError("caps must be a mapping")
        if not caps:
            raise InvalidCapError("caps must not be empty")

        parsed = {}
        for name, cap in caps.items():
            if not isinstance(name, str) or not name:
                raise InvalidCapError("resource name must be a non-empty str")
            limit = _real(cap)
            if limit is None or limit <= 0.0:
                raise InvalidCapError(
                    "cap for %r must be a finite positive number" % (name,)
                )
            parsed[name] = limit

        self._caps = parsed
        self._current = dict(parsed)  # 初始为满资源
        self._cooldowns = {}          # 冷却键 -> 剩余冷却（秒）
        self._last_reason = None

    # ------------------------------------------------------------------ 查询

    def resource(self, name):
        """资源余量（``float``）；未知资源抛 :class:`UnknownResourceError`。"""

        try:
            return self._current[name]
        except KeyError:
            raise UnknownResourceError(name) from None

    def cap(self, name):
        """资源上限（``float``）。"""

        try:
            return self._caps[name]
        except KeyError:
            raise UnknownResourceError(name) from None

    def cooldown(self, cd_key):
        """指定冷却键的剩余冷却（秒，``float``）；不存在时为 0.0。"""

        return self._cooldowns.get(cd_key, 0.0)

    def reason(self):
        """最近一次失败的原因（:class:`_Reason`），从未失败或最近成功则为 ``None``。

        返回值是 ``str`` 子类，可直接与 ``"cooldown"`` 比较，也可用
        ``.code`` / ``.resource`` 做结构化区分；见 :class:`_Reason`。
        每次 ``cast`` 入口都会清空，成功与失败路径各自按需重设。
        """

        return self._last_reason

    # ------------------------------------------------------------------ 施放

    def cast(self, cost, cd, cd_key=None):
        """尝试施放，返回 ``True`` / ``False``。

        参数
        ----
        cost
            ``{资源名: 数量}``。数量须为有限实数；正数表示消耗，负数表示
            回复（结果按 ``[0, cap]`` 钳制）。
        cd
            本次施放要开始的冷却时长（秒），有限且非负；同时表示该技能的
            冷却需求。
        cd_key
            冷却键；缺省由消耗规格规范化得到（与插入顺序无关）。

        非法参数抛 :class:`AbilityCostError` 子类；资源/冷却不足返回
        ``False`` 且不产生任何副作用。
        """

        self._last_reason = None

        # ---- 参数校验（非法输入可区分报错） ------------------------------
        try:
            cooldown_s = self._validate_cd(cd)
            charges = self._validate_cost(cost)
            key = self._resolve_key(cd_key, charges)
        except AbilityCostError as exc:
            resource = getattr(exc, "resource", None)
            if not isinstance(resource, str):
                resource = None
            self._last_reason = _Reason(exc.code, resource)
            raise

        # ---- 阶段 1：冷却（扣除顺序固定：先冷却） ------------------------
        if self._cooldowns.get(key, 0.0) > 0.0:
            self._last_reason = _Reason("cooldown")
            return False

        # ---- 阶段 2：资源（多资源同时校验，任一不足即拒绝） --------------
        current = self._current
        for name, amount in charges:
            if amount > current[name]:
                self._last_reason = _Reason("insufficient", name)
                return False

        # ---- 提交：此前零副作用，失败回滚误差为 0 ------------------------
        if cooldown_s > 0.0:
            self._cooldowns[key] = cooldown_s
        else:
            self._cooldowns.pop(key, None)

        caps = self._caps
        for name, amount in charges:
            value = current[name] - amount
            if value > caps[name]:
                value = caps[name]
            elif value < 0.0:
                value = 0.0
            current[name] = value

        return True

    # ------------------------------------------------------------- 时间推进

    def tick(self, dt):
        """推进 ``dt`` 秒，令所有冷却按线性剩余时间减少并丢弃已归零者。"""

        delta = _real(dt)
        if delta is None or delta < 0.0:
            raise InvalidCooldownError("dt must be a finite non-negative number")
        if delta == 0.0:
            return
        for key in list(self._cooldowns):
            remaining = self._cooldowns[key] - delta
            if remaining <= 0.0:
                del self._cooldowns[key]
            else:
                self._cooldowns[key] = remaining

    # ------------------------------------------------------------- 内部工具

    @staticmethod
    def _validate_cd(cd):
        value = _real(cd)
        if value is None or value < 0.0:
            raise InvalidCooldownError("cd must be a finite non-negative number")
        return value

    def _validate_cost(self, cost):
        """校验消耗字典，返回 ``[(资源名, float)]``（零值跳过）。"""

        if not isinstance(cost, dict):
            raise InvalidCostError(None, "cost must be a mapping")
        caps = self._caps
        charges = []
        for name, amount in cost.items():
            if not isinstance(name, str) or name not in caps:
                raise UnknownResourceError(name if isinstance(name, str) else repr(name))
            value = _real(amount)
            if value is None:
                raise InvalidCostError(name, "cost must be finite")
            if value != 0.0:
                charges.append((name, value))
        return charges

    @staticmethod
    def _resolve_key(cd_key, charges):
        """确定冷却键：显式键优先，否则规范化消耗规格（顺序无关、跳过零值）。

        ``charges`` 是校验后的 ``[(资源名, float)]``，故 ``{'mana': 10}`` 与
        ``{'mana': 10.0}`` 得到同一冷却键。
        """

        if cd_key is not None:
            try:
                hash(cd_key)
            except TypeError:
                raise InvalidCooldownError("cd_key must be hashable") from None
            return cd_key
        return tuple(sorted(charges))
