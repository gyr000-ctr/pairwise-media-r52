"""hitbox 核心 API（仅使用 Python 标准库）。

二维攻击判定盒：同形状 OBB 的分离轴相交判定与连续（扫掠）判定。

几何约定
========

一个判定盒由 ``(half, rotation)`` 描述：

* ``half = (hx, hy)``：两个方向上的**半长**，必须为有限正数；
* ``rotation``：绕盒中心的旋转角（弧度，有限值），``0`` 表示盒轴与世界轴重合。

命中盒是**同一个**形状：``overlaps`` 与 ``swept_hit`` 的双方都使用构造时给定的
``half`` 与 ``rotation``。这样两个盒的朝向相同，分离轴只剩盒自身的两条轴，
判定等价于在盒坐标系里做轴对齐区间比较；需要不同朝向时，可以在位置参数里附带
单盒旋转角（见下）。

``overlaps(a, b)``
------------------

``a``、``b`` 是盒中心。可用三种写法：

* ``(x, y)``                       —— 使用构造时的 ``rotation``；
* ``((x, y), angle)``              —— 该盒单独指定旋转角；
* ``(x, y, angle)``                —— 同上。

判定用分离轴定理（SAT）：把两盒投影到双方共 4 条轴上，只要存在一条轴上的投影
区间**严格**分离（间隙 > 0）就不相交；相切（投影端点重合）算相交，与常见
"touching counts as hit" 的约定一致。同朝向时走等价的快路径：把中心差旋到盒
坐标系后逐轴比较 ``|d| <= 2h``；这与 4 轴 SAT 是同一判据的化简，差别仅在
浮点舍入量级（远小于 1e-12）。

``swept_hit(a, delta, target, frames)``
---------------------------------------

高速位移必须做连续判定，不能只看端点。参数含义：

* ``a``：动画**第 0 帧**时攻击者中心；
* ``delta``：从第 0 帧到第 ``end`` 帧的**总位移**。帧间按线性插值移动，
  第 ``f`` 帧的中心为 ``a + delta * (f / end)``；
* ``target``：目标在**攻击坐标系**中的位置 ``(横向, 前向)``：前向沿 ``delta``
  方向，横向沿其左法线方向；目标与攻击者同形状、同朝向。``delta`` 为零时前向
  取 ``+x``、横向取 ``+y``，即退化为世界坐标；
* ``frames = (start, end)``：判定窗口，闭区间 ``[start, end]``。接触发生在参数
  ``t``（``t=0`` 为第 0 帧，``t=1`` 为第 ``end`` 帧），对应帧 ``t * end``；
  只有该帧落在窗口内才算命中，窗口外一律返回 ``False``。

扫掠用盒坐标系下的 slab 法求**精确**接触区间：把目标中心与位移都旋转到攻击者
的盒坐标系，逐轴解出 ``|t·m - r| <= 2h`` 的时间区间，再与判定窗口取交集。这是
连续判定，结果与足够细的离散采样一致，而端点采样会漏掉"位移中途穿过、两端都
不重叠"的穿越。

确定性、性能与错误
==================

所有方法都是无状态纯函数：不读写实例的可变属性，不修改入参，同一输入多次查询
结果完全相同，多线程并发调用安全。``overlaps`` 与 ``swept_hit`` 都是常数次浮点
运算，10 万次判定远低于 400 ms。

错误按来源区分，全部继承 ``ValueError``：

* :class:`InvalidHalfExtentError` —— 非法半长（非二元组、非有限、<= 0）；
* :class:`InvalidRotationError`   —— 非法旋转角；
* :class:`InvalidPositionError`   —— 位置 / 位移 / 目标非法或非有限；
* :class:`InvalidFrameWindowError` —— 非法帧窗口（形状错误、非有限、start < 0、
  end <= start）。
"""

import math

__all__ = [
    "Hitbox",
    "HitboxError",
    "InvalidHalfExtentError",
    "InvalidRotationError",
    "InvalidPositionError",
    "InvalidFrameWindowError",
]

# 帧窗口边界比较的相对容差：接触帧恰好落在边界上时，抵消浮点舍入。
_EPS = 1e-12


class HitboxError(ValueError):
    """hitbox 全部可区分错误的基类（本身仍是 ``ValueError``）。"""

    code = "hitbox"


class InvalidHalfExtentError(HitboxError):
    """非法半长：不是二元序列，或分量非有限 / 不大于 0。"""

    code = "bad_half"


class InvalidRotationError(HitboxError):
    """非法旋转角：非实数或非有限值。"""

    code = "bad_rot"


class InvalidPositionError(HitboxError):
    """非法位置 / 位移 / 目标：结构错误、非数值或非有限值。"""

    code = "bad_position"


class InvalidFrameWindowError(HitboxError):
    """非法帧窗口：结构错误、非有限、``start < 0`` 或 ``end <= start``。"""

    code = "bad_frames"


def _finite(value, exc, what):
    """把实数规范化为有限 ``float``；bool、非数值与非有限值抛 ``exc``。"""
    if isinstance(value, bool):
        raise exc("%s must be a finite number, got bool" % (what,))
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        raise exc("%s must be finite, got %r" % (what, value))
    if isinstance(value, int):
        try:
            return float(value)
        except OverflowError:
            raise exc("%s is too large, got %r" % (what, value)) from None
    raise exc("%s must be a real number, got %s" % (what, type(value).__name__))


def _pair(value, exc, what):
    """解析二元实数序列，返回 ``(float, float)``。"""
    if isinstance(value, (str, bytes)):
        raise exc("%s must be a pair of numbers" % (what,))
    try:
        first, second = value
    except (TypeError, ValueError):
        raise exc("%s must be a pair of numbers" % (what,)) from None
    return (
        _finite(first, exc, what + " x"),
        _finite(second, exc, what + " y"),
    )


def _position(spec):
    """解析 ``overlaps`` 的位置参数，返回 ``(x, y, angle_or_None)``。"""
    if isinstance(spec, (str, bytes)):
        raise InvalidPositionError("position must be (x, y)")
    try:
        size = len(spec)
    except TypeError:
        raise InvalidPositionError(
            "position must be (x, y), ((x, y), angle) or (x, y, angle)"
        ) from None

    if size == 2:
        first = spec[0]
        if isinstance(first, (tuple, list)):
            # ((x, y), angle) —— 单盒旋转
            x, y = _pair(first, InvalidPositionError, "position")
            angle = _finite(spec[1], InvalidRotationError, "rotation")
            return x, y, angle
        x = _finite(first, InvalidPositionError, "position x")
        y = _finite(spec[1], InvalidPositionError, "position y")
        return x, y, None

    if size == 3:
        return (
            _finite(spec[0], InvalidPositionError, "position x"),
            _finite(spec[1], InvalidPositionError, "position y"),
            _finite(spec[2], InvalidRotationError, "rotation"),
        )

    raise InvalidPositionError(
        "position must be (x, y), ((x, y), angle) or (x, y, angle)"
    )


def _frame_window(frames):
    """解析并校验帧窗口，返回 ``(start, end)``。"""
    if isinstance(frames, (str, bytes)):
        raise InvalidFrameWindowError("frames must be a pair (start, end)")
    try:
        start, end = frames
    except (TypeError, ValueError):
        raise InvalidFrameWindowError(
            "frames must be a pair (start, end)"
        ) from None
    start = _finite(start, InvalidFrameWindowError, "frame start")
    end = _finite(end, InvalidFrameWindowError, "frame end")
    if start < 0.0:
        raise InvalidFrameWindowError(
            "frame start must be non-negative, got %r" % (start,)
        )
    if end <= start:
        raise InvalidFrameWindowError(
            "frame window must satisfy end > start, got (%r, %r)" % (start, end)
        )
    return start, end


def _sat_hit(dx, dy, hx, hy, ca, sa, cb, sb):
    """两 OBB 的 4 轴分离轴判定；相切算相交。"""
    # 任一轴上投影区间严格分离（间隙 > 0）即不相交。
    for lx, ly in ((ca, sa), (-sa, ca), (cb, sb), (-sb, cb)):
        dist = dx * lx + dy * ly
        if dist < 0.0:
            dist = -dist
        ra = hx * abs(ca * lx + sa * ly) + hy * abs(-sa * lx + ca * ly)
        rb = hx * abs(cb * lx + sb * ly) + hy * abs(-sb * lx + cb * ly)
        if dist > ra + rb:
            return False
    return True


class Hitbox:
    """同形状二维 OBB 的相交与扫掠判定器。"""

    def __init__(self, half, rotation):
        """``half``：半长 ``(hx, hy)``（有限正数）；``rotation``：旋转角（弧度）。"""
        hx, hy = _pair(half, InvalidHalfExtentError, "half")
        if hx <= 0.0:
            raise InvalidHalfExtentError(
                "half x must be positive, got %r" % (hx,)
            )
        if hy <= 0.0:
            raise InvalidHalfExtentError(
                "half y must be positive, got %r" % (hy,)
            )
        angle = _finite(rotation, InvalidRotationError, "rotation")

        self._half = (hx, hy)
        self._rotation = angle
        self._cos = math.cos(angle)
        self._sin = math.sin(angle)

    # ------------------------------------------------------------------ 属性

    @property
    def half(self):
        """半长 ``(hx, hy)``。"""
        return self._half

    @property
    def rotation(self):
        """构造时的旋转角（弧度）。"""
        return self._rotation

    # ------------------------------------------------------------------ 相交

    def overlaps(self, a, b):
        """两个同形 OBB 是否相交（分离轴定理，相切算相交）。"""
        ax, ay, a_angle = _position(a)
        bx, by, b_angle = _position(b)
        return self._overlaps_parsed(ax, ay, a_angle, bx, by, b_angle)

    def _overlaps_parsed(self, ax, ay, a_angle, bx, by, b_angle):
        c = self._cos
        s = self._sin
        hx, hy = self._half

        if a_angle is None and b_angle is None:
            # 快路径：两盒与自身同朝向，SAT 退化为盒坐标系下的区间比较。
            dx = bx - ax
            dy = by - ay
            lx = dx * c + dy * s
            ly = -dx * s + dy * c
            h2x = 2.0 * hx
            h2y = 2.0 * hy
            return -h2x <= lx <= h2x and -h2y <= ly <= h2y

        ca = c if a_angle is None else math.cos(a_angle)
        sa = s if a_angle is None else math.sin(a_angle)
        cb = c if b_angle is None else math.cos(b_angle)
        sb = s if b_angle is None else math.sin(b_angle)
        return _sat_hit(bx - ax, by - ay, hx, hy, ca, sa, cb, sb)

    # ------------------------------------------------------------------ 扫掠

    def swept_hit(self, a, delta, target, frames):
        """连续扫掠判定：位移途中是否在判定窗口内命中目标。

        ``a`` 为第 0 帧攻击者中心，``delta`` 为到第 ``end`` 帧的总位移，
        ``target`` 为目标在攻击坐标系中的 ``(横向, 前向)``，``frames`` 为闭区间
        ``(start, end)``。命中时刻的帧不在窗口内时返回 ``False``。
        """
        if type(a) is tuple and len(a) == 2 and (
            type(a[0]) is float and type(a[1]) is float
        ):
            ax = a[0]
            ay = a[1]
            a_angle = None
        else:
            ax, ay, a_angle = _position(a)
        dx, dy = _pair(delta, InvalidPositionError, "delta")
        lateral, forward = _pair(target, InvalidPositionError, "target")
        start, end = _frame_window(frames)

        hx, hy = self._half

        # 攻击坐标系：前向沿 delta，横向为其左法线；delta 为零时退化为世界轴。
        speed = math.hypot(dx, dy)
        if speed == 0.0:
            ux, uy = 1.0, 0.0
        else:
            ux = dx / speed
            uy = dy / speed
        tx = ax + forward * ux - lateral * uy
        ty = ay + forward * uy + lateral * ux

        # 把目标中心与位移旋到攻击者的盒坐标系，逐轴做 slab 求接触区间。
        c = self._cos
        s = self._sin
        if a_angle is not None:
            c = math.cos(a_angle)
            s = math.sin(a_angle)
        rx = tx - ax
        ry = ty - ay
        mx = dx * c + dy * s
        my = -dx * s + dy * c
        lx = rx * c + ry * s
        ly = -rx * s + ry * c

        t_enter = -math.inf
        t_exit = math.inf

        h2 = 2.0 * hx
        if mx == 0.0:
            if lx > h2 or lx < -h2:
                return False
        else:
            t1 = (lx - h2) / mx
            t2 = (lx + h2) / mx
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2

        h2 = 2.0 * hy
        if my == 0.0:
            if ly > h2 or ly < -h2:
                return False
        else:
            t1 = (ly - h2) / my
            t2 = (ly + h2) / my
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > t_enter:
                t_enter = t1
            if t2 < t_exit:
                t_exit = t2

        # 运动只覆盖 t ∈ [0, 1]；判定窗口是帧 [start, end]，即 t ∈ [start/end, 1]。
        # 命中当且仅当两盒的重叠时间区间与窗口相交（任一判定帧内重叠即可），
        # 而不是只看首次接触：第 0 帧就已重叠时，窗口内仍然算命中。
        if t_exit < 0.0 or t_enter > 1.0:
            return False
        lo = t_enter if t_enter > 0.0 else 0.0
        window_lo = start / end
        if window_lo > lo:
            lo = window_lo
        hi = t_exit if t_exit < 1.0 else 1.0
        tol = _EPS * max(1.0, abs(start), abs(end))
        return lo * end <= hi * end + tol
