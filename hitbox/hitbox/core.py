"""hitbox 核心 API（初始未实现，仅标准库）。"""


class Hitbox:
    def __init__(self, half, rotation):
        """构造"""
        raise NotImplementedError

    def overlaps(self, a, b):
        """OBB 相交"""
        raise NotImplementedError

    def swept_hit(self, a, delta, target, frames):
        """扫掠判定"""
        raise NotImplementedError
