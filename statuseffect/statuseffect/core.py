"""statuseffect 核心 API（初始未实现，仅标准库）。"""


class StatusEffect:
    def apply(self, name, mult, dur):
        """施加"""
        raise NotImplementedError

    def tick(self, dt):
        """推进"""
        raise NotImplementedError

    def value(self):
        """当前乘子"""
        raise NotImplementedError

    def active(self):
        """生效列表"""
        raise NotImplementedError
