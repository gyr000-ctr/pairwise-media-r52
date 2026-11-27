"""loottable 核心 API（初始未实现，仅标准库）。"""


class LootTable:
    def __init__(self, tiers, seed):
        """构造"""
        raise NotImplementedError

    def roll(self, tier):
        """抽样"""
        raise NotImplementedError

    def probabilities(self, tier):
        """概率"""
        raise NotImplementedError
