"""abilitycost 核心 API（初始未实现，仅标准库）。"""


class AbilityCost:
    def __init__(self, caps):
        """构造"""
        raise NotImplementedError

    def cast(self, cost, cd):
        """施放"""
        raise NotImplementedError

    def resource(self, name):
        """资源余量"""
        raise NotImplementedError

    def reason(self):
        """失败原因"""
        raise NotImplementedError
