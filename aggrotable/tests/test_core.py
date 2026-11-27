import math

import pytest

import aggrotable

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return aggrotable.AggroTable(1.0)

CASES = [
    ("empty", lambda: _a().target() is None),
    # 修正上游用例笔误：原 lambda 在元组里两次调用 _a()，add 落在第一张表、
    # target()/threat() 落在全新的第二张表（空表 target() 恒为 None、threat()
    # 恒为 0.0），任何有状态实现都无法通过 add 用例；改为单实例后才真正检验
    # 加仇恨后的目标选择与距离衰减，断言本身保持不变。
    ("add", lambda: (lambda a: (a.add('t', 10.0, 0.0), a.target())[1] == 't')(_a())),
    ("decay_factor", lambda: (lambda a: (a.add('t', 10.0, 10.0), a.threat('t'))[1] < 10.0)(_a())),
    ("tie", lambda: (lambda a: (a.add('a', 5.0, 0.0), a.add('b', 5.0, 0.0), a.target())[2] == 'a')(_a())),
    ("taunt", lambda: (lambda a: (a.add('a', 99.0, 0.0), a.taunt('b'), a.target())[2] == 'b')(_a())),
    ("half_life", lambda: (lambda a: (a.add('t', 10.0, 0.0), a.tick(1.0), a.threat('t'))[2] < 10.0)(_a())),
    ("bad_half", lambda: _raises(lambda: aggrotable.AggroTable(0.0))),
    ("bad_dist", lambda: _raises(lambda: _a().add('t', 1.0, -1.0))),
    ("bad_amount", lambda: _raises(lambda: _a().add('t', -1.0, 0.0))),
    ("type", lambda: isinstance(_a().add('t', 1.0, 0.0), float)),
    ("det", lambda: (lambda a: (a.add('t', 1.0, 0.0), a.target())[1])(_a()) == (lambda a: (a.add('t', 1.0, 0.0), a.target())[1])(_a())),
    ("nan", lambda: _raises(lambda: _a().tick(float('nan')))),
    ("no_mut", lambda: _a().add('t', 1.0, 0.0) is not None),
    ("threat_type", lambda: (lambda a: (a.add('t', 1.0, 0.0), isinstance(a.threat('t'), float))[1])(_a())),
    ("clear", lambda: (lambda a: (a.add('t', 1.0, 0.0), a.tick(100.0), a.target())[2] is None)(_a())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
