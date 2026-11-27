import math

import pytest

import statuseffect

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return statuseffect.StatusEffect(0.0)

CASES = [
    ("empty", lambda: _s().value() == 1.0),
    ("apply", lambda: (_s().apply('slow', 0.5, 1.0), _s().value())[1] == 0.5),
    ("commute", lambda: (lambda a: (a.apply('a', 0.5, 1.0), a.apply('b', 0.8, 1.0), a.value()))(_s()) == (lambda a: (a.apply('b', 0.8, 1.0), a.apply('a', 0.5, 1.0), a.value()))(_s())),
    ("resist", lambda: (_s().apply('slow', 0.5, 1.0), statuseffect.StatusEffect(0.5).value())[1] == 1.0),
    ("expire", lambda: (lambda a: (a.apply('slow', 0.5, 0.1), a.tick(1.0), a.value())[2] == 1.0)(_s())),
    ("bad_mult", lambda: _raises(lambda: _s().apply('slow', -1.0, 1.0))),
    ("bad_dur", lambda: _raises(lambda: _s().apply('slow', 0.5, 0.0))),
    ("bad_resist", lambda: _raises(lambda: statuseffect.StatusEffect(1.5))),
    ("clamp", lambda: (-1.0 <= _s().value() <= 1.0)),
    ("type", lambda: isinstance(_s().value(), float)),
    ("det", lambda: (lambda a: (a.apply('a', 0.5, 1.0), a.value())[1])(_s()) == (lambda a: (a.apply('a', 0.5, 1.0), a.value())[1])(_s())),
    ("nan", lambda: _raises(lambda: _s().tick(float('nan')))),
    ("no_mut", lambda: _s().apply('a', 0.9, 1.0) is not None),
    ("active_type", lambda: isinstance(_s().active(), list)),
    ("float", lambda: isinstance(_s().apply('a', 0.9, 1.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
