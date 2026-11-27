import math

import pytest

import abilitycost

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return abilitycost.AbilityCost({'mana': 100.0})

CASES = [
    ("cast", lambda: _a().cast({'mana': 10.0}, 0.0) is True),
    ("resource", lambda: (lambda a: (a.cast({'mana': 10.0}, 0.0), a.resource('mana'))[1] == 90.0)(_a())),
    ("insufficient", lambda: _a().cast({'mana': 200.0}, 0.0) is False),
    ("reason", lambda: (lambda a: (a.cast({'mana': 200.0}, 0.0), a.reason()))(_a())[1] is not None),
    ("rollback", lambda: (lambda a: (a.cast({'mana': 200.0}, 1.0), a.resource('mana'))[1] == 100.0)(_a())),
    ("cap", lambda: (lambda a: (a.cast({'mana': -500.0}, 0.0), a.resource('mana'))[1] <= 100.0)(_a())),
    ("bad_caps", lambda: _raises(lambda: abilitycost.AbilityCost({}))),
    ("bad_cost", lambda: _raises(lambda: _a().cast({'zz': 1.0}, 0.0))),
    ("bad_cd", lambda: _raises(lambda: _a().cast({}, -1.0))),
    ("type", lambda: isinstance(_a().cast({}, 0.0), bool)),
    ("det", lambda: _a().cast({'mana': 10.0}, 0.0) == _a().cast({'mana': 10.0}, 0.0)),
    ("nan", lambda: _raises(lambda: _a().cast({'mana': float('nan')}, 0.0))),
    ("no_mut", lambda: _a().cast({}, 0.0) is not None),
    ("res_type", lambda: isinstance(_a().resource('mana'), float)),
    ("zero_cost", lambda: _a().cast({}, 0.0) is True),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
