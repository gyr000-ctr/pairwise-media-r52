import math

import pytest

import loottable

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

T = {"common": [("gold", 90.0), ("gem", 10.0)]}


def _l():
    return loottable.LootTable(T, 1)

CASES = [
    ("roll", lambda: isinstance(_l().roll('common'), tuple)),
    ("in_table", lambda: _l().roll('common')[0] in ('gold', 'gem')),
    ("prob_sum", lambda: abs(sum(_l().probabilities('common')) - 1.0) < 1e-12),
    ("det", lambda: _l().roll('common') == _l().roll('common')),
    ("seed_diff", lambda: _l().roll('common') != loottable.LootTable(T, 2).roll('common')),
    ("bad_tier", lambda: _raises(lambda: _l().roll('zz'))),
    ("bad_tiers", lambda: _raises(lambda: loottable.LootTable({}, 1))),
    ("bad_weight", lambda: _raises(lambda: loottable.LootTable({'a': [('x', 0.0)]}, 1))),
    ("type", lambda: isinstance(_l().probabilities('common'), list)),
    ("det_prob", lambda: _l().probabilities('common') == _l().probabilities('common')),
    ("nan", lambda: _raises(lambda: loottable.LootTable({'a': [('x', float('nan'))]}, 1))),
    ("no_mut", lambda: _l().roll('common') is not None),
    ("count_range", lambda: _l().roll('common')[1] >= 1),
    ("prob_type", lambda: isinstance(_l().probabilities('common')[0], float)),
    ("single", lambda: loottable.LootTable({'a': [('x', 1.0)]}, 1).roll('a')[0] == 'x'),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
