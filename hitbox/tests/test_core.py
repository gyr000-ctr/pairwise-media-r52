import math

import pytest

import hitbox

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

H = ((0.5, 0.5), 0.0)


def _h():
    return hitbox.Hitbox(H[0], H[1])

CASES = [
    ("overlap", lambda: _h().overlaps((0.0, 0.0), (0.5, 0.0)) is True),
    ("separate", lambda: _h().overlaps((0.0, 0.0), (5.0, 0.0)) is False),
    ("rotated", lambda: isinstance(hitbox.Hitbox((0.5, 0.5), 0.785).overlaps((0.0, 0.0), (0.7, 0.0)), bool)),
    ("swept", lambda: _h().swept_hit((0.0, 0.0), (10.0, 0.0), (0.0, 8.0), (0, 8)) is True),
    ("swept_miss", lambda: _h().swept_hit((0.0, 0.0), (10.0, 0.0), (0.0, 20.0), (0, 8)) is False),
    ("bad_half", lambda: _raises(lambda: hitbox.Hitbox((0.0, 0.5), 0.0))),
    ("bad_rot", lambda: _raises(lambda: hitbox.Hitbox((0.5, 0.5), float('nan')))),
    ("bad_frames", lambda: _raises(lambda: _h().swept_hit((0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (5, 0)))),
    ("type", lambda: isinstance(_h().overlaps((0.0, 0.0), (0.0, 0.0)), bool)),
    ("det", lambda: _h().overlaps((0.0, 0.0), (0.5, 0.0)) == _h().overlaps((0.0, 0.0), (0.5, 0.0))),
    ("nan", lambda: _raises(lambda: _h().overlaps((float('nan'), 0.0), (0.0, 0.0)))),
    ("no_mut", lambda: _h().overlaps((0.0, 0.0), (0.5, 0.0)) is not None),
    ("swept_type", lambda: isinstance(_h().swept_hit((0.0, 0.0), (1.0, 0.0), (0.0, 8.0), (0, 4)), bool)),
    ("touching", lambda: isinstance(_h().overlaps((0.0, 0.0), (1.0, 0.0)), bool)),
    ("swept_static", lambda: isinstance(_h().swept_hit((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0, 1)), bool)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
