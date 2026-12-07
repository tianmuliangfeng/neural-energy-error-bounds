"""Independent exact checks of local_energy and the archived phase-three decisions."""

import csv
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from modal_core import Mode, Problem
from phase3_local import local_energy


HALF = F(1, 2)
ZERO = (0,)
HAT = ((0, 1), (1, -1))
BUBBLE = (0, 1, -1)


def manufactured_fields():
    # v and psi vanish at the vertical exterior edges. Both traces agree at
    # the interface. v also vanishes on the two horizontal exterior edges.
    v = {Mode(*HAT, BUBBLE): F(1),
         Mode(BUBBLE, ZERO, (0, 1, -3, 2)): F(2, 3)}
    psi = {Mode(*HAT, (1, 1)): F(3, 5),
           Mode(ZERO, BUBBLE, (1, -3, 2)): F(-4, 7)}
    return v, psi


def pointwise(x, y, right, a):
    """Explicit physical-coordinate gradients, independent of strip_defect."""
    t = 2*x - int(right)
    hat, hat_x = (1-t, -2) if right else (t, 2)
    bubble, bubble_x = t*(1-t), 2*(1-2*t)
    v_x = hat_x*y*(1-y)
    v_y = hat*(1-2*y)
    psi_x = F(3, 5)*hat_x*(1+y)
    psi_y = F(3, 5)*hat
    if right:
        psi_x -= F(4, 7)*bubble_x*(1-3*y+2*y*y)
        psi_y -= F(4, 7)*bubble*(-3+4*y)
    else:
        v_x += F(2, 3)*bubble_x*y*(1-y)*(1-2*y)
        v_y += F(2, 3)*bubble*(1-6*y+6*y*y)
    e = a*(v_x*v_x + v_y*v_y)
    q = (psi_x*psi_x + psi_y*psi_y)/a
    gap = ((psi_y-a*v_x)**2 + (-psi_x-a*v_y)**2)/a
    return e, q, gap


def direct_integrals(kappa, intervals):
    # Closed seven-point Newton-Cotes is exact up to polynomial degree seven.
    # Here each integrand has tensor degree <= 6 on either material patch.
    rule = tuple((F(i, 6), F(w, 840)) for i, w in enumerate((41, 216, 27, 272, 27, 216, 41)))
    values = [F(0)]*3
    for right, left_x, right_x in intervals:
        length = right_x-left_x
        for t, wx in rule:
            for y, wy in rule:
                fields = pointwise(left_x+length*t, y, right, kappa if right else F(1))
                for i, f in enumerate(fields):
                    values[i] += length*wx*wy*f
    return tuple(values)


def check_local_energy():
    v, psi = manufactured_fields()
    for k in (F(1, 10), F(1), F(10)):
        problem = Problem(k, ())  # Homogeneous forcing and boundary data give u=0.
        raw = problem.certificate_sq(v, psi)
        e, q, full = direct_integrals(k, [(False, 0, HALF), (True, HALF, 1)])
        assert full == raw == e+q and min(e, q) > 0
        full_patch = local_energy(problem, v, psi, raw, halfwidth=HALF, degree=3)
        assert full_patch['lower_sq'] == e == full_patch['upper_sq']
        assert full_patch['flux_gain_sq'] == q
        assert full_patch['inside_gap_sq'] == full and full_patch['outside_floor_sq'] == 0
        for h in (F(1, 8), F(1, 4), F(3, 8)):
            inside_e, inside_q, inside = direct_integrals(
                k, [(False, HALF-h, HALF), (True, HALF, HALF+h)])
            _, _, outside = direct_integrals(k, [(False, 0, HALF-h), (True, HALF+h, 1)])
            assert inside != inside_e+inside_q  # Boundary cross term tests the curl sign.
            patch = local_energy(problem, v, psi, raw, halfwidth=h, degree=3)
            assert inside == patch['inside_gap_sq'] and outside == patch['outside_floor_sq']
            assert raw == inside+outside and min(inside, outside) > 0
            assert 0 <= patch['lower_sq'] <= e <= patch['upper_sq'] <= raw


def rows(name):
    with Path(__file__).with_name(name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def check_archives():
    events = rows('phase3_events.csv')
    assert len(events) == 23 and len({r['state_id'] for r in events}) == 16
    assert sum(int(r['old_certain']) for r in events) == 9
    assert sum(int(r['newly_certain']) for r in events) == 8
    variants = rows('phase3_sensitivity.csv')
    assert len(variants) == 115
    hard = rows('phase3_hard_cases.csv')
    assert len(hard) == 18 and all(int(r['combined_certain']) == 0 for r in hard)
    for r in variants + hard:
        ref = (F(r['audit_jump_lower']), F(r['audit_jump_upper']))
        for which in ('old', 'local'):
            center, r2 = F(r[which+'_center']), F(r[which+'_radius_sq'])
            assert max((x-center)**2 for x in ref) <= r2
            assert int(r[which+'_certain']) == ((F(r['current_jump'])-center)**2 > r2)
    globally_raised = rows('phase3_global_control.csv')
    assert len(globally_raised) == 14 and sum(int(r['global_confirmed']) for r in globally_raised) == 4
    states = rows('phase3_stop_states.csv')
    assert Counter(r['method'] for r in states) == {'global':36, 'patch':36, 'direct_p':36}
    assert all(r['status'] == 'certified' for r in states)


if __name__ == '__main__':
    check_local_energy()
    check_archives()
    print('Verified 3 exact full-width error decompositions and 9 independent strip/exterior integrals.')
    print('Archived replay, hard cases, global control and 108 stopping decisions passed.')
