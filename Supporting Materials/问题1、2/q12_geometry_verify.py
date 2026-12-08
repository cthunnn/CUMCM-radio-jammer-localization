"""Offline Q1/Q2 verification. Standard library only; never contacts the simulator.

Half-plane geometry uses floating point with explicit tolerances. Polar-cell
covering bounds certify inequalities in real arithmetic; this is not an
outward-rounded interval-arithmetic implementation or a global optimizer.
"""
import argparse
import itertools
import json
import math
from pathlib import Path


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def bearing_halfplanes(station, angle_deg, epsilon_deg=1.0):
    """Return (a,b,c) for a*x+b*y <= c; angles are CCW from east."""
    lo, hi = [math.radians(angle_deg + sign * epsilon_deg) for sign in (-1, 1)]
    normals = [(math.sin(lo), -math.cos(lo)), (-math.sin(hi), math.cos(hi))]
    return [(a, b, a * station[0] + b * station[1]) for a, b in normals]


def intersect_halfplanes(planes, tol=1e-8):
    """Small-input reference algorithm, O(m^3); handles empty/unbounded/degenerate.

    Feasibility: nearest point to the origin has 0, 1 or 2 independent active
    constraints. Boundedness: inspect the recession cone A*d <= 0 separately.
    No artificial bounding square is used to claim boundedness.
    """
    rows = []
    for a, b, c in planes:
        length = math.hypot(a, b)
        if length == 0:
            if c < -tol:
                return {'kind': 'empty', 'vertices': []}
        else:
            rows.append((a / length, b / length, c / length))

    def feasible(p):
        return all(a * p[0] + b * p[1] <= c + tol for a, b, c in rows)

    candidates = [(0.0, 0.0)] + [(a * c, b * c) for a, b, c in rows]
    intersections = []
    for (a, b, c), (d, e, f) in itertools.combinations(rows, 2):
        det = a * e - b * d
        if abs(det) <= 1e-12:
            continue
        p = ((c * e - b * f) / det, (a * f - c * d) / det)
        if feasible(p) and not any(math.dist(p, q) <= tol for q in intersections):
            intersections.append(p)
    candidates.extend(intersections)
    witness = next((p for p in candidates if feasible(p)), None)
    if witness is None:
        return {'kind': 'empty', 'vertices': []}
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for a, b, _ in rows:
        directions.extend([(b, -a), (-b, a)])
    recession = next((v for v in directions if all(a * v[0] + b * v[1] <= 1e-12 for a, b, _ in rows)), None)
    if recession is not None:
        return {'kind': 'unbounded', 'vertices': intersections, 'recession_direction': recession}
    if not intersections:
        raise ArithmeticError('Bounded feasible set without vertices: inspect numerical conditioning')
    cx = sum(p[0] for p in intersections) / len(intersections)
    cy = sum(p[1] for p in intersections) / len(intersections)
    intersections.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    kind = 'point' if len(intersections) == 1 else 'segment' if len(intersections) == 2 else 'polygon'
    return {'kind': kind, 'vertices': intersections}


def minimum_enclosing_circle(points):
    """Enumerate 1/2/3-point support circles. Reference algorithm for small sets."""
    if not points:
        raise ValueError('Empty set has no localization target')
    circles = [(p, 0.0) for p in points]
    for a, b in itertools.combinations(points, 2):
        c = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        circles.append((c, math.dist(a, b) / 2))
    for a, b, c in itertools.combinations(points, 3):
        u, v = sub(b, a), sub(c, a)
        det = 2 * (u[0] * v[1] - u[1] * v[0])
        if abs(det) <= 1e-12:
            continue
        uu, vv = dot(u, u), dot(v, v)
        center = (a[0] + (uu * v[1] - u[1] * vv) / det,
                a[1] + (u[0] * vv - uu * v[0]) / det)
        circles.append((center, math.dist(center, a)))
    return min((c for c in circles if all(math.dist(p, c[0]) <= c[1] + 1e-8 for p in points)), key=lambda c: c[1])


def polygon_metrics(planes):
    result = intersect_halfplanes(planes)
    if result['kind'] in ('empty', 'unbounded'):
        return result
    vertices = result['vertices']
    a, b = max(itertools.product(vertices, repeat=2), key=lambda pair: math.dist(*pair))
    diameter = math.dist(a, b)
    center, radius = minimum_enclosing_circle(vertices)
    midpoint = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    result.update(diameter_m=diameter, farthest_pair=[a, b], mec_center=center,
                mec_radius_m=radius, diameter_circle_covers=radius <= diameter / 2 + 1e-8,
                fixed_diameter_circle_max_radius_m=max(math.dist(p, midpoint) for p in vertices),
                clear_at_mec_guaranteed=radius <= 20 - 1e-7)
    return result


def polar_cover(station=(0., 0.), alpha_deg=0., epsilon_deg=1.,
                r_min=5., r_max=1500., radial_ratio=1.02, angle_cells=16):
    """Cover the CLOSED annular sector by disks, then conservatively filter A0.

    Cell center q uses polar midpoint. For all g in that polar cell,
    |g-q| <= h = (r_hi-r_lo)/2 + 2*r_hi*sin((theta_hi-theta_lo)/4).
    Keeping r=5 is an outer relaxation of the physical strict inequality.
    Centers need not be feasible source points; disk coverage is what matters.
    """
    if not (0 < r_min < r_max and radial_ratio > 1 and angle_cells >= 1 and 0 < epsilon_deg < 90):
        raise ValueError('Invalid covering parameters')
    angle_step = math.radians(2 * epsilon_deg / angle_cells)
    start_angle = math.radians(alpha_deg - epsilon_deg)
    cells = []
    lo = r_min
    while lo < r_max:
        hi = min(r_max, lo * radial_ratio)
        r = (lo + hi) / 2
        h = (hi - lo) / 2 + 2 * hi * math.sin(angle_step / 4)
        for j in range(angle_cells):
            angle = start_angle + (j + .5) * angle_step
            q = (station[0] + r * math.cos(angle), station[1] + r * math.sin(angle))
            if math.hypot(*q) - h <= 1800:
                cells.append((q, h, hi))
        lo = hi
    return cells


def acute_angle(a, b):
    if math.hypot(*a) == 0 or math.hypot(*b) == 0:
        raise ValueError('Angle at a zero vector is undefined')
    return math.atan2(abs(a[0] * b[1] - a[1] * b[0]), abs(dot(a, b)))


def certify_point(p, cells, station=(0., 0.), epsilon_deg=1., kappa=.2):
    """Bounds over the continuum, NOT checks of source grid nodes alone.

    Angular change <= asin(h/|q-S|)+asin(h/|q-p|). Near-only cells are
    absorbing clear states. Ambiguous singular cells fail conservatively.
    E is a linearized SURROGATE; its bound is not a nonlinear error theorem.
    """
    if not cells:
        raise ValueError('No cover: empty or inconsistent source state')
    max_distance = 0.
    lower_angle = math.pi / 2
    max_error = 0.
    for q, h, r_hi in cells:
        r2 = math.dist(p, q)
        d_hi = r2 + h
        max_distance = max(max_distance, d_hi)
        if d_hi <= 5:
            continue # every possible source in this cell would yield near
        r1 = math.dist(station, q)
        if h >= min(r1, r2):
            angle = 0.
        else:
            angle = max(0., acute_angle(sub(q, station), sub(q, p))
                        - math.asin(h / r1) - math.asin(h / r2))
        lower_angle = min(lower_angle, angle)
        error = (math.radians(epsilon_deg) * math.hypot(r_hi, d_hi)
                / (math.sqrt(2) * math.sin(angle / 2))) if angle > 0 else math.inf
        max_error = max(max_error, error)
    return dict(point=p, distance_upper_m=max_distance,
                angle_lower_deg=math.degrees(lower_angle), surrogate_upper_m=max_error,
                travel_time_s=math.dist(p, station) / 5,
                objective_upper_s=math.dist(p, station) / 5 + kappa * max_error,
                receiver_guaranteed=max_distance <= 1000 - 1e-7)


def regression_checks():
    # These catch the original degenerate/unbounded-set and diameter-circle errors.
    assert intersect_halfplanes([(1, 0, 0), (-1, 0, -1)])['kind'] == 'empty'
    assert intersect_halfplanes(bearing_halfplanes((0, 0), 0))['kind'] == 'unbounded'
    assert intersect_halfplanes([(1, 0, 1), (-1, 0, 0)])['kind'] == 'unbounded' # strip with no vertices
    segment = polygon_metrics([(0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 2)])
    assert segment['kind'] == 'segment' and abs(segment['diameter_m'] - 2) < 1e-8
    point = polygon_metrics([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])
    assert point['kind'] == 'point' and point['diameter_m'] == 0
    _, radius = minimum_enclosing_circle([(0, 0), (2, 0), (1, math.sqrt(3))])
    assert abs(radius - 2 / math.sqrt(3)) < 1e-8 and radius > 1
    wrap = bearing_halfplanes((0, 0), 359.5)
    assert all(a * 100 + b * 0 <= c + 1e-8 for a, b, c in wrap)
    # q=p must never evaluate an undefined angle for a wholly near cell.
    near = certify_point((10, 0), [((10, 0), .1, 10.1)])
    assert near['surrogate_upper_m'] == 0 and near['angle_lower_deg'] == 90
    return ['empty', 'unbounded_wedge', 'unbounded_strip', 'segment', 'point',
            'equilateral_counterexample', 'angle_wraparound', 'near_absorption']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='q12_verification.json')
    args = parser.parse_args()
    checks = regression_checks()
    planes = bearing_halfplanes((-1000, 0), 0) + bearing_halfplanes((0, -1000), 90)
    q1 = polygon_metrics(planes)
    cells = polar_cover()
    candidates = [certify_point((float(a), float(b)), cells)
                for a in range(650, 851, 25) for b in range(450, 701, 10)]
    safe = [p for p in candidates if p['receiver_guaranteed']]
    best_angle = max(p['angle_lower_deg'] for p in safe)
    tau = max(0, best_angle - 1.) # 1 degree design slack, not a theorem of optimality
    selected = min((p for p in safe if p['angle_lower_deg'] >= tau), key=lambda p: p['objective_upper_s'])
    sensitivity = {}
    for kappa in (.1, .2, .4):
        choice = min(
            (p for p in safe if p['angle_lower_deg'] >= tau),
            key=lambda p: p['travel_time_s'] + kappa * p['surrogate_upper_m'],
        )
        sensitivity[str(kappa)] = {
            'point': choice['point'],
            'objective_s': choice['travel_time_s'] + kappa * choice['surrogate_upper_m'],
            'travel_time_s': choice['travel_time_s'],
            'surrogate_upper_m': choice['surrogate_upper_m'],
        }
    fine = polar_cover(radial_ratio=1.005, angle_cells=40)
    fine_bound = certify_point(selected['point'], fine)
    assert fine_bound['receiver_guaranteed'] and fine_bound['angle_lower_deg'] >= tau
    # Independently check a dense grid, supplementing rather than replacing the cover bound.
    sampled_max_distance, sampled_min_angle, sampled_max_error = 0., 90., 0.
    for i in range(301):
        r = 5 + 1495 * i / 300
        for j in range(41):
            angle = math.radians(-1 + 2 * j / 40)
            g = (r * math.cos(angle), r * math.sin(angle))
            r2 = math.dist(g, selected['point'])
            phi = acute_angle(g, sub(g, selected['point']))
            sampled_max_distance = max(sampled_max_distance, r2)
            sampled_min_angle = min(sampled_min_angle, math.degrees(phi))
            sampled_max_error = max(sampled_max_error, math.radians(1) * math.hypot(r, r2) / (math.sqrt(2) * math.sin(phi / 2)))
    assert sampled_max_distance <= fine_bound['distance_upper_m'] + 1e-7
    assert sampled_min_angle >= fine_bound['angle_lower_deg'] - 1e-7
    assert sampled_max_error <= fine_bound['surrogate_upper_m'] + 1e-7
    delta = (1500 - 5) / 2
    report = dict(checks_passed=checks, q1=q1,
                centerline=dict(midpoint_m=752.5, half_length_m=delta,
                                b_for_45_deg_m=delta, b_max_receiver_m=math.sqrt(1000**2 - delta**2),
                                tau_max_deg=math.degrees(math.acos(delta / 1000))),
                q2=dict(station=[0, 0], bearing_deg=0, epsilon_deg=1,
                        coarse_cover_cells=len(cells), fine_cover_cells=len(fine),
                        candidate_count=len(candidates), safe_candidate_count=len(safe),
                        best_certified_grid_angle_deg=best_angle, tau_selected_deg=tau,
                        kappa_s_per_m=.2, selected_coarse=selected, selected_fine=fine_bound,
                        kappa_sensitivity=sensitivity,
                        dense_sample=dict(max_distance_m=sampled_max_distance,
                                            min_angle_deg=sampled_min_angle, max_surrogate_m=sampled_max_error),
                        scope='Finite candidate grid; sufficient conservative receiver region; linearized ranking surrogate; not a nonlinear error bound or continuous global optimum'),
                implementation_status='Runnable reference implementation for Q1 set classification/MEC and Q2 sufficient receiver certificate',
                simulator_contacted=False)
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
