"""Question 4 robot for mixed omnidirectional and directional jammers.

The simulator must already be in Question 4 practice/formal mode. Example:
    python q4_robot.py --robot-id YOUR_ROBOT_ID

The program uses only the documented HTTP API. Its discovery stage scans a
triangular lattice that extends 1000 m beyond the target disk. A directional
source illuminates a half-disk. Every point lies in a 950 m lattice triangle,
so at least one of its three vertices is in any chosen forward half-plane and
within the guaranteed reception radius. No-signal reports are retained for
joint-state diagnostics; they are not misused as unconditional distance
exclusions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from q3_robot import (
    CLEAR_RADIUS,
    EPS,
    SIGNAL_MAX_RADIUS,
    SIGNAL_MIN_RADIUS,
    TARGET_RADIUS,
    Localizer,
    Question3Robot,
    SimulatorClient,
    add,
    cross,
    distance,
    dot,
    mul,
    sub,
    unit,
)


ROBOT_VERSION = "0.7.6"
DISCOVERY_SPACING = 950.0
REFINEMENT_SPACING = 300.0
# Reserve enough room for three-decimal interface coordinates and polygonal
# outer-disk approximation before claiming a guaranteed <=20 m clear point.
CLEAR_CERTIFICATE_RADIUS = 19.8
OUTER_ROUTE_TRIGGER_RADIUS = TARGET_RADIUS
ROUTE_STEP_SLACK_M = 0.0
ROUTE_TAIL_MAX_POINTS = 6
MAX_SOURCE_COUNT = 16
DF_CUT_MIN_SEPARATION = 80.0
DF_MAX_CUTS = 3
DF_FALLBACK_MEASURES = 6
ADAPTIVE_OUTER_MAX_POINTS = 4
# Extra path length allowed when inserting a Bishop cut onto the discovery tour.
INTERLEAVE_DF_SLACK_M = 400.0
# After the origin listen, the next lattice hop may deviate this far to get
# a shared 90° baseline for every 1-observation source.
RANGE_HOP_SLACK_M = 350.0
# Nearby, already-ranged sources may take a longer on-path detour: we would
# walk to them to clear anyway.
NEAR_INTERLEAVE_SLACK_M = 650.0
# Hunt mode: clear a source while the robot is still in its forward lobe.
HUNT_LOCAL_RADIUS = 950.0
HUNT_MAX_DRAIN_CUTS = 6
# Bishop et al. 2010: two equal-range bearings are most informative near 90°.
BISHOP_MIN_SINE_SQ = 0.50
# Experimental assumption: all sources lie in the central support disk. This
# is deliberately opt-in; the formal-safe baseline still scans all 31 points.
CENTRAL_DISCOVERY_RADIUS = 2000.0
INSIDE_DISCOVERY_RADIUS = TARGET_RADIUS

Point = tuple[float, float]


class DirectionalLocalizer(Localizer):
    """Position outer bound using only logically valid Question 4 evidence."""

    def add_no_signal(self, position: Point) -> None:
        # In Question 4, no_signal can mean either insufficient field strength
        # or that the receiver is behind a directional transmitter. It cannot
        # safely remove a 1000 m disk from the position feasible set.
        self.no_signal_positions.append(position)

    def feasible_components(self) -> list[list[Point]]:
        # Q3's disk-complement rule is invalid here: a directional source can
        # be close but face away. The certified position outer bound therefore
        # uses direction reports only. no_signal remains in the history for a
        # separate joint orientation/radius diagnostic layer.
        return [self._base_feasible_region()]

    @staticmethod
    def _receives(position: Point, kind: str, heading: float, radius: float, station: Point) -> bool:
        if distance(position, station) > radius + EPS:
            return False
        return kind == "omni" or dot(unit(heading), sub(station, position)) >= -EPS

    def joint_hypotheses(self) -> list[tuple[Point, str, float, float]]:
        """Discretized (position,type,heading,radius) branches for probe ranking.

        This bank is deliberately not used by the 19.8 m clearing certificate:
        finite samples cannot prove a continuous position/orientation claim.
        It does, however, make directional no-signal history affect the next
        probe while retaining both distance-loss and back-lobe explanations.
        """
        polygon = self._base_feasible_region()
        if not polygon:
            return []
        positions = list(polygon)
        positions.append((
            sum(p[0] for p in polygon) / len(polygon),
            sum(p[1] for p in polygon) / len(polygon),
        ))
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            pieces = max(1, math.ceil(distance(a, b) / 200.0))
            positions.extend((
                a[0] + (b[0] - a[0]) * k / pieces,
                a[1] + (b[1] - a[1]) * k / pieces,
            ) for k in range(1, pieces))
        positions = list(dict.fromkeys((round(x, 6), round(y, 6)) for x, y in positions))
        if len(positions) > 24:
            positions = [
                positions[round(index * (len(positions) - 1) / 23)]
                for index in range(24)
            ]

        headings = [2.0 * math.pi * k / 24.0 for k in range(24)]
        radii = (1000.0, 1250.0, 1500.0)
        recent_no_signal = self.no_signal_positions[-8:]
        hypotheses: list[tuple[Point, str, float, float]] = []
        for position in positions:
            for radius in radii:
                omni = (position, "omni", 0.0, radius)
                if all(self._receives(*omni, obs.position) for obs in self.observations) and all(
                    not self._receives(*omni, station) for station in recent_no_signal
                ):
                    hypotheses.append(omni)
                for heading in headings:
                    directional = (position, "directional", heading, radius)
                    if all(self._receives(*directional, obs.position) for obs in self.observations) and all(
                        not self._receives(*directional, station) for station in recent_no_signal
                    ):
                        hypotheses.append(directional)
        return hypotheses

    def illumination_heading(self, center: Point | None = None) -> Point:
        """Mean direction from the position estimate toward stations that heard."""
        if center is None:
            center = self.estimate().center
        vx = 0.0
        vy = 0.0
        for observation in self.observations:
            vx += observation.position[0] - center[0]
            vy += observation.position[1] - center[1]
        length = math.hypot(vx, vy)
        if length > EPS:
            return (vx / length, vy / length)
        if not self.observations:
            return (1.0, 0.0)
        # Bearing is station -> source; the illuminating heading is the reverse.
        bearing = self.observations[-1].bearing
        return (-math.cos(bearing), -math.sin(bearing))

    def choose_joint_probe(
        self,
        candidates: list[Point],
        current: Point,
        travel_weight: float = 0.0,
        balance_slack: float | None = None,
        policy: str = "balance",
        information_slack: float = 0.0,
        information_inner_radius: float = 1350.0,
        adaptive_weight: bool = False,
    ) -> Point:
        hypotheses = self.joint_hypotheses()
        if not hypotheses:
            return min(candidates, key=lambda point: distance(current, point))
        ranked = sorted(candidates, key=lambda point: distance(current, point))
        if len(ranked) > 32:
            shortlist = ranked[:16]
            shortlist.extend(
                ranked[round(index * (len(ranked) - 1) / 15)]
                for index in range(16)
            )
            candidates = list(dict.fromkeys(shortlist))

        center = self.estimate().center
        estimate_radius = self.estimate().radius
        prefer_crossing = False
        if adaptive_weight:
            # Opposite of the abandoned-zip heuristic: when the enclosing
            # radius is already small, a nearby collinear probe stalls just
            # outside 19.8 m. Spend travel on a crossing bearing instead.
            if estimate_radius <= 30.0:
                travel_weight = min(travel_weight, 0.25)
                prefer_crossing = True
            elif estimate_radius <= 80.0:
                travel_weight = travel_weight * 0.7
            else:
                travel_weight = travel_weight * 1.1
        scored: list[tuple[Point, float, float, float, float]] = []
        for point in candidates:
            detected = sum(self._receives(*hypothesis, point) for hypothesis in hypotheses)
            total = len(hypotheses)
            balance = abs(2 * detected - total) / total
            travel = distance(current, point)
            detected_fraction = detected / total

            # Bearing-only Fisher information: a new line of bearing is most
            # useful when it crosses existing lines at a large angle. Weight
            # that geometric gain by the joint hypotheses' reception rate,
            # because a no-signal result does not tighten the certified Q4
            # position polygon.
            new_vector = sub(center, point)
            new_range_sq = max(dot(new_vector, new_vector), 25.0)
            angular_gain = 0.0
            for observation in self.observations:
                old_vector = sub(center, observation.position)
                old_range_sq = max(dot(old_vector, old_vector), 25.0)
                sine_sq = cross(new_vector, old_vector) ** 2 / (
                    new_range_sq * old_range_sq
                )
                angular_gain += sine_sq / old_range_sq
            information = detected_fraction * angular_gain / new_range_sq
            scored.append((point, balance, detected_fraction, travel, information))

        use_information = prefer_crossing or policy == "fim" or (
            policy == "adaptive-fim"
            and distance(center, (0.0, 0.0)) <= information_inner_radius + EPS
        )
        if use_information:
            slack = max(information_slack, 0.35) if prefer_crossing else information_slack
            best_information = max(row[4] for row in scored)
            threshold = best_information * max(0.0, 1.0 - slack)
            admissible = [row for row in scored if row[4] + EPS >= threshold]
            return min(admissible, key=lambda row: (row[3], -row[4], row[1]))[0]

        if policy == "lobe":
            # The 19.8 m certificate only shrinks on a new bearing. Split
            # tests that return no_signal do not tighten the Q4 polygon, so
            # prefer stations that remaining (position, heading) branches
            # would still illuminate, then a large crossing angle.
            best_detected = max(row[2] for row in scored)
            if best_detected <= EPS:
                return min(scored, key=lambda row: row[3])[0]
            hear_floor = max(0.18, 0.55 * best_detected)
            admissible = [row for row in scored if row[2] + EPS >= hear_floor]
            best_information = max(row[4] for row in admissible)
            info_floor = best_information * 0.60
            crossed = [row for row in admissible if row[4] + EPS >= info_floor]
            if crossed:
                admissible = crossed
            return min(admissible, key=lambda row: (-row[2], -row[4], row[3]))[0]

        if balance_slack is not None:
            best_balance = min(row[1] for row in scored)
            admissible = [
                row for row in scored
                if row[1] <= best_balance + balance_slack + EPS
            ]
            return min(admissible, key=lambda row: (row[3], row[1], -row[2]))[0]

        def score(row: tuple[Point, float, float, float, float]) -> tuple[float, float, float, float]:
            _point, balance, detected_fraction, travel, _information = row
            utility_cost = balance + travel_weight * travel / SIGNAL_MAX_RADIUS
            return utility_cost, balance, -detected_fraction, travel

        return min(scored, key=score)[0]


def triangular_lattice(spacing: float, limit_radius: float) -> list[Point]:
    """Finite triangular lattice inside a circular scan limit."""
    row_gap = spacing * math.sqrt(3.0) / 2.0
    max_row = math.ceil(limit_radius / row_gap) + 1
    max_col = math.ceil(limit_radius / spacing) + 2
    points: list[Point] = []
    for row in range(-max_row, max_row + 1):
        offset = 0.5 * spacing if row & 1 else 0.0
        y = row * row_gap
        for col in range(-max_col, max_col + 1):
            point = (col * spacing + offset, y)
            if distance(point, (0.0, 0.0)) <= limit_radius + EPS:
                points.append(point)
    return points


def q4_discovery_points(
    radius_cap: float | None = None,
    central_only: bool = False,
    inside_only: bool = False,
) -> list[Point]:
    """Lattice points needed to sample every possible directional half-disk."""
    points = triangular_lattice(DISCOVERY_SPACING, TARGET_RADIUS + SIGNAL_MIN_RADIUS)
    if central_only:
        # The 19 retained vertices are the centre, inner ring and middle ring
        # (radii 0, 950, 1645 and 1900 m). This is not a full-coverage claim;
        # it is valid only under the explicit central-support assumption.
        points = [
            point for point in points
            if distance(point, (0.0, 0.0)) <= CENTRAL_DISCOVERY_RADIUS + EPS
        ]
    if inside_only:
        # Experimental only: keep the original lattice vertices inside the
        # target disk. This intentionally drops the outer guard ring.
        points = [
            point for point in points
            if distance(point, (0.0, 0.0)) <= INSIDE_DISCOVERY_RADIUS + EPS
        ]
    if radius_cap is None:
        return points
    # Only separately verified constructions are supported. Arbitrary
    # inward projection need not preserve directional discovery coverage.
    if radius_cap not in (1800.0, 1840.0, 1950.0):
        raise ValueError("Only experimental 1800 m or verified 1840/1950 m caps are supported")
    return [
        (x * min(1.0, radius_cap / max(math.hypot(x, y), 1.0)),
        y * min(1.0, radius_cap / max(math.hypot(x, y), 1.0)))
        for x, y in points
    ]


def q4_hunt_stations() -> list[Point]:
    """Candidate listen/clear stations for hunt-mode next-best-view.

    The 1950 m lattice remains in the pool so a complete half-disk cover is
    still reachable. Extra rings give the online selector shorter tours than
    visiting every lattice vertex.
    """
    points: list[Point] = [(0.0, 0.0)]
    for radius, count, offset in (
        (700.0, 6, 0.0),
        (1200.0, 8, math.pi / 8.0),
        (1600.0, 10, 0.0),
        (1800.0, 12, math.pi / 12.0),
        (1950.0, 12, 0.0),
        (1950.0, 12, math.pi / 12.0),
    ):
        for index in range(count):
            angle = offset + 2.0 * math.pi * index / count
            points.append((radius * math.cos(angle), radius * math.sin(angle)))
    points.extend(q4_discovery_points(1950.0))
    unique: list[Point] = []
    seen: set[tuple[float, float]] = set()
    for point in points:
        clipped = (round(point[0], 3), round(point[1], 3))
        if clipped in seen:
            continue
        seen.add(clipped)
        unique.append(clipped)
    return unique


_HUNT_COVER_CACHE: list[Point] | None = None


def q4_hunt_cover_points() -> list[Point]:
    """Smallest greedy subset of hunt stations that stabs every half-disk sample."""
    global _HUNT_COVER_CACHE
    if _HUNT_COVER_CACHE is not None:
        return list(_HUNT_COVER_CACHE)
    leftover = remaining_unseen_hypotheses([])
    selected: list[Point] = []
    unused = list(q4_hunt_stations())
    while leftover:
        best_cover = 0
        best_point: Point | None = None
        for point in unused:
            cover = sum(
                1
                for position, heading, radius in leftover
                if DirectionalLocalizer._receives(
                    position, "directional", heading, radius, point
                )
            )
            if cover > best_cover:
                best_cover = cover
                best_point = point
        if best_point is None or best_cover <= 0:
            break
        selected.append(best_point)
        unused.remove(best_point)
        leftover = [
            hypothesis
            for hypothesis in leftover
            if not DirectionalLocalizer._receives(
                hypothesis[0], "directional", hypothesis[1], hypothesis[2], best_point
            )
        ]
    _HUNT_COVER_CACHE = selected
    return list(selected)


def q4_outer_discovery_points() -> list[Point]:
    """1950 m lattice vertices that are not the 13-point inner disk."""
    inner = {
        (round(point[0], 3), round(point[1], 3))
        for point in q4_discovery_points(inside_only=True)
    }
    return [
        point for point in q4_discovery_points(1950.0)
        if (round(point[0], 3), round(point[1], 3)) not in inner
    ]


def remaining_unseen_hypotheses(stations: list[Point]) -> list[tuple[Point, float, float]]:
    """Directional samples still consistent with no_signal at every station.

    The 19.8 m certificate does not use this bank. It only ranks which outer
    lattice vertex can still hear an unseen outward source.
    """
    unique_stations = list(dict.fromkeys(
        (round(station[0], 3), round(station[1], 3)) for station in stations
    ))
    hypotheses: list[tuple[Point, float, float]] = []
    rings = (1200.0, 1400.0, 1550.0, 1650.0, 1700.0, 1740.0, 1770.0, 1790.0, 1800.0)
    n_azimuth = 48
    n_heading = 36
    radius = SIGNAL_MIN_RADIUS
    for radial in rings:
        for index in range(n_azimuth):
            azimuth = 2.0 * math.pi * index / n_azimuth
            position = (radial * math.cos(azimuth), radial * math.sin(azimuth))
            scale = TARGET_RADIUS / max(math.hypot(position[0], position[1]), 1.0)
            if scale < 1.0:
                position = (position[0] * scale, position[1] * scale)
            for step in range(n_heading):
                heading = 2.0 * math.pi * step / n_heading
                if any(
                    DirectionalLocalizer._receives(
                        position, "directional", heading, radius, station
                    )
                    for station in unique_stations
                ):
                    continue
                hypotheses.append((position, heading, radius))
    return hypotheses


def planned_discovery_route(
    points: list[Point],
    start: Point,
    return_to_center: bool = True,
) -> list[Point]:
    """Deterministic nearest-neighbor seed improved by open 2-opt.

    The terminal distance to the arena centre is included in the objective so
    the discovery phase does not strand later localization at the outer edge.
    Only order changes: the direction-safe lattice itself is untouched.
    """
    remaining = list(points)
    route: list[Point] = [start]
    coincident = sorted(
        [point for point in remaining if distance(start, point) <= EPS]
    )
    for point in coincident:
        remaining.remove(point)
        route.append(point)
    fixed_prefix = len(route)
    while remaining:
        point = min(
            remaining,
            key=lambda value: (distance(route[-1], value), value[0], value[1]),
        )
        remaining.remove(point)
        route.append(point)

    def objective(candidate: list[Point]) -> float:
        travel = sum(distance(a, b) for a, b in zip(candidate, candidate[1:]))
        if return_to_center:
            travel += distance(candidate[-1], (0.0, 0.0))
        return travel

    improved = True
    while improved:
        improved = False
        best = objective(route)
        for left in range(fixed_prefix, len(route) - 1):
            for right in range(left + 1, len(route)):
                candidate = route[:left] + route[left:right + 1][::-1] + route[right + 1:]
                candidate_cost = objective(candidate)
                if candidate_cost + EPS < best:
                    route = candidate
                    best = candidate_cost
                    improved = True
    return route[1:]


def q4_refinement_points(center: Point, radius: float, radius_cap: float | None = None) -> list[Point]:
    """Fine lattice covering all possible 1000 m receiver neighborhoods."""
    global_points = triangular_lattice(
        REFINEMENT_SPACING, TARGET_RADIUS + SIGNAL_MIN_RADIUS
    )
    if radius_cap is not None:
        if radius_cap not in (1800.0, 1840.0, 1950.0):
            raise ValueError("Only experimental 1800 m or verified 1840/1950 m caps are supported")
        global_points = list(dict.fromkeys(
            (round(x * min(1.0, radius_cap / max(math.hypot(x, y), 1.0)), 3),
            round(y * min(1.0, radius_cap / max(math.hypot(x, y), 1.0)), 3))
            for x, y in global_points
        ))
    # If the source is anywhere in the current enclosing circle, every point
    # within its guaranteed 1000 m reception disk lies in this expanded circle.
    limit = SIGNAL_MIN_RADIUS + radius + REFINEMENT_SPACING
    return [point for point in global_points if distance(point, center) <= limit]


def q4_global_sweep_points(spacing: float = 300.0, radius: float = TARGET_RADIUS) -> list[Point]:
    """Fixed global sweep lattice; deliberately independent of source estimates."""
    return triangular_lattice(spacing, radius)


def q4_spiral_route(radius: float = TARGET_RADIUS, radial_step: float = 240.0,
                    angular_step: float = math.radians(18.0)) -> list[Point]:
    """Smooth center-out Archimedean sweep; no coverage-point lattice."""
    turns = max(1, math.ceil(radius / radial_step))
    total_angle = turns * 2.0 * math.pi
    count = max(2, math.ceil(total_angle / angular_step))
    route: list[Point] = []
    for index in range(count + 1):
        angle = total_angle * index / count
        radial = radius * index / count
        route.append((round(radial * math.cos(angle), 3), round(radial * math.sin(angle), 3)))
    return route


class Question4Robot(Question3Robot):
    """Mixed-source strategy with orientation-safe discovery and localization."""

    def __init__(
        self,
        client: SimulatorClient,
        max_refinement_measures: int | None = None,
        close_session: bool = True,
        optimize_discovery_route: bool = True,
        optimize_channel_order: bool = True,
        route_trigger_radius: float = OUTER_ROUTE_TRIGGER_RADIUS,
        route_step_slack_m: float = ROUTE_STEP_SLACK_M,
        route_tail_max_points: int = ROUTE_TAIL_MAX_POINTS,
        optimize_joint_refinement: bool = True,
        # Q3's probe selector includes travel time in its tie-breaking score.
        # Keep that idea in Q4's joint-state ranking: information balance stays
        # primary, while a moderate travel penalty avoids long deadhead probes.
        probe_travel_weight: float = 0.5,
        probe_balance_slack: float | None = None,
        probe_policy: str = "balance",
        probe_information_slack: float = 0.0,
        probe_information_inner_radius: float = 1350.0,
        discovery_radius_cap: float | None = None,
        refinement_radius_cap: float | None = None,
        global_discovery_route: bool = False,
        discovery_return_to_center: bool = True,
        adaptive_boundary_refinement: bool = False,
        central_discovery_only: bool = False,
        inside_discovery_only: bool = False,
        global_sweep_only: bool = False,
        spiral_sweep_only: bool = False,
        discovery_only: bool = False,
        phased_discovery: bool = False,
        skip_redundant_scans: bool = False,
        outer_discovery_unseen_only: bool = False,
        rescan_seen_if_wide_angle: bool = False,
        salvage_refinement: bool = False,
        adaptive_probe_weight: bool = False,
        share_refinement_stops: bool = False,
        df_cuts: bool = False,
        df_fallback_measures: int = DF_FALLBACK_MEASURES,
        lobe_aware: bool = True,
        adaptive_outer_discovery: bool = False,
        interleave_df: bool = False,
        hunt_mode: bool = False,
        range_first_hop: bool = False,
        nearest_interleave: bool = False,
    ) -> None:
        # Question3Robot supplies the documented response parser and clear logic.
        super().__init__(client, max_local_measures=0, close_session=close_session)
        self.localizers = {
            channel: DirectionalLocalizer() for channel in range(1, 21)
        }
        self.max_refinement_measures = max_refinement_measures
        self.optimize_discovery_route = optimize_discovery_route
        self.optimize_channel_order = optimize_channel_order
        self.route_trigger_radius = route_trigger_radius
        self.route_step_slack_m = route_step_slack_m
        self.route_tail_max_points = route_tail_max_points
        self.optimize_joint_refinement = optimize_joint_refinement
        self.probe_travel_weight = probe_travel_weight
        self.probe_balance_slack = probe_balance_slack
        self.probe_policy = probe_policy
        self.probe_information_slack = probe_information_slack
        self.probe_information_inner_radius = probe_information_inner_radius
        self.discovery_radius_cap = discovery_radius_cap
        self.refinement_radius_cap = refinement_radius_cap
        self.global_discovery_route = global_discovery_route
        self.discovery_return_to_center = discovery_return_to_center
        self.adaptive_boundary_refinement = adaptive_boundary_refinement
        self.central_discovery_only = central_discovery_only
        self.inside_discovery_only = inside_discovery_only
        self.global_sweep_only = global_sweep_only
        self.spiral_sweep_only = spiral_sweep_only
        self.discovery_only = discovery_only
        self.phased_discovery = phased_discovery
        self.skip_redundant_scans = skip_redundant_scans
        self.outer_discovery_unseen_only = outer_discovery_unseen_only
        self.rescan_seen_if_wide_angle = rescan_seen_if_wide_angle
        self.salvage_refinement = salvage_refinement
        self.adaptive_probe_weight = adaptive_probe_weight
        self.share_refinement_stops = share_refinement_stops
        self.df_cuts = df_cuts
        self.df_fallback_measures = df_fallback_measures
        self.lobe_aware = lobe_aware
        self.adaptive_outer_discovery = adaptive_outer_discovery
        self.interleave_df = interleave_df
        self.hunt_mode = hunt_mode
        self.range_first_hop = range_first_hop
        self.nearest_interleave = nearest_interleave
        self.last_measure_channel: int | None = None
        self._df_last_offset: dict[int, Point] = {}
        self._df_last_miss: set[int] = set()
        self._discovery_stations: list[Point] = []
        self._df_attempts: dict[int, int] = {}

    def _seen_source_cap_reached(self) -> bool:
        return (
            len(self.seen_channels) >= MAX_SOURCE_COUNT
            or len(self.cleared_channels) >= MAX_SOURCE_COUNT
        )

    def _channel_is_useful_at(self, channel: int, point: Point, scan_unseen_only: bool) -> bool:
        if channel not in self.active_channels:
            return False
        seen = channel in self.seen_channels
        if not seen:
            if self._seen_source_cap_reached():
                return False
            return True
        if scan_unseen_only:
            return False
        if not self.skip_redundant_scans:
            return True
        localizer = self.localizers[channel]
        if not localizer.observations:
            return True
        estimate = localizer.estimate()
        if estimate.radius <= CLEAR_CERTIFICATE_RADIUS:
            return False
        if (
            self.outer_discovery_unseen_only
            and distance(point, (0.0, 0.0)) > INSIDE_DISCOVERY_RADIUS + EPS
            and len(localizer.observations) >= 2
        ):
            return False
        if len(localizer.observations) < 2:
            return True
        center = estimate.center
        new_vector = sub(center, point)
        new_range_sq = max(dot(new_vector, new_vector), 25.0)
        best_sine_sq = 0.0
        for observation in localizer.observations:
            old_vector = sub(center, observation.position)
            old_range_sq = max(dot(old_vector, old_vector), 25.0)
            sine_sq = cross(new_vector, old_vector) ** 2 / (new_range_sq * old_range_sq)
            if sine_sq > best_sine_sq:
                best_sine_sq = sine_sq
        return best_sine_sq >= 0.12

    def _channels_for_waypoint(self, point: Point, scan_unseen_only: bool) -> list[int]:
        if self._seen_source_cap_reached():
            pool = [] if scan_unseen_only else list(self.seen_channels & self.active_channels)
        elif scan_unseen_only:
            pool = [channel for channel in self.active_channels if channel not in self.seen_channels]
        else:
            pool = list(self.active_channels)
        useful = [
            channel for channel in pool
            if self._channel_is_useful_at(channel, point, scan_unseen_only)
        ]
        unseen = [channel for channel in useful if channel not in self.seen_channels]
        seen = [channel for channel in useful if channel in self.seen_channels]
        ordered = unseen + seen
        if self.last_measure_channel in ordered:
            ordered.remove(self.last_measure_channel)
            ordered.insert(0, self.last_measure_channel)
        return ordered

    def _scan_unseen_only_at(self, point: Point, scan_unseen_only: bool) -> bool:
        return scan_unseen_only

    def _waypoint_has_work(self, point: Point, scan_unseen_only: bool) -> bool:
        return bool(
            self._channels_for_waypoint(point, self._scan_unseen_only_at(point, scan_unseen_only))
        )

    def _scan_waypoint(self, waypoint: Point, scan_unseen_only: bool = False) -> bool:
        self._discovery_stations.append(waypoint)
        print(f"scanning waypoint ({waypoint[0]:.1f}, {waypoint[1]:.1f})")
        for channel in self._channels_for_waypoint(waypoint, scan_unseen_only):
            response = self._measure(waypoint, channel)
            self._handle_measurement(channel, waypoint, response, SIGNAL_MAX_RADIUS)
            if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
                print("maximum source count cleared; ending discovery safely")
                return True
        self._clear_certified()
        if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
            print("maximum source count cleared; ending discovery safely")
            return True
        return False

    def _run_discovery(
        self,
        points: list[Point],
        scan_unseen_only: bool = False,
        return_to_center: bool = True,
    ) -> bool:
        remaining = list(points)
        planned_tail: list[Point] | None = None
        while remaining:
            remaining = [
                point for point in remaining
                if self._waypoint_has_work(point, scan_unseen_only)
            ]
            if not remaining:
                break
            if planned_tail is not None:
                planned_tail = [point for point in planned_tail if point in remaining]
                if not planned_tail:
                    planned_tail = None
            nearest = min(
                remaining,
                key=lambda point: distance(self.client.position, point),
            )
            use_global_tail = self.global_discovery_route or (
                self.optimize_discovery_route
                and not (self.seen_channels & self.active_channels)
                and len(remaining) <= self.route_tail_max_points
                and all(
                    distance(point, (0.0, 0.0))
                    > self.route_trigger_radius + EPS
                    for point in remaining
                )
            )
            if not use_global_tail:
                planned_tail = None
                waypoint = nearest
            else:
                if planned_tail is None:
                    planned_tail = planned_discovery_route(
                        remaining, self.client.position, return_to_center
                    )
                candidate = planned_tail[0]
                if (
                    self.global_discovery_route
                    or distance(self.client.position, candidate)
                    <= distance(self.client.position, nearest)
                    + self.route_step_slack_m + EPS
                ):
                    waypoint = planned_tail.pop(0)
                else:
                    waypoint = nearest
                    planned_tail = None
            if self.range_first_hop and len(self._discovery_stations) <= 1:
                alt = self._choose_ranging_hop(remaining, nearest)
                if alt is not None:
                    waypoint = alt
                    planned_tail = None
            remaining.remove(waypoint)
            cleared_before = len(self.cleared_channels)
            if self._scan_waypoint(
                waypoint, self._scan_unseen_only_at(waypoint, scan_unseen_only)
            ):
                return True
            interleaved = self._maybe_interleave_df(remaining)
            if interleaved == "done":
                return True
            if interleaved == "cut" or len(self.cleared_channels) != cleared_before:
                planned_tail = None
        return False

    def _one_observation_channels(self) -> list[int]:
        return [
            channel
            for channel in sorted(self.seen_channels & self.active_channels)
            if len(self.localizers[channel].observations) == 1
        ]

    def _parallax_score(self, start: Point, point: Point, channels: list[int]) -> float:
        """sin² between the hop and each origin bearing: 1 is a perfect 90° baseline."""
        travel = sub(point, start)
        travel_sq = dot(travel, travel)
        if travel_sq < DF_CUT_MIN_SEPARATION * DF_CUT_MIN_SEPARATION:
            return 0.0
        score = 0.0
        for channel in channels:
            observation = self.localizers[channel].observations[0]
            if distance(observation.position, start) > 80.0:
                continue
            bearing = unit(observation.bearing)
            sine = cross(travel, bearing)
            score += sine * sine / travel_sq
        return score

    def _choose_ranging_hop(self, remaining: list[Point], nearest: Point) -> Point | None:
        """Reuse the first lattice hop as a shared ranging sidestep."""
        channels = self._one_observation_channels()
        if not channels:
            return None
        current = self.client.position
        nearest_d = distance(current, nearest)
        nearest_score = self._parallax_score(current, nearest, channels)
        best: tuple[float, float, Point] | None = None
        for point in remaining:
            extra = distance(current, point) - nearest_d
            if extra > RANGE_HOP_SLACK_M + EPS:
                continue
            score = self._parallax_score(current, point, channels)
            key = (-score, extra, point)
            if best is None or key < best:
                best = key
        if best is None:
            return None
        score = -best[0]
        if score < nearest_score + 0.20:
            return None
        print(
            f"ranging hop ({best[-1][0]:.1f}, {best[-1][1]:.1f}) "
            f"parallax {score:.2f} vs nearest {nearest_score:.2f}, "
            f"{len(channels)} origin bearings"
        )
        return best[-1]

    def _maybe_interleave_df(self, remaining: list[Point]) -> str | None:
        """Take one on-path Bishop cut if it barely lengthens the lattice tour."""
        if not self.interleave_df or not self.df_cuts or not remaining:
            return None
        pending = self.seen_channels & self.active_channels
        if not pending:
            return None
        self._clear_certified(pending)
        pending &= self.active_channels
        if not pending:
            return None
        current = self.client.position
        next_point = min(remaining, key=lambda point: distance(current, point))
        hop = distance(current, next_point)
        used = {
            (round(obs.position[0], 3), round(obs.position[1], 3))
            for state in self.localizers.values()
            for obs in state.observations
        }
        max_cuts = DF_MAX_CUTS if self.max_refinement_measures is None else min(
            DF_MAX_CUTS, self.max_refinement_measures
        )
        best: tuple | None = None
        for channel in pending:
            if self._df_attempts.get(channel, 0) >= max_cuts:
                continue
            if not self.localizers[channel].observations:
                continue
            estimate = self.localizers[channel].estimate()
            if estimate.radius <= CLEAR_CERTIFICATE_RADIUS:
                continue
            point = self._choose_df_cut(channel, current, used)
            if point is None:
                continue
            extra = distance(current, point) + distance(point, next_point) - hop
            slack = INTERLEAVE_DF_SLACK_M
            if (
                self.nearest_interleave
                and estimate.radius <= 250.0
                and distance(current, estimate.center) <= 900.0
            ):
                slack = NEAR_INTERLEAVE_SLACK_M
            if extra > slack + EPS:
                continue
            if (
                distance(current, point) > hop + 150.0
                and slack <= INTERLEAVE_DF_SLACK_M + EPS
            ):
                continue
            if self.nearest_interleave:
                candidate = (
                    distance(current, estimate.center),
                    extra,
                    channel,
                    point,
                )
            else:
                candidate = (extra, channel, point)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        extra = best[-3] if self.nearest_interleave else best[0]
        channel = best[-2]
        point = best[-1]
        center = self.localizers[channel].estimate().center
        print(
            f"interleaved AOA cut channel {channel} at ({point[0]:.1f}, {point[1]:.1f}), "
            f"extra {extra:.0f} m, est {distance(current, center):.0f} m"
        )
        used.add((point[0], point[1]))
        response = self._measure(point, channel)
        outcome = self._handle_measurement(
            channel, point, response, SIGNAL_MAX_RADIUS
        )
        self._df_last_offset[channel] = sub(point, center)
        if outcome == "no_signal":
            self._df_last_miss.add(channel)
        else:
            self._df_last_miss.discard(channel)
        self._df_attempts[channel] = self._df_attempts.get(channel, 0) + 1
        if self.nearest_interleave and self.share_refinement_stops:
            for other in sorted(pending):
                if (
                    other == channel
                    or other not in self.active_channels
                    or self._df_attempts.get(other, 0) >= max_cuts
                    or not self._df_point_useful(other, point)
                ):
                    continue
                other_center = self.localizers[other].estimate().center
                other_response = self._measure(point, other)
                other_outcome = self._handle_measurement(
                    other, point, other_response, SIGNAL_MAX_RADIUS
                )
                self._df_last_offset[other] = sub(point, other_center)
                if other_outcome == "no_signal":
                    self._df_last_miss.add(other)
                else:
                    self._df_last_miss.discard(other)
                self._df_attempts[other] = self._df_attempts.get(other, 0) + 1
        self._clear_certified(pending)
        if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
            return "done"
        return "cut"

    def _run_adaptive_outer_discovery(self) -> bool:
        """Add a short 2-opt cover of remaining unseen outward hypotheses."""
        used = {
            (round(station[0], 3), round(station[1], 3))
            for station in self._discovery_stations
        }
        candidates = [
            point for point in q4_outer_discovery_points()
            if (round(point[0], 3), round(point[1], 3)) not in used
        ]
        remaining = remaining_unseen_hypotheses(self._discovery_stations)
        selected: list[Point] = []
        leftover = remaining
        while leftover and candidates:
            best_cover = 0
            best_point: Point | None = None
            for point in candidates:
                cover = sum(
                    1
                    for position, heading, radius in leftover
                    if DirectionalLocalizer._receives(
                        position, "directional", heading, radius, point
                    )
                )
                if cover > best_cover:
                    best_cover = cover
                    best_point = point
            if best_cover <= 0 or best_point is None:
                break
            selected.append(best_point)
            candidates.remove(best_point)
            leftover = [
                hypothesis
                for hypothesis in leftover
                if not DirectionalLocalizer._receives(
                    hypothesis[0], "directional", hypothesis[1], hypothesis[2], best_point
                )
            ]
            if len(selected) >= ADAPTIVE_OUTER_MAX_POINTS:
                break
        print(
            f"adaptive outer cover: {len(remaining)} hypotheses after the inner tour, "
            f"adding {len(selected)} of {len(q4_outer_discovery_points())} outer vertices"
        )
        if not selected:
            return False
        return self._run_discovery(
            selected, scan_unseen_only=True, return_to_center=True
        )

    def _measure(self, point: Point, channel: int) -> dict:
        response = self.client.measure(point, channel)
        self.last_measure_channel = channel
        return response

    def _scan_channels(self) -> list[int]:
        """Start with the current receiver channel when it is still active."""
        channels = sorted(self.active_channels)
        if (
            not self.optimize_channel_order
            or self.last_measure_channel not in self.active_channels
        ):
            return channels
        return [self.last_measure_channel] + [
            channel for channel in channels if channel != self.last_measure_channel
        ]

    def _clear_certified(self, channels: set[int] | None = None) -> int:
        """Clear all channels whose outer feasible region fits in 19.8 m."""
        pending = set(self.seen_channels & self.active_channels)
        if channels is not None:
            pending &= channels
        cleared = 0
        while pending:
            estimates = {channel: self.localizers[channel].estimate() for channel in pending}
            ready = {
                channel: circle
                for channel, circle in estimates.items()
                if circle.radius <= CLEAR_CERTIFICATE_RADIUS
            }
            if not ready:
                break
            channel = min(
                ready,
                key=lambda value: (
                    distance(self.client.position, ready[value].center),
                    value,
                ),
            )
            pending.remove(channel)
            if self._clear(channel, ready[channel].center):
                cleared += 1
        return cleared

    def _refinement_cap(self, estimate) -> float | None:
        # Widen only for a detected, unresolved source whose certified region
        # may reach the outer 150 m strip. This uses observations, not truth.
        if self.adaptive_boundary_refinement:
            return 1950.0 if distance(estimate.center, (0.0, 0.0)) + estimate.radius >= 1650.0 else 1840.0
        return self.refinement_radius_cap

    @staticmethod
    def _normalize(vector: Point) -> Point:
        length = math.hypot(vector[0], vector[1])
        if length <= EPS:
            return (1.0, 0.0)
        return (vector[0] / length, vector[1] / length)

    def _clip_probe(self, point: Point, estimate=None) -> Point:
        cap = self.refinement_radius_cap
        if self.inside_discovery_only:
            limit = INSIDE_DISCOVERY_RADIUS if cap is None else min(cap, INSIDE_DISCOVERY_RADIUS)
            if (
                self.df_cuts
                and estimate is not None
                and distance(estimate.center, (0.0, 0.0)) + estimate.radius >= 1650.0
            ):
                limit = 1950.0
        else:
            limit = cap
        if limit is None:
            return (round(point[0], 3), round(point[1], 3))
        radius = math.hypot(point[0], point[1])
        if radius <= limit + EPS:
            return (round(point[0], 3), round(point[1], 3))
        scale = limit / max(radius, 1.0)
        return (round(point[0] * scale, 3), round(point[1] * scale, 3))

    def _point_is_used(self, point: Point, used: set[tuple[float, float]]) -> bool:
        for known in used:
            if distance(point, known) < DF_CUT_MIN_SEPARATION:
                return True
        return False

    def _df_cut_candidates(self, channel: int) -> list[Point]:
        """Bishop 90-degree AOA stations, biased into the heard forward lobe."""
        localizer = self.localizers[channel]
        estimate = localizer.estimate()
        center = estimate.center
        standoff = min(800.0, max(220.0, SIGNAL_MIN_RADIUS - estimate.radius - 40.0))
        axes: list[Point] = []
        points: list[Point] = []
        for observation in localizer.observations[-3:]:
            line = sub(center, observation.position)
            if math.hypot(line[0], line[1]) <= 25.0:
                line = unit(observation.bearing)
            heading = self._normalize(line)
            axes.append((-heading[1], heading[0]))
        if not axes:
            axes = [(1.0, 0.0), (0.0, 1.0)]

        for axis in axes:
            for sign in (1.0, -1.0):
                points.append(add(center, mul(sign * standoff, axis)))
                points.append(add(center, mul(sign * min(standoff, 450.0), axis)))
            for angle in (math.pi / 6.0, -math.pi / 6.0):
                cosine, sine = math.cos(angle), math.sin(angle)
                rotated = (
                    axis[0] * cosine - axis[1] * sine,
                    axis[0] * sine + axis[1] * cosine,
                )
                points.append(add(center, mul(standoff, rotated)))
                points.append(add(center, mul(-standoff, rotated)))

        if self.lobe_aware:
            # If the enclosing circle sits behind a directional source, 90° cuts
            # around that centre land in the back lobe. Shift the origin toward
            # stations that already heard, then keep only the forward equator.
            lobe = localizer.illumination_heading(center)
            step = min(400.0, max(0.8 * estimate.radius, 120.0))
            proxy = add(center, mul(step, lobe))
            for origin in (center, proxy):
                for angle in (math.pi / 2.0, -math.pi / 2.0, 1.3, -1.3, 1.05, -1.05):
                    cosine, sine = math.cos(angle), math.sin(angle)
                    rotated = (
                        lobe[0] * cosine - lobe[1] * sine,
                        lobe[0] * sine + lobe[1] * cosine,
                    )
                    if dot(lobe, rotated) < -0.05:
                        continue
                    points.append(add(origin, mul(standoff, rotated)))
                    points.append(add(origin, mul(min(standoff, 450.0), rotated)))

        unique: list[Point] = []
        seen: set[tuple[float, float]] = set()
        for point in points:
            clipped = self._clip_probe(point, estimate)
            key = (clipped[0], clipped[1])
            if key in seen:
                continue
            seen.add(key)
            unique.append(clipped)
        return unique

    def _df_point_useful(self, channel: int, point: Point) -> bool:
        localizer = self.localizers[channel]
        if not localizer.observations:
            return False
        estimate = localizer.estimate()
        if estimate.radius <= CLEAR_CERTIFICATE_RADIUS:
            return False
        if any(distance(point, obs.position) <= 5.0 for obs in localizer.observations):
            return False
        separation = distance(point, estimate.center)
        if separation < 80.0 or separation > SIGNAL_MAX_RADIUS:
            return False
        new_vector = sub(estimate.center, point)
        new_range_sq = max(dot(new_vector, new_vector), 25.0)
        best_sine_sq = 0.0
        for observation in localizer.observations:
            old_vector = sub(estimate.center, observation.position)
            old_range_sq = max(dot(old_vector, old_vector), 25.0)
            sine_sq = cross(new_vector, old_vector) ** 2 / (new_range_sq * old_range_sq)
            if sine_sq > best_sine_sq:
                best_sine_sq = sine_sq
        return best_sine_sq >= 0.25

    def _df_cut_cost(
        self,
        channel: int,
        point: Point,
        current: Point,
        hypotheses: list[tuple[Point, str, float, float]] | None = None,
    ) -> tuple[float, float, float] | None:
        localizer = self.localizers[channel]
        estimate = localizer.estimate()
        center = estimate.center
        new_vector = sub(center, point)
        new_range = math.hypot(new_vector[0], new_vector[1])
        if new_range < 40.0:
            return None
        new_range_sq = max(new_range * new_range, 25.0)
        best_sine_sq = 0.0
        for observation in localizer.observations:
            old_vector = sub(center, observation.position)
            old_range_sq = max(dot(old_vector, old_vector), 25.0)
            sine_sq = cross(new_vector, old_vector) ** 2 / (new_range_sq * old_range_sq)
            if sine_sq > best_sine_sq:
                best_sine_sq = sine_sq
        if channel in self._df_last_miss:
            last_offset = self._df_last_offset.get(channel)
            if last_offset is not None and dot(sub(point, center), last_offset) > EPS:
                return None
        guaranteed = distance(point, center) + estimate.radius <= SIGNAL_MIN_RADIUS + EPS
        travel_s = distance(current, point) / 5.0 + 6.0
        angle_penalty = 0.0 if best_sine_sq >= BISHOP_MIN_SINE_SQ else 50.0 * (
            BISHOP_MIN_SINE_SQ - best_sine_sq
        )
        receive_penalty = 0.0 if guaranteed else 20.0
        if self.lobe_aware and hypotheses:
            hear_frac = sum(
                DirectionalLocalizer._receives(*hypothesis, point)
                for hypothesis in hypotheses
            ) / len(hypotheses)
            directional = [item for item in hypotheses if item[1] == "directional"]
            if directional and hear_frac < 0.12:
                return None
            receive_penalty += 45.0 * (1.0 - hear_frac)
        return travel_s + angle_penalty + receive_penalty, -best_sine_sq, travel_s

    def _choose_df_cut(
        self,
        channel: int,
        current: Point,
        used: set[tuple[float, float]],
    ) -> Point | None:
        hypotheses = (
            self.localizers[channel].joint_hypotheses() if self.lobe_aware else []
        )
        ranked: list[tuple[float, float, float, Point]] = []
        for point in self._df_cut_candidates(channel):
            if self._point_is_used(point, used):
                continue
            cost = self._df_cut_cost(channel, point, current, hypotheses)
            if cost is None:
                continue
            ranked.append((*cost, point))
        if not ranked:
            return None
        return min(ranked)[-1]

    def refine_channels_df(self, channels: set[int]) -> set[int]:
        """Localize unresolved sources with 2-3 large-angle AOA cuts."""
        pending = set(channels & self.active_channels)
        attempts = {channel: self._df_attempts.get(channel, 0) for channel in pending}
        used = {
            (round(obs.position[0], 3), round(obs.position[1], 3))
            for state in self.localizers.values()
            for obs in state.observations
        }
        max_cuts = DF_MAX_CUTS if self.max_refinement_measures is None else min(
            DF_MAX_CUTS, self.max_refinement_measures
        )
        while pending:
            self._clear_certified(pending)
            pending &= self.active_channels
            if not pending:
                break
            choices: dict[int, Point] = {}
            for channel in pending:
                if attempts[channel] >= max_cuts:
                    continue
                point = self._choose_df_cut(channel, self.client.position, used)
                if point is not None:
                    choices[channel] = point
            if not choices:
                break
            channel = min(
                choices,
                key=lambda value: (
                    (self._df_cut_cost(value, choices[value], self.client.position) or (1e9, 0.0, 0.0))[0],
                    value,
                ),
            )
            point = choices[channel]
            center = self.localizers[channel].estimate().center
            used.add((point[0], point[1]))
            response = self._measure(point, channel)
            outcome = self._handle_measurement(
                channel, point, response, SIGNAL_MAX_RADIUS
            )
            self._df_last_offset[channel] = sub(point, center)
            if outcome == "no_signal":
                self._df_last_miss.add(channel)
            else:
                self._df_last_miss.discard(channel)
            attempts[channel] += 1
            self._df_attempts[channel] = attempts[channel]
            if self.share_refinement_stops:
                for other in sorted(pending):
                    if (
                        other == channel
                        or other not in self.active_channels
                        or attempts[other] >= max_cuts
                        or not self._df_point_useful(other, point)
                    ):
                        continue
                    other_center = self.localizers[other].estimate().center
                    other_response = self._measure(point, other)
                    other_outcome = self._handle_measurement(
                        other, point, other_response, SIGNAL_MAX_RADIUS
                    )
                    self._df_last_offset[other] = sub(point, other_center)
                    if other_outcome == "no_signal":
                        self._df_last_miss.add(other)
                    else:
                        self._df_last_miss.discard(other)
                    attempts[other] += 1
                    self._df_attempts[other] = attempts[other]
        self._clear_certified(pending)
        return pending & self.active_channels


    def refine_channel(self, channel: int) -> bool:
        """Add fine-grid observations; no-signal responses never delete area."""
        localizer = self.localizers[channel]
        estimate = localizer.estimate()
        refinement_cap = self._refinement_cap(estimate)
        candidates = q4_refinement_points(estimate.center, estimate.radius, refinement_cap)
        if self.inside_discovery_only and refinement_cap is not None:
            # Keep every physical probe inside the target circle. The route
            # between two valid points is also inside because the circle is
            # convex, so this is a hard guard against future probe changes.
            candidates = [
                point for point in candidates
                if distance(point, (0.0, 0.0)) <= refinement_cap + EPS
            ]

        # Avoid exact remeasurement of discovery sites: the environmental bias
        # at a fixed point is constant, so repetition adds no information.
        measured = {
            (round(obs.position[0], 3), round(obs.position[1], 3))
            for state in self.localizers.values()
            for obs in state.observations
        }
        remaining = [
            point
            for point in candidates
            if (round(point[0], 3), round(point[1], 3)) not in measured
        ]
        attempts = 0
        cost_aware = True
        while remaining and (
            self.max_refinement_measures is None
            or attempts < self.max_refinement_measures
        ):
            if self._clear_certified({channel}):
                return True
            balance_slack = self.probe_balance_slack if cost_aware else None
            point = localizer.choose_joint_probe(
                remaining,
                self.client.position,
                self.probe_travel_weight,
                balance_slack,
                self.probe_policy,
                self.probe_information_slack,
                self.probe_information_inner_radius,
                self.adaptive_probe_weight,
            )
            remaining.remove(point)
            response = self._measure(point, channel)
            outcome = self._handle_measurement(
                channel, point, response, SIGNAL_MAX_RADIUS
            )
            if outcome == "no_signal":
                cost_aware = False
            attempts += 1
            if channel not in self.active_channels:
                return True
        self._clear_certified({channel})
        if remaining and channel in self.active_channels:
            print(
                f"channel {channel}: refinement limit reached with "
                f"{len(remaining)} candidates unvisited; status remains unresolved"
            )
        return channel not in self.active_channels

    def refine_channels_joint(self, channels: set[int]) -> set[int]:
        """Route refinement probes without revisiting a physical location.

        The old implementation kept one candidate set per channel, so two
        channels could select the same lattice point and the robot would
        repeatedly cross the same area. A shared visited set removes those
        duplicates while preserving channel-specific evidence.
        """
        remaining_by_channel: dict[int, list[Point]] = {}
        attempts = {channel: 0 for channel in channels}
        cost_aware_disabled: set[int] = set()
        visited = {
            (round(obs.position[0], 3), round(obs.position[1], 3))
            for state in self.localizers.values()
            for obs in state.observations
        }
        for channel in channels:
            localizer = self.localizers[channel]
            estimate = localizer.estimate()
            refinement_cap = self._refinement_cap(estimate)
            measured = {
                (round(obs.position[0], 3), round(obs.position[1], 3))
                for obs in localizer.observations
            }
            remaining_by_channel[channel] = [
                point
                for point in q4_refinement_points(estimate.center, estimate.radius, refinement_cap)
                if (round(point[0], 3), round(point[1], 3)) not in visited
            ]
            if self.inside_discovery_only and refinement_cap is not None:
                remaining_by_channel[channel] = [
                    point for point in remaining_by_channel[channel]
                    if distance(point, (0.0, 0.0)) <= refinement_cap + EPS
                ]
            extras = []
            if self.lobe_aware:
                for point in self._df_cut_candidates(channel):
                    key = (round(point[0], 3), round(point[1], 3))
                    if key in visited:
                        continue
                    if (
                        self.inside_discovery_only
                        and refinement_cap is not None
                        and distance(point, (0.0, 0.0)) > refinement_cap + EPS
                    ):
                        continue
                    extras.append(point)
                remaining_by_channel[channel].extend(extras)

        pending = set(channels & self.active_channels)
        while pending:
            self._clear_certified(pending)
            pending &= self.active_channels
            if not pending:
                break
            choices: dict[int, Point] = {}
            for channel in pending:
                candidates = remaining_by_channel[channel]
                if not candidates or (
                    self.max_refinement_measures is not None
                    and attempts[channel] >= self.max_refinement_measures
                ):
                    continue
                balance_slack = self.probe_balance_slack
                if channel in cost_aware_disabled:
                    balance_slack = None
                choices[channel] = self.localizers[channel].choose_joint_probe(
                    candidates,
                    self.client.position,
                    self.probe_travel_weight,
                    balance_slack,
                    self.probe_policy,
                    self.probe_information_slack,
                    self.probe_information_inner_radius,
                    self.adaptive_probe_weight,
                )
            if not choices:
                break

            def stop_cost(value: int) -> tuple[float, int]:
                point = choices[value]
                travel = distance(self.client.position, point)
                if not self.share_refinement_stops:
                    return (travel, value)
                key = (round(point[0], 3), round(point[1], 3))
                shared = 1
                for other, other_points in remaining_by_channel.items():
                    if other == value or other not in pending:
                        continue
                    if any((round(item[0], 3), round(item[1], 3)) == key for item in other_points):
                        shared += 1
                return (travel / shared, value)

            channel = min(choices, key=stop_cost)
            point = choices[channel]
            remaining_by_channel[channel].remove(point)
            visited.add((round(point[0], 3), round(point[1], 3)))
            response = self._measure(point, channel)
            outcome = self._handle_measurement(
                channel, point, response, SIGNAL_MAX_RADIUS
            )
            if outcome == "no_signal":
                cost_aware_disabled.add(channel)
            attempts[channel] += 1
            if self.share_refinement_stops:
                point_key = (round(point[0], 3), round(point[1], 3))
                for other in sorted(pending):
                    if (
                        other == channel
                        or other not in self.active_channels
                        or (
                            self.max_refinement_measures is not None
                            and attempts[other] >= self.max_refinement_measures
                        )
                    ):
                        continue
                    match = next(
                        (
                            item for item in remaining_by_channel[other]
                            if (round(item[0], 3), round(item[1], 3)) == point_key
                        ),
                        None,
                    )
                    if match is None:
                        continue
                    remaining_by_channel[other].remove(match)
                    other_response = self._measure(point, other)
                    other_outcome = self._handle_measurement(
                        other, point, other_response, SIGNAL_MAX_RADIUS
                    )
                    if other_outcome == "no_signal":
                        cost_aware_disabled.add(other)
                    attempts[other] += 1

        self._clear_certified(pending)
        return pending & self.active_channels

    def global_sweep(self, channels: set[int]) -> set[int]:
        """Run one shared fixed route instead of source-specific localization points."""
        remaining = q4_global_sweep_points()
        planned = planned_discovery_route(remaining, self.client.position)
        for point in planned:
            active = sorted(channels & self.active_channels)
            if not active:
                break
            for channel in self._scan_channels():
                if channel not in channels or channel not in self.active_channels:
                    continue
                response = self._measure(point, channel)
                self._handle_measurement(channel, point, response, SIGNAL_MAX_RADIUS)
            self._clear_certified(channels)
        return channels & self.active_channels

    def spiral_sweep(self, channels: set[int]) -> set[int]:
        """Measure every active channel along one smooth center-out trajectory."""
        for point in q4_spiral_route():
            if not (channels & self.active_channels):
                break
            for channel in self._scan_channels():
                if channel not in channels or channel not in self.active_channels:
                    continue
                response = self._measure(point, channel)
                self._handle_measurement(channel, point, response, SIGNAL_MAX_RADIUS)
            self._clear_certified(channels)
        return channels & self.active_channels

    def _hunt_pending(self) -> set[int]:
        return set(self.seen_channels & self.active_channels)

    def _hunt_silent(self) -> list[int]:
        if self._seen_source_cap_reached():
            return []
        return [
            channel for channel in self.active_channels
            if channel not in self.seen_channels
        ]

    def _hunt_heard_here(self) -> set[int]:
        current = self.client.position
        return {
            channel
            for channel in self._hunt_pending()
            if any(
                distance(obs.position, current) <= 80.0
                for obs in self.localizers[channel].observations
            )
        }

    def _hunt_cover_points(self) -> list[Point]:
        return q4_hunt_cover_points()

    def _forced_sidestep_point(self, channel: int) -> Point | None:
        """Place the next AOA station beside a hearing site, not on the same ring."""
        localizer = self.localizers[channel]
        if not localizer.observations:
            return None
        current = self.client.position
        observation = min(
            localizer.observations,
            key=lambda item: distance(item.position, current),
        )
        bearing = unit(observation.bearing)
        perpendicular = (-bearing[1], bearing[0])
        used = {
            (round(obs.position[0], 3), round(obs.position[1], 3))
            for obs in localizer.observations
        }
        ranked: list[tuple[float, Point]] = []
        for sign in (1.0, -1.0):
            for baseline in (420.0, 560.0, 700.0):
                raw = add(
                    add(observation.position, mul(sign * baseline, perpendicular)),
                    mul(90.0, bearing),
                )
                point = self._clip_probe(raw, localizer.estimate())
                key = (round(point[0], 3), round(point[1], 3))
                if key in used or distance(point, observation.position) < DF_CUT_MIN_SEPARATION:
                    continue
                ranked.append((distance(current, point), point))
        if not ranked:
            return None
        return min(ranked)[-1]

    def _hunt_drain_local(self) -> bool:
        """Clear sources heard at the current stop before walking farther."""
        for _ in range(HUNT_MAX_DRAIN_CUTS):
            if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
                return True
            pending = self._hunt_heard_here()
            if not pending:
                self._clear_certified()
                return len(self.cleared_channels) >= MAX_SOURCE_COUNT
            self._clear_certified(pending)
            pending = {channel for channel in pending if channel in self.active_channels}
            if not pending:
                continue
            current = self.client.position
            max_cuts = min(2, DF_MAX_CUTS if self.max_refinement_measures is None else self.max_refinement_measures)
            ranked: list[tuple[float, int, Point]] = []
            for channel in pending:
                if self._df_attempts.get(channel, 0) >= max_cuts:
                    continue
                point = self._forced_sidestep_point(channel)
                if point is None or distance(current, point) > HUNT_LOCAL_RADIUS + EPS:
                    continue
                ranked.append((distance(current, point), channel, point))
            if not ranked:
                break
            _, channel, point = min(ranked)
            center = self.localizers[channel].estimate().center
            print(
                f"hunt sidestep channel {channel} at ({point[0]:.1f}, {point[1]:.1f})"
            )
            response = self._measure(point, channel)
            outcome = self._handle_measurement(channel, point, response, SIGNAL_MAX_RADIUS)
            self._df_last_offset[channel] = sub(point, center)
            if outcome == "no_signal":
                self._df_last_miss.add(channel)
            else:
                self._df_last_miss.discard(channel)
            self._df_attempts[channel] = self._df_attempts.get(channel, 0) + 1
            self._clear_certified({channel})
        return len(self.cleared_channels) >= MAX_SOURCE_COUNT

    def _run_hunt(self) -> bool:
        """Walk a short half-disk cover and clear a source as soon as it is heard."""
        covering = planned_discovery_route(
            self._hunt_cover_points(), (0.0, 0.0), return_to_center=False
        )
        print(
            f"hunt covering tour: {len(covering)} stations, "
            "clear-as-you-go with range-free AOA sidesteps"
        )
        leftover = remaining_unseen_hypotheses([])

        def reduce_leftover(station: Point) -> None:
            nonlocal leftover
            leftover = [
                hypothesis
                for hypothesis in leftover
                if not DirectionalLocalizer._receives(
                    hypothesis[0], "directional", hypothesis[1], hypothesis[2], station
                )
            ]

        if self._scan_waypoint((0.0, 0.0), scan_unseen_only=False):
            return True
        reduce_leftover((0.0, 0.0))
        if self._hunt_drain_local():
            return True
        remaining = list(covering)
        while remaining:
            if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
                return True
            if self._hunt_drain_local():
                return True
            if self._seen_source_cap_reached() or not self._hunt_silent():
                return False
            used = {
                (round(station[0], 3), round(station[1], 3))
                for station in self._discovery_stations
            }
            remaining = [
                point for point in remaining
                if (round(point[0], 3), round(point[1], 3)) not in used
                and any(
                    DirectionalLocalizer._receives(
                        hypothesis[0], "directional", hypothesis[1], hypothesis[2], point
                    )
                    for hypothesis in leftover
                )
            ]
            if not remaining:
                print(f"hunt covering complete, {len(leftover)} hypotheses left")
                break
            waypoint = min(remaining, key=lambda point: distance(self.client.position, point))
            remaining.remove(waypoint)
            print(
                f"hunt listen ({waypoint[0]:.1f}, {waypoint[1]:.1f}), "
                f"silent {len(self._hunt_silent())}, leftover {len(leftover)}"
            )
            if self._scan_waypoint(waypoint, scan_unseen_only=True):
                return True
            reduce_leftover(waypoint)
        return self._hunt_drain_local()

    def _run_hunt(self) -> bool:
        """Walk a short half-disk cover and clear a source as soon as it is heard."""
        covering = planned_discovery_route(
            self._hunt_cover_points(), (0.0, 0.0), return_to_center=False
        )
        print(
            f"hunt covering tour: {len(covering)} stations, "
            "clear-as-you-go with range-free AOA sidesteps"
        )
        if self._scan_waypoint((0.0, 0.0), scan_unseen_only=False):
            return True
        if self._hunt_drain_local():
            return True
        remaining = list(covering)
        while remaining:
            if len(self.cleared_channels) >= MAX_SOURCE_COUNT:
                return True
            if self._hunt_drain_local():
                return True
            if self._seen_source_cap_reached() or not self._hunt_silent():
                return False
            remaining = [
                point for point in remaining
                if (round(point[0], 3), round(point[1], 3))
                not in {
                    (round(station[0], 3), round(station[1], 3))
                    for station in self._discovery_stations
                }
            ]
            if not remaining:
                break
            waypoint = min(remaining, key=lambda point: distance(self.client.position, point))
            remaining.remove(waypoint)
            print(
                f"hunt listen ({waypoint[0]:.1f}, {waypoint[1]:.1f}), "
                f"silent {len(self._hunt_silent())}"
            )
            if self._scan_waypoint(waypoint, scan_unseen_only=True):
                return True
        return self._hunt_drain_local()

    def run(self) -> bool:
        entry = self.client.enter()
        print(
            "entered simulator; remaining real time: "
            f"{entry.get('remaining_real_duration_s', 'unknown')} s"
        )
        try:
            if self.hunt_mode:
                if self._run_hunt():
                    return True
            elif self.phased_discovery:
                compact = q4_discovery_points(self.discovery_radius_cap or 1950.0)
                inner = [
                    point for point in compact
                    if distance(point, (0.0, 0.0)) <= INSIDE_DISCOVERY_RADIUS + EPS
                ]
                outer = [
                    point for point in compact
                    if distance(point, (0.0, 0.0)) > INSIDE_DISCOVERY_RADIUS + EPS
                ]
                print(
                    f"phased discovery lattice: {len(inner)} inner + {len(outer)} outer "
                    f"points, spacing {DISCOVERY_SPACING:.0f} m"
                )
                if self._run_discovery(inner, scan_unseen_only=False, return_to_center=False):
                    return True
                if self._seen_source_cap_reached():
                    print(
                        f"already found {len(self.seen_channels)} sources; "
                        "skipping outer discovery ring"
                    )
                else:
                    if self._run_discovery(
                        outer, scan_unseen_only=True, return_to_center=True
                    ):
                        return True
            else:
                remaining = [] if self.spiral_sweep_only else q4_discovery_points(
                    self.discovery_radius_cap,
                    central_only=self.central_discovery_only,
                    inside_only=self.inside_discovery_only,
                )
                print(
                    f"direction-safe discovery lattice: {len(remaining)} points, "
                    f"spacing {DISCOVERY_SPACING:.0f} m"
                )
                if remaining and self._run_discovery(
                    remaining,
                    scan_unseen_only=False,
                    return_to_center=self.discovery_return_to_center,
                ):
                    return True
                if (
                    self.adaptive_outer_discovery
                    and not self._seen_source_cap_reached()
                    and not self.spiral_sweep_only
                ):
                    if self._run_adaptive_outer_discovery():
                        return True

            # Clear all certified targets that were deliberately postponed.
            self._clear_certified()
            unresolved = (set(self.active_channels) if self.spiral_sweep_only
                        else set(self.seen_channels & self.active_channels))
            if self.discovery_only:
                unresolved = set()
            elif self.spiral_sweep_only:
                self.spiral_sweep(unresolved)
            elif self.global_sweep_only:
                self.global_sweep(unresolved)
            elif self.df_cuts:
                leftover = self.refine_channels_df(unresolved)
                leftover = leftover & self.active_channels
                if leftover:
                    saved_budget = self.max_refinement_measures
                    self.max_refinement_measures = self.df_fallback_measures
                    print(
                        f"AOA cuts left {sorted(leftover)} unresolved; "
                        f"falling back to {self.df_fallback_measures} lattice probes"
                    )
                    self.refine_channels_joint(leftover)
                    self.max_refinement_measures = saved_budget
            elif self.optimize_joint_refinement:
                self.refine_channels_joint(unresolved)
                leftover = self.seen_channels & self.active_channels
                if leftover and self.salvage_refinement:
                    saved_weight = self.probe_travel_weight
                    saved_budget = self.max_refinement_measures
                    self.probe_travel_weight = min(saved_weight, 0.5)
                    extra = 12 if saved_budget else None
                    self.max_refinement_measures = extra
                    print(
                        f"salvage refinement for {sorted(leftover)} "
                        f"with travel_weight={self.probe_travel_weight}"
                    )
                    self.refine_channels_joint(leftover)
                    self.probe_travel_weight = saved_weight
                    self.max_refinement_measures = saved_budget
            else:
                while unresolved:
                    estimates = {
                        channel: self.localizers[channel].estimate()
                        for channel in unresolved
                    }
                    channel = min(
                        unresolved,
                        key=lambda value: (
                            distance(self.client.position, estimates[value].center),
                            value,
                        ),
                    )
                    unresolved.remove(channel)
                    self.refine_channel(channel)

            unfinished = self.seen_channels & self.active_channels
            if unfinished:
                print(f"unfinished source channels: {sorted(unfinished)}")
                return False
            print(f"completed: cleared {len(self.cleared_channels)} source channels")
            return True
        finally:
            if self.close_session:
                try:
                    self.client.exit()
                except RuntimeError as exc:
                    print(f"exit request skipped: {exc}", file=sys.stderr)
            else:
                print(
                    "Session remains open; upload the formal-test result before "
                    "ending the test."
                )


def coverage_self_test() -> None:
    """Verify the finite lattice and forward reception on dense target samples."""
    discovery = q4_discovery_points()
    discovery_keys = {(round(x, 6), round(y, 6)) for x, y in discovery}
    route = planned_discovery_route(discovery, (0.0, 0.0))
    route_keys = {(round(x, 6), round(y, 6)) for x, y in route}
    if len(route) != len(discovery) or route_keys != discovery_keys:
        raise AssertionError("Route optimization changed the discovery-point set")
    minimum_detections = 10**9
    checked_sources = 0
    for ix in range(-30, 31):
        for iy in range(-30, 31):
            source = (TARGET_RADIUS * ix / 30.0, TARGET_RADIUS * iy / 30.0)
            if distance(source, (0.0, 0.0)) > TARGET_RADIUS + EPS:
                continue
            checked_sources += 1
            neighbors = [
                point for point in discovery
                if distance(point, source) <= DISCOVERY_SPACING + 1.0e-6
            ]
            if not neighbors:
                raise AssertionError(f"No finite discovery vertex near {source}")
            if any((round(x, 6), round(y, 6)) not in discovery_keys for x, y in neighbors):
                raise AssertionError("Discovery truncation lost a required vertex")
            for degree in range(360):
                heading = math.radians(degree)
                forward = (
                    math.cos(heading), math.sin(heading)
                )
                receivers = [
                    point
                    for point in neighbors
                    if distance(point, source) <= 5.0
                    or (
                        (point[0] - source[0]) * forward[0]
                        + (point[1] - source[1]) * forward[1]
                        >= -EPS
                    )
                ]
                minimum_detections = min(minimum_detections, len(receivers))
    print(
        "finite directional lattice test: "
        f"{len(discovery)} vertices, {checked_sources} source samples, "
        f"minimum forward receivers {minimum_detections}"
    )
    if minimum_detections < 1:
        raise AssertionError("Directional discovery lattice is too sparse")
    source = (0.0, 0.0)
    receiver = (500.0, 0.0)
    forward = DirectionalLocalizer._receives(source, "directional", 0.0, 1000.0, receiver)
    backward = DirectionalLocalizer._receives(source, "directional", math.pi, 1000.0, receiver)
    if not forward or backward:
        raise AssertionError("Opposite directional headings were not distinguished")
    print("joint-state heading test: same position/radius, opposite headings distinguished")
    localizer = DirectionalLocalizer()
    localizer.add_direction((-500.0, 0.0), 0.0)
    heading = localizer.illumination_heading()
    if heading[0] >= -0.5:
        raise AssertionError(f"Illumination heading should face the hearing station, got {heading}")
    print("illumination-heading test: estimate faces the station that obtained a bearing")
    inner = q4_discovery_points(inside_only=True)
    leftover = remaining_unseen_hypotheses(inner)
    if not leftover:
        raise AssertionError("Inner 13-point scan left no outward directional hypotheses")
    source = (TARGET_RADIUS, 0.0)
    heading = 0.0
    if any(
        DirectionalLocalizer._receives(source, "directional", heading, SIGNAL_MIN_RADIUS, station)
        for station in inner
    ):
        raise AssertionError("Boundary-outward source should survive the inner lattice")
    outer = q4_outer_discovery_points()
    hits = [
        point for point in outer
        if DirectionalLocalizer._receives(source, "directional", heading, SIGNAL_MIN_RADIUS, point)
    ]
    if not hits:
        raise AssertionError("1950 m outer lattice missed a boundary-outward source")
    print(
        f"adaptive-outer hypothesis test: {len(leftover)} remaining samples, "
        f"{len(outer)} outer vertices, {len(hits)} cover the eastward rim source"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Question 4 mixed omnidirectional/directional jammer robot"
    )
    parser.add_argument(
        "--robot-id",
        default=os.environ.get("JAMMER_ROBOT_ID"),
        help="Robot ID after logging into the simulator",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:2026",
        help="Simulator HTTP base URL",
    )
    parser.add_argument(
        "--case-code", default=None, help="Optional simulator case code stored in the run summary"
    )
    parser.add_argument(
        "--max-refinement-measures",
        type=int,
        default=12,
        help="Per-channel refinement budget; smaller budgets prevent repeated long sweeps",
    )
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Do not send /exit; required while a formal result needs uploading",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Run geometry checks only"
    )
    parser.add_argument(
        "--strategy",
        choices=("baseline", "perimeter", "central", "inside", "sweep", "spiral", "fast", "balanced", "hunt"),
        default="inside",
        help=("inside: 13-point scan plus Bishop 90-degree AOA cuts; "
            "central: 19-point inner+1900 m ring plus AOA cuts; "
            "balanced: 1950 m coverage plus AOA cuts and a short lattice fallback; "
            "hunt: next-best-view covering with clear-as-you-go AOA; "
            "perimeter: 1950 m discovery and full lattice refinement (full-clear)"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        coverage_self_test()
        return 0
    if not args.robot_id:
        print(
            "--robot-id (or JAMMER_ROBOT_ID) is required for a simulator run.",
            file=sys.stderr,
        )
        return 2

    client = SimulatorClient(args.base_url, args.robot_id)
    started = time.strftime("%Y%m%d-%H%M%S")
    wall_started = time.perf_counter()
    success = False
    print(f"Question 4 robot v{ROBOT_VERSION}")
    try:
        if args.strategy == "balanced":
            max_refinement = 16 if args.max_refinement_measures == 12 else (
                args.max_refinement_measures or None
            )
            travel_weight = 1.0
            discovery_cap = 1950.0
            refinement_cap = 1950.0
        elif args.strategy == "hunt":
            max_refinement = 5 if args.max_refinement_measures == 12 else (
                args.max_refinement_measures or None
            )
            travel_weight = 0.5
            discovery_cap = 1950.0
            refinement_cap = 1950.0
        elif args.strategy == "inside":
            max_refinement = 5 if args.max_refinement_measures == 12 else (
                args.max_refinement_measures or None
            )
            travel_weight = 0.5
            discovery_cap = None
            refinement_cap = 1800.0
        elif args.strategy == "perimeter":
            max_refinement = args.max_refinement_measures or None
            travel_weight = 0.5
            discovery_cap = 1950.0
            refinement_cap = 1950.0
        elif args.strategy == "central":
            max_refinement = 8 if args.max_refinement_measures == 12 else (
                args.max_refinement_measures or None
            )
            travel_weight = 0.5
            discovery_cap = None
            refinement_cap = 1950.0
        elif args.strategy in ("sweep", "spiral"):
            max_refinement = args.max_refinement_measures or None
            travel_weight = 0.5
            discovery_cap = 1800.0
            refinement_cap = None
        else:
            max_refinement = args.max_refinement_measures or None
            travel_weight = 0.5
            discovery_cap = None
            refinement_cap = None
        success = Question4Robot(
            client,
            max_refinement_measures=max_refinement,
            probe_travel_weight=travel_weight,
            close_session=not args.keep_session,
            discovery_radius_cap=discovery_cap,
            refinement_radius_cap=refinement_cap,
            global_discovery_route=args.strategy in (
                "perimeter", "central", "inside", "balanced"
            ),
            central_discovery_only=args.strategy == "central",
            inside_discovery_only=args.strategy == "inside",
            global_sweep_only=args.strategy == "sweep",
            spiral_sweep_only=args.strategy == "spiral",
            discovery_only=args.strategy == "fast",
            phased_discovery=False,
            skip_redundant_scans=args.strategy in ("balanced", "inside", "central", "hunt"),
            outer_discovery_unseen_only=False,
            salvage_refinement=False,
            adaptive_probe_weight=False,
            adaptive_boundary_refinement=args.strategy in ("inside", "central", "hunt"),
            share_refinement_stops=args.strategy in ("balanced", "inside", "central", "hunt"),
            df_cuts=args.strategy in ("balanced", "inside", "central", "hunt"),
            df_fallback_measures=8 if args.strategy in ("inside", "balanced", "central", "hunt") else DF_FALLBACK_MEASURES,
            probe_policy="lobe" if args.strategy in ("inside", "balanced", "central", "hunt") else "balance",
            adaptive_outer_discovery=False,
            interleave_df=args.strategy in ("inside", "central", "balanced"),
            hunt_mode=args.strategy == "hunt",
            range_first_hop=False,
            nearest_interleave=False,
        ).run()
        return 0 if success else 1
    finally:
        if client.log:
            run_dir = Path(__file__).resolve().parent / "q4_runs"
            run_dir.mkdir(exist_ok=True)
            log_file = run_dir / f"q4-run-{started}.json"
            log_data = {
                "program_version": ROBOT_VERSION,
                "strategy": args.strategy,
                "started_local_time": started,
                "base_url": args.base_url,
                "run_classification": "formal-session" if args.keep_session else "practice-session",
                "summary": {
                    "success": success,
                    "request_count": len(client.log),
                    "accepted_request_count": sum(
                        1 for item in client.log if item.get("response", {}).get("accepted") is True
                    ),
                    "cleared_count": sum(
                        1 for item in client.log
                        if str(item.get("response", {}).get("clear_result", "")).lower() == "success"
                        or item.get("response", {}).get("cleared") is True
                    ),
                    "virtual_time_s": client.last_virtual_time_s,
                    "program_runtime_s": time.perf_counter() - wall_started,
                    "case_code": args.case_code,
                },
                "actions": client.log,
            }
            log_file.write_text(
                json.dumps(log_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"action log: {log_file}")


if __name__ == "__main__":
    raise SystemExit(main())
