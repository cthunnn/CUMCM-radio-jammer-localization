"""Question 3 practice robot for the Jammers Simulator.

Run the simulator in Question 3 practice mode, then use for example:
    python q3_robot.py --robot-id YOUR_ROBOT_ID

The program intentionally does not contain any team identifier. It uses only
the documented HTTP API and writes a timestamped local action log after a real
run. ``--dry-run`` exercises the geometry without contacting the simulator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


TARGET_RADIUS = 1800.0
SIGNAL_MIN_RADIUS = 1000.0
SIGNAL_MAX_RADIUS = 1500.0
CLEAR_RADIUS = 20.0
BEARING_ERROR = math.radians(1.0)
EPS = 1.0e-9
ROBOT_VERSION = "0.9.0"

Point = tuple[float, float]


def add(a: Point, b: Point) -> Point:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def mul(k: float, a: Point) -> Point:
    return (k * a[0], k * a[1])


def dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def unit(angle: float) -> Point:
    return (math.cos(angle), math.sin(angle))


def clip_halfplane(poly: list[Point], value) -> list[Point]:
    """Keep a convex polygon's points where value(point) >= 0."""
    if not poly:
        return []
    output: list[Point] = []
    previous = poly[-1]
    previous_value = value(previous)
    for current in poly:
        current_value = value(current)
        previous_inside = previous_value >= -EPS
        current_inside = current_value >= -EPS
        if previous_inside != current_inside:
            t = previous_value / (previous_value - current_value)
            output.append(add(previous, mul(t, sub(current, previous))))
        if current_inside:
            output.append(current)
        previous, previous_value = current, current_value
    return output


def clip_outer_disk(poly: list[Point], center: Point, radius: float, sides: int = 48) -> list[Point]:
    """Clip by a circumscribed regular polygon, preserving every disk point."""
    limit = radius / math.cos(math.pi / sides)
    for i in range(sides):
        normal = unit(2.0 * math.pi * i / sides)
        poly = clip_halfplane(poly, lambda p, n=normal: limit - dot(sub(p, center), n))
        if not poly:
            break
    return poly


def initial_search_region() -> list[Point]:
    # This square is cut to a 48-sided outer approximation of the target disk.
    polygon = [(-TARGET_RADIUS, -TARGET_RADIUS), (TARGET_RADIUS, -TARGET_RADIUS),
                (TARGET_RADIUS, TARGET_RADIUS), (-TARGET_RADIUS, TARGET_RADIUS)]
    return clip_outer_disk(polygon, (0.0, 0.0), TARGET_RADIUS)


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float


def circle_two(a: Point, b: Point) -> Circle:
    center = mul(0.5, add(a, b))
    return Circle(center, distance(center, a))


def circle_three(a: Point, b: Point, c: Point) -> Circle | None:
    ax, ay = a
    bx, by = b
    cx, cy = c
    denominator = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(denominator) <= EPS:
        return None
    aa = ax * ax + ay * ay
    bb = bx * bx + by * by
    cc = cx * cx + cy * cy
    ux = (aa * (by - cy) + bb * (cy - ay) + cc * (ay - by)) / denominator
    uy = (aa * (cx - bx) + bb * (ax - cx) + cc * (bx - ax)) / denominator
    center = (ux, uy)
    return Circle(center, distance(center, a))


def minimum_enclosing_circle(points: Iterable[Point]) -> Circle:
    """Deterministic randomized-incremental MEC for a finite point set."""
    pts = list(points)
    if not pts:
        raise ValueError("Empty feasible region")
    random.Random(20260911).shuffle(pts)

    def outside(circle: Circle, point: Point) -> bool:
        return distance(circle.center, point) > circle.radius + 1.0e-7

    circle = Circle(pts[0], 0.0)
    for i, p in enumerate(pts):
        if not outside(circle, p):
            continue
        circle = Circle(p, 0.0)
        for j, q in enumerate(pts[:i]):
            if not outside(circle, q):
                continue
            circle = circle_two(p, q)
            for r in pts[:j]:
                if not outside(circle, r):
                    continue
                candidate = circle_three(p, q, r)
                if candidate is None:
                    pair_circles = (circle_two(p, q), circle_two(p, r), circle_two(q, r))
                    candidate = min(
                        [
                            candidate_circle
                            for candidate_circle in pair_circles
                            if all(
                                distance(candidate_circle.center, point)
                                <= candidate_circle.radius + 1.0e-7
                                for point in (p, q, r)
                            )
                        ],
                        key=lambda candidate_circle: candidate_circle.radius,
                    )
                circle = candidate
    if not all(distance(circle.center, p) <= circle.radius + 1.0e-5 for p in pts):
        raise ArithmeticError("MEC verification failed")
    return circle


def convex_hull(points: Iterable[Point]) -> list[Point]:
    """Monotone-chain convex hull, retaining endpoints of degenerate sets."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    def build(sequence: list[Point]) -> list[Point]:
        half: list[Point] = []
        for point in sequence:
            while len(half) >= 2 and cross(sub(half[-1], half[-2]), sub(point, half[-1])) <= EPS:
                half.pop()
            half.append(point)
        return half

    return build(pts)[:-1] + build(list(reversed(pts)))[:-1]


def point_in_convex_polygon(point: Point, polygon: list[Point]) -> bool:
    """Inclusive point test used only by deterministic geometry checks."""
    if len(polygon) == 1:
        return distance(point, polygon[0]) <= 1.0e-6
    signs = [cross(sub(b, a), sub(point, a)) for a, b in zip(polygon, polygon[1:] + polygon[:1])]
    return all(value >= -1.0e-6 for value in signs) or all(value <= 1.0e-6 for value in signs)


@dataclass
class Observation:
    position: Point
    bearing: float
    max_distance: float = SIGNAL_MAX_RADIUS


@dataclass
class Localizer:
    """A conservative bearing-wedge localizer for one omnidirectional channel."""

    observations: list[Observation] = field(default_factory=list)
    no_signal_positions: list[Point] = field(default_factory=list)
    no_signal_branch_limit: int = 2
    no_signal_directions: int = 8

    def add_direction(self, position: Point, bearing: float, max_distance: float = SIGNAL_MAX_RADIUS) -> None:
        self.observations.append(Observation(position, bearing, max_distance))

    def add_no_signal(self, position: Point) -> None:
        # For an omnidirectional Q3 source, no_signal proves |g-position|>1000.
        # feasible_components() applies this non-convex exclusion safely.
        self.no_signal_positions.append(position)

    def _base_feasible_region(self) -> list[Point]:
        polygon = initial_search_region()
        for observation in self.observations:
            lower = unit(observation.bearing - BEARING_ERROR)
            upper = unit(observation.bearing + BEARING_ERROR)
            origin = observation.position
            polygon = clip_halfplane(polygon, lambda p, d=lower, s=origin: cross(d, sub(p, s)))
            polygon = clip_halfplane(polygon, lambda p, d=upper, s=origin: -cross(d, sub(p, s)))
            polygon = clip_outer_disk(polygon, origin, observation.max_distance)
            if not polygon:
                raise ValueError("Direction reports produced an empty feasible region")
        return polygon

    def feasible_components(self) -> list[list[Point]]:
        """Conservative non-convex outer cover using selected no-signal disks.

        The complement of B(s,1000) is covered by a union of K tangent-like
        half-planes n_j.(g-s)>=1000*cos(pi/K). Hence a true point outside the
        disk remains in at least one branch. Only the most recent constraints
        are used to keep the branch count finite; ignoring older exclusions is
        conservative, not a false guarantee.
        """
        components = [self._base_feasible_region()]
        if not self.observations:
            return components
        threshold = SIGNAL_MIN_RADIUS * math.cos(math.pi / self.no_signal_directions)
        selected = self.no_signal_positions[-self.no_signal_branch_limit:]
        for station in selected:
            split: list[list[Point]] = []
            for polygon in components:
                for index in range(self.no_signal_directions):
                    normal = unit(2.0 * math.pi * index / self.no_signal_directions)
                    branch = clip_halfplane(
                        polygon,
                        lambda p, n=normal, s=station: dot(sub(p, s), n) - threshold,
                    )
                    if branch:
                        key = tuple((round(p[0], 6), round(p[1], 6)) for p in branch)
                        if not any(
                            key == tuple((round(p[0], 6), round(p[1], 6)) for p in existing)
                            for existing in split
                        ):
                            split.append(branch)
            components = split
            if not components:
                raise ValueError("No-signal and direction reports are inconsistent")
        return components

    def feasible_region(self) -> list[Point]:
        """Convex hull of all conservative components; kept for compatibility."""
        return convex_hull(point for polygon in self.feasible_components() for point in polygon)

    def estimate(self) -> Circle:
        return minimum_enclosing_circle(
            point for polygon in self.feasible_components() for point in polygon
        )

    def choose_probe(self, current_position: Point | None = None) -> Point:
        """C2: time-weighted heuristic; vertex errors are NOT a continuum bound."""
        components = self.feasible_components()
        region = convex_hull(point for polygon in components for point in polygon)
        enclosing = minimum_enclosing_circle(region)
        if not self.observations:
            return enclosing.center

        latest = self.observations[-1]
        direction = unit(latest.bearing)
        tangent = (-direction[1], direction[0])
        projections = [dot(sub(p, latest.position), direction) for p in region]
        nominal_range = min(SIGNAL_MAX_RADIUS, max(0.0, 0.5 * (min(projections) + max(projections))))
        nominal = add(latest.position, mul(nominal_range, direction))

        candidates = [enclosing.center, nominal]
        for base in (enclosing.center, nominal):
            for offset in (20.0, 40.0, 80.0, 120.0, 250.0, 400.0, 600.0, 800.0):
                candidates.extend((add(base, mul(offset, tangent)), add(base, mul(-offset, tangent))))

        # Distance maxima over a convex component occur at vertices, so the
        # 1000 m receiver priority below is certified for the retained outer
        # cover. Linearized angle loss remains an adaptive sampled surrogate.
        samples: list[Point] = [enclosing.center]
        for polygon in components:
            samples.extend(polygon)
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                pieces = max(1, math.ceil(distance(a, b) / 100.0))
                samples.extend(add(a, mul(k / pieces, sub(b, a))) for k in range(1, pieces))

        def score(candidate: Point) -> tuple[float, float, float]:
            worst_distance = max(distance(candidate, g) for g in samples)
            worst_loss = 0.0
            for g in samples:
                r1 = distance(g, latest.position)
                r2 = distance(g, candidate)
                # First-measure near points are physically excluded; a second
                # near measurement is an absorbing clear state, not an angle.
                if r1 <= 5.0 or r2 <= 5.0:
                    continue
                cosine = abs(dot(sub(g, latest.position), sub(g, candidate)) / (r1 * r2))
                denominator = math.sqrt(max(1.0e-8, 1.0 - min(1.0, cosine)))
                error = BEARING_ERROR * math.sqrt(r1 * r1 + r2 * r2) / denominator
                worst_loss = max(worst_loss, error)
            travel = distance(current_position if current_position is not None else latest.position, candidate) / 5.0
            # Seconds + (seconds/metre)*metres. E remains a sampled linear proxy.
            vertex_worst = max(distance(candidate, g) for g in region)
            return (0.0 if vertex_worst <= SIGNAL_MIN_RADIUS - 0.002 else 1.0, travel + 0.1 * worst_loss, worst_distance)

        # Prefer a point guaranteed within the 1000 m detection disk for every
        # retained feasible location; otherwise select the least risky fallback.
        return min(candidates, key=score)


class SimulatorClient:
    def __init__(self, base_url: str, robot_id: str, timeout: float = 12.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.robot_id = robot_id
        self.timeout = timeout
        self._prefix = f"q3-{uuid.uuid4().hex[:10]}"
        self._sequence = 0
        self.log: list[dict[str, Any]] = []
        self.position: Point = (0.0, 0.0)
        self.last_virtual_time_s = 0.0

    def _request_id(self) -> str:
        self._sequence += 1
        return f"{self._prefix}-{self._sequence:04d}"

    def post(self, endpoint: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "arena_id": "default",
            "robot_id": self.robot_id,
            "request_id": self._request_id(),
        }
        if extra:
            payload.update(extra)
        if "position" in payload:
            position = payload["position"]
            if not isinstance(position, dict) or not all(
                isinstance(position.get(axis), (int, float)) for axis in ("x", "y")
            ):
                raise ValueError("position must contain numeric x and y")
            if max(abs(float(position["x"])), abs(float(position["y"]))) > 2_000_000:
                raise ValueError("position exceeds the documented coordinate limit")
        if "channel" in payload and payload["channel"] not in range(1, 21):
            raise ValueError("channel must be in 1..20")
        raw = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{endpoint}", raw, {"Content-Type": "application/json"}, method="POST"
        )
        last_error: Exception | None = None
        # Retrying once uses exactly the same request_id and payload, as required
        # when an HTTP response is lost after the simulator accepted an action.
        for attempt in range(2):
            started_ms = time.time_ns() // 1_000_000
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    http_status = response.getcode()
                    content_type = response.headers.get_content_type()
                    body = response.read()
                if http_status != 200:
                    raise RuntimeError(f"HTTP {http_status} for {endpoint}")
                if content_type != "application/json":
                    raise RuntimeError(f"Protocol error: Content-Type {content_type!r}")
                try:
                    result = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"Protocol error: invalid JSON for {endpoint}") from exc
                if not isinstance(result, dict):
                    raise RuntimeError(f"Protocol error: JSON object required for {endpoint}")
                if not isinstance(result.get("accepted"), bool):
                    raise RuntimeError("Protocol error: missing boolean accepted")
                if not isinstance(result.get("real_timestamp_ms"), (int, float)):
                    raise RuntimeError("Protocol error: missing real_timestamp_ms")
                virtual_time = result.get("virtual_time_s")
                if not isinstance(virtual_time, (int, float)):
                    raise RuntimeError("Protocol error: missing virtual_time_s")
                if not (self.last_virtual_time_s - EPS <= float(virtual_time) <= 360_000 + EPS):
                    raise RuntimeError(f"Protocol error: invalid virtual_time_s={virtual_time}")
                self.last_virtual_time_s = float(virtual_time)
                self.log.append({
                    "endpoint": endpoint,
                    "payload": payload,
                    "http_status": http_status,
                    "content_type": content_type,
                    "attempt": attempt + 1,
                    "client_started_real_ms": started_ms,
                    "client_finished_real_ms": time.time_ns() // 1_000_000,
                    "response": result,
                })
                if not result.get("accepted", False):
                    message = str(result.get("message", result))
                    category = "session-ended" if any(
                        token in message.lower() for token in ("session", "ended", "closed", "timeout")
                    ) else "business-rejection"
                    raise RuntimeError(f"{category}: {endpoint} rejected: {message}")
                if 'position' in payload:
                    self.position = (payload['position']['x'], payload['position']['y'])
                return result
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                exc.close()
                self.log.append({
                    "endpoint": endpoint,
                    "payload": payload,
                    "http_status": exc.code,
                    "content_type": exc.headers.get_content_type() if exc.headers else None,
                    "attempt": attempt + 1,
                    "client_started_real_ms": started_ms,
                    "client_finished_real_ms": time.time_ns() // 1_000_000,
                    "error_category": "http-error",
                    "error_body": error_body,
                })
                raise RuntimeError(f"HTTP {exc.code} for {endpoint}: {error_body}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                self.log.append({
                    "endpoint": endpoint,
                    "payload": payload,
                    "attempt": attempt + 1,
                    "client_started_real_ms": started_ms,
                    "client_finished_real_ms": time.time_ns() // 1_000_000,
                    "error_category": "uncertain-network-error",
                    "error": repr(exc),
                })
        raise RuntimeError(f"Cannot reach simulator at {self.base_url}: {last_error}")

    def enter(self) -> dict[str, Any]:
        return self.post("/enter")

    def measure(self, position: Point, channel: int) -> dict[str, Any]:
        return self.post("/measure", {
            "position": {"x": round(position[0], 3), "y": round(position[1], 3)},
            "channel": channel,
        })

    def clear(self, position: Point, channel: int) -> dict[str, Any]:
        return self.post("/clear", {
            "position": {"x": round(position[0], 3), "y": round(position[1], 3)},
            "channel": channel,
        })

    def exit(self) -> dict[str, Any]:
        return self.post("/exit")


def q3_coverage_points() -> list[Point]:
    """Seven centers whose 1000 m disks cover the full target disk of radius 1800."""
    return [(0.0, 0.0)] + [
        (1200.0 * math.cos(k * math.pi / 3.0), 1200.0 * math.sin(k * math.pi / 3.0))
        for k in range(6)
    ]


class Question3Robot:
    def __init__(
        self, client: SimulatorClient, max_local_measures: int = 7, close_session: bool = True
    ) -> None:
        self.client = client
        self.max_local_measures = max_local_measures
        self.close_session = close_session
        self.localizers = {channel: Localizer() for channel in range(1, 21)}
        self.active_channels = set(range(1, 21))
        self.seen_channels: set[int] = set()
        self.cleared_channels: set[int] = set()

    @staticmethod
    def _direction_value(response: dict[str, Any]) -> float | None:
        value = response.get("svd_deg")
        if isinstance(value, (int, float)):
            return math.radians(float(value))
        for key in ("direction", "bearing", "angle"):
            value = response.get(key)
            if isinstance(value, (int, float)):
                return math.radians(float(value)) if abs(value) > 2.0 * math.pi + EPS else float(value)
        return None

    def _clear(self, channel: int, location: Point) -> bool:
        response = self.client.clear(location, channel)
        clear_result = str(response.get("clear_result", "")).lower()
        success = clear_result == "success" or bool(response.get("success", response.get("cleared", False)))
        if success:
            self.active_channels.discard(channel)
            self.cleared_channels.add(channel)
            print(f"channel {channel}: cleared at ({location[0]:.1f}, {location[1]:.1f})")
        else:
            print(f"channel {channel}: clear failed; collecting another bearing")
        return success

    def _handle_measurement(
        self, channel: int, location: Point, response: dict[str, Any], max_distance: float = SIGNAL_MAX_RADIUS
    ) -> str:
        result = str(response.get("measure_result", response.get("result", response.get("status", "")))).lower()
        bearing = self._direction_value(response)
        if result == "near" or bool(response.get("near", False)):
            self.seen_channels.add(channel)
            self._clear(channel, location)
            return "near"
        if bearing is not None or result == "direction":
            if bearing is None:
                raise RuntimeError(f"Channel {channel} returned direction without an angle: {response}")
            self.seen_channels.add(channel)
            self.localizers[channel].add_direction(location, bearing, max_distance)
            return "direction"
        if result == "no_signal" or bool(response.get("no_signal", False)):
            self.localizers[channel].add_no_signal(location)
            return "no_signal"
        raise RuntimeError(f"Unknown measurement response for channel {channel}: {response}")

    def localize_channel(self, channel: int) -> bool:
        localizer = self.localizers[channel]
        for _ in range(self.max_local_measures + 1):
            estimate = localizer.estimate()
            if estimate.radius <= CLEAR_RADIUS:
                if self._clear(channel, estimate.center):
                    return True
            probe = localizer.choose_probe(self.client.position)
            response = self.client.measure(probe, channel)
            outcome = self._handle_measurement(channel, probe, response)
            if channel not in self.active_channels:
                return True
            if outcome == "no_signal":
                # This probe was outside the source's active disk. A later
                # coverage point may add a more useful first/second bearing.
                return False
        return channel not in self.active_channels

    def run(self) -> bool:
        entry = self.client.enter()
        print(f"entered simulator; remaining real time: {entry.get('remaining_real_duration_s', 'unknown')} s")
        try:
            remaining_waypoints = q3_coverage_points()
            while remaining_waypoints:
                waypoint = min(remaining_waypoints, key=lambda p: distance(self.client.position, p))
                remaining_waypoints.remove(waypoint)
                directions: set[int] = set()
                print(f"scanning waypoint ({waypoint[0]:.1f}, {waypoint[1]:.1f})")
                for channel in sorted(self.active_channels):
                    response = self.client.measure(waypoint, channel)
                    # Seven waypoints guarantee at least one <=1000 m encounter
                    # per source, but an arbitrary direction report may come from
                    # as far as the source's (unknown) <=1500 m active radius.
                    if self._handle_measurement(channel, waypoint, response) == "direction":
                        directions.add(channel)
                self.resolve_nearest(directions & self.active_channels)

            # Every Q3 source must have been seen at one coverage point. Give
            # unresolved channels extra local measurements before reporting loss.
            unresolved = self.seen_channels & self.active_channels
            self.resolve_nearest(unresolved)
            unresolved = self.seen_channels & self.active_channels
            if unresolved:
                print(f"unfinished source channels: {sorted(unresolved)}")
                return False
            print(f"completed: cleared {len(self.cleared_channels)} source channels")
            return True
        finally:
            if self.close_session:
                try:
                    self.client.exit()
                except RuntimeError as exc:
                    # The simulator closes the endpoint itself after timeout/abort.
                    print(f"exit request skipped: {exc}", file=sys.stderr)
            else:
                print("Session remains open; upload the formal-test result before ending the test.")

    def resolve_nearest(self, channels: set[int]) -> None:
        """C1: greedy geographic ordering; coverage and local geometry unchanged."""
        pending = set(channels)
        while pending:
            centers = {c: self.localizers[c].estimate().center for c in pending}
            channel = min(pending, key=lambda c: (distance(self.client.position, centers[c]), c))
            pending.remove(channel)
            self.localize_channel(channel)


def coverage_self_test() -> None:
    """Numerically check the seven-disk covering construction on a dense grid."""
    centers = q3_coverage_points()
    worst = 0.0
    worst_point = (0.0, 0.0)
    for ix in range(-90, 91):
        for iy in range(-90, 91):
            point = (20.0 * ix, 20.0 * iy)
            if distance(point, (0.0, 0.0)) > TARGET_RADIUS + EPS:
                continue
            nearest = min(distance(point, center) for center in centers)
            if nearest > worst:
                worst, worst_point = nearest, point
    print(f"coverage grid test: worst distance {worst:.3f} m at {worst_point}; limit {SIGNAL_MIN_RADIUS:.1f} m")
    if worst > SIGNAL_MIN_RADIUS + 1.0e-6:
        raise AssertionError("Coverage construction failed")

    # Two intersecting error wedges should shrink substantially below the
    # initial 1800 m target uncertainty; validates clipping and MEC routines.
    localizer = Localizer()
    localizer.add_direction((-1000.0, 0.0), 0.0)
    localizer.add_direction((0.0, -1000.0), math.pi / 2.0)
    estimate = localizer.estimate()
    print(f"wedge geometry test: MEC radius {estimate.radius:.3f} m")

    # Compare the Q3 no-signal update enabled/disabled. Both candidate points
    # satisfy the bearing wedge, but no_signal at (500,0) must remove (0,0)
    # while retaining admissible truth (-600,0), which is 1100 m away.
    nonconvex = Localizer()
    nonconvex.add_direction((-1000.0, 0.0), 0.0)
    if not point_in_convex_polygon((0.0, 0.0), nonconvex._base_feasible_region()):
        raise AssertionError("No-signal comparison point missing from base region")
    nonconvex.add_no_signal((500.0, 0.0))
    components = nonconvex.feasible_components()
    truth = (-600.0, 0.0)
    if not any(point_in_convex_polygon(truth, polygon) for polygon in components):
        raise AssertionError("No-signal branch cover deleted an admissible source")
    if any(point_in_convex_polygon((0.0, 0.0), polygon) for polygon in components):
        raise AssertionError("No-signal branch cover kept a point inside the excluded disk")
    print(
        f"no-signal branch test: {len(components)} conservative components; "
        "excluded interior removed and admissible truth retained"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Question 3 omnidirectional jammer practice robot")
    parser.add_argument("--robot-id", default=os.environ.get("JAMMER_ROBOT_ID"), help="Robot ID after logging into the simulator")
    parser.add_argument("--base-url", default="http://127.0.0.1:2026", help="Simulator HTTP base URL")
    parser.add_argument("--case-code", default=None, help="Optional simulator case code stored in the run summary")
    parser.add_argument("--max-local-measures", type=int, default=7, help="Maximum extra measurements per localization attempt")
    parser.add_argument(
        "--keep-session",
        action="store_true",
        help="Do not send /exit; required when a formal-test result still needs uploading.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run geometry checks without contacting the simulator")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        coverage_self_test()
        return 0
    if not args.robot_id:
        print("--robot-id (or JAMMER_ROBOT_ID) is required for a simulator run.", file=sys.stderr)
        return 2
    client = SimulatorClient(args.base_url, args.robot_id)
    started = time.strftime("%Y%m%d-%H%M%S")
    wall_started = time.perf_counter()
    success = False
    print(f"Question 3 robot v{ROBOT_VERSION}")
    try:
        success = Question3Robot(
            client,
            max_local_measures=args.max_local_measures,
            close_session=not args.keep_session,
        ).run()
        return 0 if success else 1
    finally:
        if client.log:
            run_dir = Path(__file__).resolve().parent / "q3_runs"
            run_dir.mkdir(exist_ok=True)
            log_file = run_dir / f"q3-run-{started}.json"
            log_data = {
                "program_version": ROBOT_VERSION,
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
            log_file.write_text(json.dumps(log_data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"action log: {log_file}")


if __name__ == "__main__":
    raise SystemExit(main())
