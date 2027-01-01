"""Adaptive tessellation helpers for visually accurate curves and circles."""
import heapq
import math
import numbers


def _integer(name, value, low):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return int(value)


def _positive(name, value):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def circle_segments(radius, minimum=32, maximum=192, error=0.00002):
    """Target the sagitta tolerance in multiples of four, subject to the cap."""
    radius, error = _positive("radius", radius), _positive("error", error)
    low = _integer("minimum", minimum, 3)
    high = _integer("maximum", maximum, low)
    low4, high4 = -(-low // 4) * 4, high // 4 * 4
    if high4 < low4:
        raise ValueError("minimum..maximum contains no multiple of 4")
    ratio = 1.0 - error / radius
    if ratio <= -1.0:
        return low4
    if ratio >= 1.0:
        return high4
    count = math.ceil(math.pi / math.acos(ratio) - 1e-9)
    return min(high4, max(low4, -(-count // 4) * 4))


def _segment_distance(point, start, end):
    direction = [b - a for a, b in zip(start, end)]
    length2 = sum(d * d for d in direction)
    scale = 0.0
    if length2 > 0:
        scale = sum((p - a) * d for p, a, d in zip(point, start, direction)) / length2
        scale = min(1.0, max(0.0, scale))
    return math.dist(point, [a + scale * d for a, d in zip(start, direction)])


def adaptive_curve(fn, error=0.00005, minimum=12, maximum=96):
    """Sample vector fn(t), t in [0, 1], refining worst intervals first."""
    if not callable(fn):
        raise ValueError("fn must be callable")
    error = _positive("error", error)
    low = _integer("minimum", minimum, 1)
    high = _integer("maximum", maximum, low)
    cache, dimension = {}, []

    def point(t):
        if t not in cache:
            try:
                value = tuple(float(x) for x in fn(t))
            except (TypeError, ValueError) as exc:
                raise ValueError("fn must return a sequence of numbers") from exc
            if not value or not all(math.isfinite(x) for x in value):
                raise ValueError("fn must return a non-empty finite vector")
            if dimension and len(value) != dimension[0]:
                raise ValueError("fn returned inconsistent vector dimensions")
            dimension[:] = [len(value)]
            cache[t] = value
        return cache[t]

    def deviation(a, b):
        start, end = point(a), point(b)
        return max(_segment_distance(point(a + (b - a) * f), start, end)
                   for f in (0.25, 0.5, 0.75))

    bounds = [i / low for i in range(low)] + [1.0]
    heap = [(-deviation(a, b), a, b) for a, b in zip(bounds, bounds[1:])]
    heapq.heapify(heap)
    count = low
    while count < high and -heap[0][0] > error:
        _, a, b = heapq.heappop(heap)
        middle = (a + b) / 2
        if not a < middle < b:
            break
        heapq.heappush(heap, (-deviation(a, middle), a, middle))
        heapq.heappush(heap, (-deviation(middle, b), middle, b))
        count += 1
    intervals = sorted((a, b) for _, a, b in heap)
    return [point(a) for a, _ in intervals] + [point(1.0)]
