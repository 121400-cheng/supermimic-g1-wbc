"""Independent numerical review for the frozen Tide swept chord and path basis."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools.servo_stress import require
from tools.step_data import sha
from tools.train_step import write_json

REPORT = Path("review/g1-tide/geometry.json")
RT = Path("tools/tide_rt")
RADIUS = 0.010
CAP = np.array([0.035, 0.055, 0.043])
SLEW = 0.018
SEED = 332613
PROBE = r"""
#include "tools/tide_rt/sweep.hpp"
#include <cstdio>
#include <cstdint>

template<class Array>
bool readrow(Array& v){
    return std::fread(v.data(),sizeof(v[0]),v.size(),stdin)==v.size();
}
template<class Array>
void emit(const Array& v){
    if(std::fwrite(v.data(),sizeof(v[0]),v.size(),stdout)!=v.size()) std::abort();
}
int main(){
    using namespace tide;
    std::array<std::uint32_t,3> n{};
    if(!readrow(n))return 1;
    const Sole sole(std::array<double,6>{},0);
    Knot a(sole,{0,0,1},{1,0,0},0.,0.,0.);
    Knot b(sole,{0,0,1},{1,0,0},0.,0.,1.);
    for(std::uint32_t i=0;i<n[0];++i){
        std::array<double,57> row{};
        if(!readrow(row))return 2;
        int j=1;
        for(int k=0;k<7;++k){
            for(auto* section:{&a,&b}){
                for(int u=0;u<2;++u){
                    Vertex& q=section->v[2*k+u];
                    q.x=row[j++];q.z=row[j++];
                }
            }
        }
        const auto w=sweep(a,b,row[0]);
        emit(std::array<double,4>{double(w.capsule),w.clearance,w.u,w.t});
    }
    for(std::uint32_t i=0;i<n[1];++i){
        std::array<double,2> args{};
        if(!readrow(args))return 3;
        auto y=basis(args[0],args[1]);
        emit(std::array<double,6>{y[0].p,y[0].v,y[0].a,y[1].p,y[1].v,y[1].a});
    }
    for(std::uint32_t i=0;i<n[2];++i){
        std::array<double,12> row{};
        if(!readrow(row))return 4;
        Fit problem;
        Triple lo{},hi{};
        for(int k=0;k<3;++k){
            lo[k]=row[k];hi[k]=row[3+k];
            Triple j{};j[k]=1.;
            problem.add(j,1.,0.,row[6+k],1.);
            problem.add(j,0.,1.,row[9+k],1.);
        }
        problem.add({.2,-.7,.5},.7,.3,.012,.8);
        emit(problem.solve(lo,hi));
    }
    return 0;
}
"""


def native(frames, times, problems):
    inputs = (frames, times, problems)
    sizes = np.array(list(map(len, inputs)), dtype="<u4")
    payload = sizes.tobytes() + b"".join(x.astype("<f8").tobytes() for x in inputs)
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(directory) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I.",
                "-Icpp_deploy/include",
                "-x",
                "c++",
                "-",
                "-o",
                str(exe),
            ],
            input=PROBE.encode(),
            timeout=90,
            check=True,
        )
        blob = subprocess.run(
            [str(exe)], input=payload, stdout=subprocess.PIPE, timeout=20, check=True
        ).stdout
    dims = (4, 6, 6)
    arrays = np.split(np.frombuffer(blob, dtype="<f8"), np.cumsum(sizes * dims)[:-1])
    return tuple(x.reshape(n, w) for n, w, x in zip(sizes, dims, arrays, strict=True))


def reference(points, spread):
    """Minimize the convex function on each *hull* edge by ternary search."""
    pts = sorted(set(map(tuple, points.tolist())))

    def chain(items):
        hull = []
        for c in items:
            while len(hull) > 1:
                a, b = hull[-2:]
                if (b[0] - a[0]) * (c[1] - a[1]) > (c[0] - a[0]) * (b[1] - a[1]):
                    break
                hull.pop()
            hull.append(c)
        return hull

    if len(pts) == 1:
        pts = pts * 2
    polygon = chain(pts)[:-1] + chain(pts[::-1])[:-1]
    best = math.inf
    stop = spread + RADIUS
    for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if min(a[0], b[0]) > stop or max(a[0], b[0]) < -stop:
            continue
        dx, dz = b[0] - a[0], b[1] - a[1]
        lo, hi = 0.0, 1.0
        if dx != 0:
            p, q = sorted(((-stop - a[0]) / dx, (stop - a[0]) / dx))
            lo = max(0.0, p)
            hi = min(1.0, q)

        def value(u):
            d = max(0.0, abs(a[0] + dx * u) - spread)
            return a[1] + dz * u - math.sqrt(max(0.0, RADIUS**2 - d**2))

        for _ in range(72):
            s = (lo * 2 + hi) / 3
            t = (lo + hi * 2) / 3
            if value(s) < value(t):
                hi = t
            else:
                lo = s
        best = min(best, value(lo), value(hi))
    return best


def dense(capsules, spread):
    # Sample the actual bilinear surface, *without* convexification.
    time = np.linspace(0.0, 1.0, 81)[None, :, None, None]
    u = np.linspace(0.0, 1.0, 97)[None, None, :, None]
    a = capsules[:, 0, None, None, :] + time * (
        capsules[:, 2, None, None, :] - capsules[:, 0, None, None, :]
    )
    b = capsules[:, 1, None, None, :] + time * (
        capsules[:, 3, None, None, :] - capsules[:, 1, None, None, :]
    )
    p = a * (1.0 - u) + b * u
    x, z = p[..., 0], p[..., 1]
    d = np.maximum(np.abs(x) - spread, 0.0)
    v = z - np.sqrt(np.maximum(0.0, RADIUS**2 - d * d))
    return float(np.min(np.where(np.abs(x) <= spread + RADIUS, v, np.inf)))


def cases():
    rng = np.random.default_rng(SEED)
    groups = []

    def row(name, s, v):
        caps = np.zeros((7, 4, 2))
        caps[:, :, 0] = 0.5
        caps[: len(v)] = v
        groups.append((name, s, caps))

    def flat(name, s, left, right, z):
        row(name, s, np.array([[[left, z], [right, z]] * 2]))

    flat("negative", 0.063, -0.2, 0.2, -0.018)
    flat("positive", 0.105, -0.1, 0.3, 0.024)
    flat("tangent", 0.063, 0.063 + RADIUS, 0.2, -0.01)
    flat("absent", 0.063, 0.0730001, 0.2, -0.07)
    flat("point", 0.0, 0.0, 0.0, 0.0)
    flat("outside_sentinel", 0.063, -0.1, 0.1, 1.02)
    # Put the almost tangential inward endpoint last. Earlier pairs cannot
    # rescue it when the vertical branch takes the first endpoint on a tie.
    z = 0.063 + RADIUS
    row("nearly_vertical", 0.063, np.array([[[z, 0.0]] * 3 + [[z - 9.0e-14, 0.0]]]))
    row(
        "vertical",
        0.063,
        np.array([[[0.0, 0.08], [0.0, -0.03], [0.0, 0.01], [0.0, 0.02]]]),
    )
    row(
        "diagonal",
        0.0,
        np.array([[[-0.04, 0.0], [0.04, 0.02], [-0.04, 0.02], [0.04, 0.0]]]),
    )
    row("interior", 0.063, np.array([[[0.065, -0.02], [0.104, -0.10]] * 2]))
    for _ in range(256):
        row(
            "general",
            rng.uniform(0.0, 0.105),
            rng.uniform([-0.23, -0.16], [0.23, 0.18], (1, 4, 2)),
        )
    for _ in range(384):
        angle = rng.uniform(-1.0, 1.0)
        base = rng.uniform([-0.36, -0.125], [0.18, 0.125])
        rear = base + rng.uniform([-0.005, -0.003], [0.005, 0.003], (7, 2))
        tip = rear + np.outer(
            rng.uniform(0.05, 0.19, 7), [math.cos(angle), math.sin(angle)]
        )
        first = np.stack((rear, tip), 1)
        last = (
            first
            + rng.uniform(-0.010, 0.010, (1, 1, 2))
            + rng.uniform(-0.004, 0.004, first.shape)
        )
        row("seven", rng.uniform(0.063, 0.105), np.concatenate((first, last), 1))
    return groups


def check_sweep(groups, actual):
    tested = intersect = finite = negative = 0
    optimistic = error = 0.0
    gaps = []
    boundary = {}
    by_group = {"general": [], "seven": []}
    for (name, spread, v), (index, value, u, t) in zip(groups, actual, strict=True):
        ref = min(reference(c, spread) for c in v)
        sampled = dense(v, spread)
        valid = index >= 0
        if name not in ("general", "seven"):
            boundary[name] = dict(
                intersects=valid.item(),
                native_mm=1000.0 * float(value) if valid else None,
                hull_mm=1000.0 * ref if math.isfinite(ref) else None,
                dense_mm=1000.0 * sampled if math.isfinite(sampled) else None,
            )
        if name == "outside_sentinel":
            require(not valid and ref > 1.0, "Expected 1 m sentinel")
            continue
        require(valid == math.isfinite(ref), "Intersection classification changed")
        tested += 1
        if not valid:
            # At a mathematical tangency the weighted floating-point grid
            # can land a few ulps from the exact section.
            require(not math.isfinite(sampled), "Missed dense crossing")
            continue
        require(0 <= index < 7 and 0 <= u <= 1 and 0 <= t <= 1, "Invalid witness")
        intersect += 1
        negative += int(value < 0.0)
        if name != "nearly_vertical":
            error = max(error, float(abs(value - ref)))
        if math.isfinite(sampled):
            finite += 1
            gaps.append(float(sampled - value))
            if name in by_group:
                by_group[name].append(gaps[-1])
            optimistic = max(optimistic, float(value - sampled))
    require(error < 2.0e-9 and optimistic < 5.0e-8, "Excessive height error")
    return dict(
        tested=tested,
        intersections=intersect,
        negative=negative,
        dense_valid=finite,
        worst_optimism_m=optimistic,
        max_regular_hull_error_m=error,
        regular_optimism_m=max(
            [0.0] + [-v for values in by_group.values() for v in values]
        ),
        families={
            name: dict(
                intersections=len(g),
                dense_minus_native_mm=(
                    1000 * np.quantile(g, [0.0, 0.5, 0.95, 1.0])
                ).tolist(),
            )
            for name, g in by_group.items()
        },
        dense_minus_native_mm=(
            1000 * np.quantile(gaps, [0.0, 0.5, 0.95, 1.0])
        ).tolist(),
        boundary=boundary,
    )


def timeseries():
    batches = []
    for rise in np.linspace(0.05, 0.088, 20):
        ts = [-0.02, 0.000001, 0.3]
        starts = (0.0, rise, rise + 0.048, rise + 0.172)
        for p in starts:
            ts.extend((np.nextafter(p, -np.inf), p, np.nextafter(p, np.inf)))
        for a, b in zip(starts[:-1], starts[1:], strict=True):
            ts.extend(np.linspace(a, b, 321))
            ts.extend(a + (b - a) * (0.5 + h * math.sqrt(3) / 6) for h in (-1, 1))
        batches.extend((t, rise) for t in ts)
    return np.array(batches)


def basis_expected(times):
    t, rise = times.T
    # Independently differentiate the normalized polynomial then shift it.
    polynomial = np.polynomial.Polynomial([0, 0, 0, 10, -15, 6])

    def smooth(start, duration):
        u = np.clip((t - start) / duration, 0.0, 1.0)
        return np.column_stack([polynomial.deriv(j)(u) / duration**j for j in range(3)])

    a = smooth(0.0, rise)
    b = smooth(rise, 0.048)
    c = smooth(rise + 0.048, 0.124)
    return np.column_stack([a - b, b - c])


def problems():
    rng = np.random.default_rng(SEED + 1)
    n = 2048
    low = -rng.uniform(size=(n, 3)) * CAP
    high = rng.uniform(size=(n, 3)) * CAP
    low[:6] = -CAP
    high[:6] = CAP
    low[6:8, 1:] = 0.0
    high[6:8, 1:] = [0.0, 0.012]
    y = rng.uniform(-0.3, 0.3, (n, 6))
    y[0] = 0.30
    y[1] = -0.30
    y[2] = [0.30] * 3 + [-0.30] * 3
    y[3] = -y[2]
    return np.column_stack([low, high, y])


def envelope():
    # Peak derivatives of 6u^5 - 15u^4 + 10u^3 occur at u=1/2 and
    # u=(3+/-sqrt(3))/6. The cross-fade involves only late minus early.
    amplitudes = np.array([CAP, np.full(3, SLEW), CAP])
    periods = np.array([0.050, 0.048, 0.124])[:, None]
    speed = 1.875 * amplitudes / periods
    accel = (10.0 * math.sqrt(3.0) / 3.0) * amplitudes / periods**2
    return np.stack([np.tile(CAP, (3, 1)), speed, accel], axis=2)


def check_path(times, actual, boxes, coeff):
    delta = abs(actual - basis_expected(times)).reshape(-1, 2, 3).max((0, 1))
    require(np.all(delta < [1.0e-12, 1.0e-10, 1.0e-8]), "Basis derivative mismatch")
    a, b = coeff[:, :3], coeff[:, 3:]
    lo, hi = boxes[:, :3], boxes[:, 3:6]
    jump = abs(a - b)
    require(
        np.all(np.minimum(a, b) >= lo - 1.0e-14)
        and np.all(np.maximum(a, b) <= hi + 1.0e-14)
        and jump.max() <= SLEW + 1.0e-14,
        "Projected path outside strip",
    )
    bounds = envelope()
    require(
        np.all(bounds.max((0, 1)) <= [0.055001, 2.063, 127.1]),
        "Dispatch contract exceeded",
    )
    # Test the shortest rise with all projected coefficient pairs, including
    # fully saturated and narrow intervals, at the analytic extrema and grid.
    knots = actual[times[:, 1] == 0.05]
    measured = np.zeros((3, 3))
    for chunk in np.array_split(coeff, 32):
        y = (
            chunk[:, :3, None, None] * knots[None, None, :, :3]
            + chunk[:, 3:, None, None] * knots[None, None, :, 3:]
        )
        measured = np.maximum(measured, np.max(np.abs(y), axis=(0, 2)))
    require(
        np.all(measured <= bounds.max(0) + 1.0e-10),
        "Observed trajectory outside envelope",
    )
    return dict(
        samples=len(times),
        fit_cases=len(coeff),
        max_basis_error=delta.tolist(),
        max_early_late_rad=float(jump.max()),
        analytic_peak=bounds.max((0, 1)).tolist(),
        phase_axis_bounds=bounds.tolist(),
        observed_by_axis=measured.tolist(),
    )


def run():
    groups = cases()
    frames = np.array([np.r_[s, c.reshape(-1)] for _, s, c in groups])
    times = timeseries()
    boxes = problems()
    sweeps, polys, paths = native(frames, times, boxes)
    geometry = check_sweep(groups, sweeps)
    curve = check_path(times, polys, boxes, paths)
    report = dict(
        seed=SEED,
        source_sha256=sha(Path(__file__)),
        sweep_sha256=sha(RT / "sweep.hpp"),
        arc_sha256=sha(Path("tools/arc_rt/swing.hpp")),
        control_sha256=sha(RT / "control_tide.hpp"),
        geometry=geometry,
        curve=curve,
        scope="Synthetic numerical tests of frozen Tide C++ sweep and polynomial. No trial tuning, pose "
        "labels or hardware. 256 arbitrary projected chords, 384 seven-capsule chord sets and 10 fixtures.",
        method="The four nonnegative bilinear weights sum to one, so the chord surface lies within its "
        "convex hull. The lowest intersection with a rounded strip minimizes an increasing affine term in "
        "z at each x and therefore occurs on its boundary. C++ tests all six pairs. The independent comparator "
        "builds the polygon by monotonic chains and minimizes on clipped edges by ternary search. An 81 by 97 "
        "grid also checks the chord itself. Dense minus native lists minimum, median, p95 and maximum in mm.",
        limitations="The hull is a lower bound only for linearly interpolated endpoints in the given frame. "
        "The true motion, lip error, unmodeled rotation, linearized IK and final scaling are outside this "
        "guarantee. A near-vertical tangent can be slightly optimistic with the 1e-13 m branch; the 1 m "
        "sentinel skips high positive clearances. Do not infer collision avoidance from this test.",
        path="C2 normalized quintic, 50..88 ms rise, 48 ms cross-fade, 124 ms descent. Bounds are ordered "
        "[phase][hip,knee,ankle][rad,rad/s,rad/s²]. They apply to the planned increment before trimming, "
        "safety interruption, torque control or physical dynamics. No minimum performance guarantee.",
    )
    write_json(REPORT, report)
    print(geometry, curve["analytic_peak"])


if __name__ == "__main__":
    run()
