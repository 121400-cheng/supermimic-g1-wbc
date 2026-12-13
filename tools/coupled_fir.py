"""Right-leg 6x6 FIR vs diagonal command history. Offline, record-disjoint CPU protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.anchor_history import digest
from tools.fetch_anchor_g1 import LOCK, recordings, verify
from tools.fit_anchor_g1 import JOINTS, LAGS_MS, causal_indices, read

WAVES = ("independent-multisine", "multi-freq", "slow-wave", "wave-chirp", "wave-sine")
AXES, L = len(JOINTS), len(LAGS_MS)
D = AXES * L
START_NS = 1_000_000_000
EXTRA_NS = 317_000_000
RIDGE = (1.0e-5, 1.0e-4, 0.001, 0.01, 0.1, 1.0, 10.0)
SHRINK = (1.0, 10.0, 100.0, 1000.0)
MODELS = ("self", "full", "delayed_refit")
SCORES = ("command", "self", "full", "gated", "delayed_frozen", "delayed_refit")
TOL = 1.0e-3


def plan(test_wave):
    """Pose C and the specified waveform are both absent from all fitting."""
    if test_wave not in WAVES:
        raise ValueError("Unknown holdout")
    keys = tuple((p, w) for w in WAVES if w != test_wave for p in ("a", "b"))
    inner = {v: tuple(k for k in keys if k[0] != v[0] and k[1] != v[1]) for v in keys}
    return keys, inner


@dataclass(frozen=True)
class History:
    t: np.ndarray
    now: np.ndarray
    late: np.ndarray
    offset: np.ndarray


def inputs(t, u, prefix_q):
    """Strictly causal FIR input and fixed offset, without post-prefix measurements."""
    t, u, q = np.asarray(t), np.asarray(u, dtype=float), np.asarray(prefix_q, dtype=float)
    if (
        t.ndim != 1
        or t.dtype != np.int64
        or not len(t)
        or t[0] != 0
        or np.any(np.diff(t) <= 0)
        or u.shape != (len(t), AXES)
        or not np.isfinite(u).all()
    ):
        raise ValueError("Expected six finite command streams on a monotonic int64 clock")
    start = np.searchsorted(t, START_NS)
    if q.shape != (start, AXES) or not np.isfinite(q).all() or start == len(t):
        raise ValueError("Only q strictly before one second is accepted")
    lagged = causal_indices(t)
    pre = t[lagged[:, 0]] < START_NS
    if not pre.any() or lagged.min() < 0:
        raise ValueError("Incomplete calibration history")
    features = u[lagged].transpose(0, 2, 1).reshape(-1, D)
    baseline = features[pre].mean(0)
    time = t[start:]
    # Shift each raw command query in physical time. Keep the same prefix offset.
    query = time[:, None] - EXTRA_NS - LAGS_MS * 1_000_000
    indices = np.searchsorted(t, query, side="right") - 1
    if indices.min() < 0:
        raise ValueError("Incomplete delayed command history")
    late = u[indices].transpose(0, 2, 1).reshape(-1, D)
    return History(time, features[~pre] - baseline, late - baseline, q[lagged[pre, 0]].mean(0))


def predict(h, taps, *, delayed=False):
    """Apply [target, source, lag] coefficients. Delay only off-diagonal inputs."""
    taps = np.asarray(taps, dtype=float)
    if taps.shape != (AXES, AXES, L) or not np.isfinite(taps).all():
        raise ValueError("Expected a finite 6x6 FIR")
    if not delayed:
        return h.offset + h.now @ taps.reshape(AXES, D).T
    result = h.late @ taps.reshape(AXES, D).T
    for j in range(AXES):
        block = slice(j * L, (j + 1) * L)
        result[:, j] += (h.now[:, block] - h.late[:, block]) @ taps[j, j]
    return h.offset + result


@dataclass(frozen=True)
class Moments:
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray


def moments(h, q):
    """Per-record means so a long trial cannot dominate the training objective."""
    if q.shape != (len(h.t), AXES) or not np.isfinite(q).all():
        raise ValueError("Bad targets")
    x = np.hstack((h.now, h.late))
    y = q - h.offset - h.now[:, ::L]
    return Moments((x.T @ x) / len(x), (x.T @ y) / len(x), np.mean(y * y, axis=0))


def combine(data, keys):
    subset = [data[k] for k in keys]
    return Moments(*(np.mean([getattr(m, name) for m in subset], axis=0) for name in ("xx", "xy", "yy")))


def design(m, j, mode):
    ids = np.arange(D)
    own = ids // L == j
    if mode == "self":
        ids = ids[own]
    elif mode == "delayed_refit":
        ids[~own] += D
    elif mode != "full":
        raise ValueError("Unknown model family")
    return m.xx[np.ix_(ids, ids)], m.xy[ids, j], m.yy[j]


def candidates(mode):
    return [(a, b) for a in RIDGE for b in ((1.0,) if mode == "self" else SHRINK)]


def solve(m, j, mode, settings):
    gram, rhs, _ = design(m, j, mode)
    scale2 = np.diag(gram).copy()
    if np.any(scale2 < 1e-14):
        raise ValueError("Insufficient excitation")
    own = np.arange(len(rhs)) // L == j if mode != "self" else np.ones(L, dtype=bool)
    betas = []
    for alpha, ratio in settings:
        regularized = gram.copy()
        regularized.flat[:: len(rhs) + 1] += alpha * scale2 * np.where(own, 1.0, ratio)
        betas.append(np.linalg.solve(regularized, rhs))
    return np.asarray(betas)


def loss(m, j, mode, betas):
    gram, rhs, yy = design(m, j, mode)
    return np.maximum(0.0, yy + ((betas @ gram) * betas).sum(1) - 2.0 * (betas @ rhs))


def select(data, wave):
    outer, inner = plan(wave)
    totals = combine(data, outer)
    means = {v: combine(data, keys) for v, keys in inner.items()}
    taps = {}
    cv = {}
    for mode in MODELS:
        coeff = np.zeros((AXES, AXES, L))
        settings = candidates(mode)
        valid = np.zeros((AXES, len(settings)))
        for j in range(AXES):
            for v, m in means.items():
                beta = solve(m, j, mode, settings)
                valid[j] += loss(data[v], j, mode, beta) / len(inner)
            choice = settings[valid[j].argmin()]
            b = solve(totals, j, mode, [choice])[0]
            if mode == "self":
                coeff[j, j] = b
            else:
                coeff[j] = b.reshape(AXES, L)
            coeff[j, j, 0] += 1.0  # Residual regression around current calibrated demand.
        taps[mode] = coeff
        cv[mode] = dict(grid=settings, rmse=np.sqrt(valid).tolist(), best=valid.argmin(1).tolist())
    include = np.min(cv["full"]["rmse"], 1) < np.min(cv["self"]["rmse"], 1)
    taps["gated"] = np.where(include[:, None, None], taps["full"], taps["self"])
    return taps, cv, include


def structure(x):
    """Pearson correlations and numerical rank after centering each channel."""
    centered = x - x.mean(0)
    norms = np.linalg.norm(centered, axis=0)
    if np.any(norms < 1.0e-10):
        raise ValueError("Static command stream")
    z = centered / norms
    s = np.linalg.svd(z, compute_uv=False)
    corr = z.T @ z
    residual = []
    for j in range(z.shape[1]):
        others = np.delete(z, j, axis=1)
        r = z[:, j] - others @ np.linalg.lstsq(others, z[:, j], rcond=TOL)[0]
        residual.append(float(r @ r))
    return dict(
        max_abs_corr=float(np.abs(corr - np.eye(len(s))).max()),
        corr=corr.tolist(),
        singular_values=s.tolist(),
        rank=int((s > s[0] * TOL).sum()),
        condition=float(s[0] / s[-1]) if s[-1] > np.finfo(float).eps * s[0] else None,
        unique_fraction=residual,
    )


def design_structure(m):
    gram = m.xx[:D, :D]
    size = np.sqrt(np.diag(gram))
    corr = gram / size[:, None] / size[None, :]
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(corr)[::-1], 0.0))
    return dict(
        columns=D,
        rank=int((s > s[0] * TOL).sum()),
        condition=float(s[0] / s[-1]) if s[-1] > 1.0e-7 * s[0] else None,
    )


def load_record(path, item):
    verify(path, item)
    meta, t, data = read(path)
    meta.pop("split")
    u, q = data[:, :, 0], data[:, :, 1]
    h = inputs(t, u, q[t < START_NS])
    return h, q[t >= START_NS], dict(**meta, sha256=item["sha256"], axes=structure(u[t >= START_NS]))


def locked_paths(root):
    paths = {}
    for _, item in recordings():
        name = Path(item["path"]).name
        m = re.fullmatch(r"g1-leg-multijoint-([a-z-]+)-pose-([abc])-trial-.*", name)
        if m is None or (m[2], m[1]) in paths:
            raise ValueError("Invalid trial identity")
        paths[m[2], m[1]] = root / name, item
    if set(paths) != {(p, w) for p in "abc" for w in WAVES}:
        raise ValueError("Expected all pose x waveform combinations")
    if len({item["sha256"] for _, item in paths.values()}) != len(paths):
        raise ValueError("Duplicate trial payload")
    return paths


def all_predictions(h, taps):
    return dict(
        command=h.offset + h.now[:, ::L],
        self=predict(h, taps["self"]),
        full=predict(h, taps["full"]),
        gated=predict(h, taps["gated"]),
        delayed_frozen=predict(h, taps["full"], delayed=True),
        delayed_refit=predict(h, taps["delayed_refit"], delayed=True),
    )


def summary(errors):
    rms = {name: float(np.sqrt(np.mean(v * v))) for name, v in errors.items()}
    return dict(
        n_values=errors["self"].size,
        rmse=rms,
        relative_vs_self={k: float(v / rms["self"] - 1) for k, v in rms.items() if k != "self"},
        p95={k: float(np.quantile(abs(v), 0.95)) for k, v in errors.items()},
    )


def write(path, report):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, out, evidence):
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if out.exists() or evidence.exists():
        raise FileExistsError("Choose new result and evidence directories")
    paths = locked_paths(root)
    out.mkdir(parents=True)
    data = {}
    trials = {}
    folds = {}
    sources = [
        LOCK,
        Path(__file__),
        LOCK.with_name("fit_anchor_g1.py"),
        LOCK.with_name("anchor_history.py"),
        LOCK.with_name("fetch_anchor_g1.py"),
    ]
    fixed = dict(
        revision=json.loads(LOCK.read_bytes())["revision"],
        scope="Retrospective right leg C cross-waveform verification, not independent new data",
        units="source angle units",
        axes=JOINTS,
        lags_ms=LAGS_MS.tolist(),
        extra_delay_ms=EXTRA_NS // 1_000_000,
        calibration_ms=[200, 1000],
        ridge=RIDGE,
        shrink=SHRINK,
        rank_relative_threshold=TOL,
        sha256_lf={p.name: digest(p) for p in sources},
        versions=dict(numpy=np.__version__, pyarrow=pa.__version__),
    )
    for k in sorted(paths):
        if k[0] == "c":
            continue
        h, q, info = load_record(*paths[k])
        data[k] = moments(h, q)
        trials["/".join(k)] = info
    for w in WAVES:
        outer, inner = plan(w)
        coeff, cv, include = select(data, w)
        path = out / f"{w}.json"
        write(
            path,
            dict(
                protocol=fixed,
                train=outer,
                inner=[dict(validation=k, train=x) for k, x in inner.items()],
                sources={"/".join(k): paths[k][1]["sha256"] for k in outer},
                response_order="output,input,lag",
                validation=cv,
                taps={k: v.tolist() for k, v in coeff.items()},
            ),
        )
        folds[w] = dict(
            model_sha256_lf=digest(path),
            train=outer,
            include=include.tolist(),
            selected={mode: [c["grid"][n] for n in c["best"]] for mode, c in cv.items()},
            history=design_structure(combine(data, outer)),
        )
        print("Frozen", w, flush=True)
    del data
    write(out / "freeze.json", dict(protocol=fixed, folds=folds))
    errors = {k: [] for k in SCORES}
    waves = {}
    rows = []
    for w in WAVES:
        # Read only the frozen coefficients when evaluating pose C.
        path = out / f"{w}.json"
        if digest(path) != folds[w]["model_sha256_lf"]:
            raise ValueError("Modified model")
        taps = json.loads(path.read_bytes())["taps"]
        h, q, info = load_record(*paths["c", w])
        trials["c/" + w] = info
        pred = all_predictions(h, taps)
        trace = out / f"{w}.npz"
        np.savez_compressed(trace, t_ns=h.t, actual=q, **pred)
        err = {k: v - q for k, v in pred.items()}
        for k in SCORES:
            errors[k].append(err[k])
        waves[w] = dict(**summary(err), trace_sha256=sha(trace))
        for j, joint in enumerate(JOINTS):
            score = summary({k: v[:, j] for k, v in err.items()})
            rows.append(
                dict(wave=w, joint=joint, n=len(h.t), gate=folds[w]["include"][j], **score["rmse"])
            )
    if len({m["experiment"] for m in trials.values()}) != len(paths):
        raise ValueError("Duplicate experiment")
    joined = {k: np.concatenate(v) for k, v in errors.items()}
    by_joint = {
        joint: summary({k: v[:, j] for k, v in joined.items()}) for j, joint in enumerate(JOINTS)
    }
    wins = {
        k: dict(
            vs_self=sum(r[k] < r["self"] for r in rows),
            vs_full=sum(r[k] < r["full"] for r in rows),
            waves_vs_self=sum(r["rmse"][k] < r["rmse"]["self"] for r in waves.values()),
        )
        for k in SCORES
    }
    report = dict(
        protocol=fixed,
        freeze_sha256_lf=digest(out / "freeze.json"),
        pooled=summary(joined),
        wins=wins,
        waves=waves,
        joints=by_joint,
        selected_cross_pairs=sum(int(r["gate"]) for r in rows),
    )
    evidence.mkdir(parents=True)
    write(evidence / "summary.json", report)
    write(evidence / "design.json", dict(folds=folds, trials=trials))
    with (evidence / "scores.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k: report[k] for k in ("pooled", "wins", "selected_cross_pairs")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_external/anchor"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output, args.evidence)
