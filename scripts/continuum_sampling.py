"""Compare uniform JD2 vowel steps with sampled transfer-spectrum arc length.

比较 JD2 元音的等控制步长与传递谱折线等弧长。
JD2 母音の等間隔制御と伝達スペクトルの折れ線等弧長を比較します。
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from validation import (  # noqa: E402
    M27_PARAM_NAMES, M27_UNITS, SAMPLE_RATE_HZ, TRACT19_JD2_NAMES,
    validate_scalar_range, validate_tract19_frames, validation_error,
)

BANK = ROOT / "assets/web-synthesis/ipa-recorded-poses.json"
VOWELS = "iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒ"
UNITS = {**dict(zip(M27_PARAM_NAMES, M27_UNITS, strict=True)), "TRX": "cm", "TRY": "cm"}
FFT_SIZE = 4096
HZ = np.arange(FFT_SIZE // 4 + 1) * SAMPLE_RATE_HZ / FFT_SIZE
EDGES = np.arange(100, 4901, 200)
BINS = np.searchsorted(HZ, EDGES)
DB_QUANTUM = 0.001  # Engine.snapshot rounds each bin to three decimal places.
GEOMETRY = dict(speaker="JD2", section_count=65, manual_root=True)
SHAPE = dict(lip_width=1., larynx_height=0., tongue_shape=[0.] * 4, lip_shape=[0.] * 4)


def require(condition, field, code="invalid_data"):
    if not condition:
        raise ValueError(validation_error(field, code))


def endpoints(symbols, bank):
    require(isinstance(bank, list) and all(isinstance(p, dict) for p in bank), "poses")
    result = []
    for symbol in symbols:
        require(len(symbol) == 1 and symbol in VOWELS, "symbol", "expected_ipa_vowel")
        matches = [p.get("params") for p in bank if p.get("symbol") == symbol]
        require(len(matches) == 1, "symbol", "expected_unique_pose")
        result.append(matches[0])
    return result


def checked_poses(engine, rows):
    values, error = validate_tract19_frames(
        rows, engine.names, engine.minimum, engine.maximum, field="poses", tol=0,
    )
    if error:
        raise ValueError(error)
    return values


def vector(snapshot, key, n):
    v = np.asarray(snapshot.get(key))
    require(v.shape == (n,) and v.dtype.kind in "fiu" and np.isfinite(v).all(), key)
    return v.astype(float, copy=False)


def measure(engine, pose, alpha):
    # Keep only the observables, never cache meshes or interpolate spectra.
    checked_poses(engine, [pose])
    snap = engine.snapshot(pose, **SHAPE)
    require(snap.get("manual_root") is True and snap.get("section_count") == 65, "geometry")
    require(np.array_equal(vector(snap, "frequency", len(HZ)), HZ), "frequency")
    db = vector(snap, "transfer_db", len(HZ))
    bands = np.array([db[a:b].mean() for a, b in zip(BINS[:-1], BINS[1:], strict=True)])
    area = vector(snap, "tube_areas", 50)
    require((area >= 0).all(), "tube_areas")
    host = vector(snap, "params", 19)
    limited = vector(snap, "limited", 19)
    for v in (host, limited):
        require((v >= engine.minimum - 1e-6).all() and (v <= engine.maximum + 1e-6).all(), "geometry")
    return {
        "alpha": alpha, "requested": pose.tolist(), "validated": host.tolist(),
        "limited": limited.tolist(), "area_cm2": area.tolist(),
        "transfer_db": db[BINS[0]:BINS[-1]].tolist(), "bands_db": (bands - bands.mean()).tolist(),
    }


def chords(rows):
    values = np.asarray(rows, dtype=float)
    require(values.ndim == 2 and len(values) >= 2 and values.shape[1] and np.isfinite(values).all(), "path")
    return np.sqrt(np.mean(np.diff(values, axis=0) ** 2, axis=1))


def inverse(lengths, targets):
    """Invert normalized cumulative length on uniformly sampled control positions."""
    s = np.r_[0., np.cumsum(lengths)]
    if s[-1] == 0:
        return targets, "constant"
    if s[-1] <= DB_QUANTUM * len(lengths):
        return targets, "below_resolution"
    s /= s[-1]
    if np.any(np.diff(s) <= 1e-10):
        return targets, "plateau"
    alpha = np.interp(targets, s, np.linspace(0., 1., len(s)))
    require(alpha[0] == 0 and alpha[-1] == 1 and (np.diff(alpha) > 0).all(), "alpha")
    return alpha, None


def metric(rows):
    d = chords(rows)
    mean = float(d.mean())
    return {"chords": d.tolist(), "cv": float(d.std() / mean) if mean > 1e-8 else None}


def plan(nodes, ids, span, fallback=None):
    selected = [nodes[i] for i in ids]
    raw = np.array([n["transfer_db"] for n in selected])
    return {
        "node_ids": ids, "fallback": fallback,
        "request_span": metric([n["requested"] / span for n in selected]),
        "limited_span": metric([n["limited"] / span for n in selected]),
        "bands_db": metric([n["bands_db"] for n in selected]),
        "spectrum_db": metric(raw - raw.mean(axis=1, keepdims=True)),
        "area_cm2": metric([n["area_cm2"] for n in selected]),
    }


def analyze(engine, poses, steps, diagnose):
    require(tuple(engine.names) == TRACT19_JD2_NAMES and engine.sr == SAMPLE_RATE_HZ, "engine")
    lo, hi = engine.minimum, engine.maximum
    require(np.isfinite(lo).all() and np.isfinite(hi).all() and (hi > lo).all(), "bounds")
    a, b = checked_poses(engine, poses)
    targets = np.arange(steps) / (steps - 1)
    nodes, indices = [], {}

    def sample(xs):
        ids = []
        for x in map(float, xs):
            if x not in indices:
                pose = a if x == 0 else b if x == 1 else a + x * (b - a)
                indices[x] = len(nodes)
                nodes.append(measure(engine, pose, x))
            ids.append(indices[x])
        return ids

    plans = {"uniform": plan(nodes, sample(targets), hi - lo)}
    grids, candidates, warnings = {}, [], []
    previous = None
    for count in ((17, 33, 65, 129) if diagnose else (17, 33)):
        ids = sample(np.linspace(0., 1., count))
        d = chords([nodes[i]["bands_db"] for i in ids])
        grid = {"node_ids": ids, "chords_db": d.tolist(), "total_db": float(d.sum()),
                "max_chord_index": int(d.argmax()), "max_over_mean": float(d.max() / d.mean()) if d.any() else None}
        grids[str(count)] = grid
        if d.min() <= DB_QUANTUM:
            warnings.append(f"short_chord_{count}")
        if previous is not None:
            # Two half-chords minus the coarser chord, indexed on the coarser grid.
            excess = d[::2] + d[1::2] - previous
            require(excess.min() >= -1e-10, "nested_length")
            grid["refinement_db"] = excess.tolist()
            grid["growth_fraction"] = float(excess.sum() / d.sum()) if d.sum() > 0 else None
            if count == 129 and (grid["growth_fraction"] or 0.) > 0.10:
                warnings.append("length_sensitive")
        previous = d
        if count <= 33:
            x, fallback = inverse(d, targets)
            candidates.append(x)
            plans[f"arc{count}"] = plan(nodes, sample(x), hi - lo, fallback)
            if steps == 9 and (np.diff(x).min() < 1/32 or np.diff(x).max() > 3/8):
                warnings.append(f"uneven_control_{count}")

    drift = float(np.abs(candidates[0] - candidates[1]).max())
    if steps == 9 and drift > 1/32:
        warnings.append("position_sensitive")
    return {
        "schema": "voxfigura/continuum-sampling/1", "steps": steps, "warnings": warnings,
        "max_alpha_delta_17_33": drift,
        "geometry": {**GEOMETRY, "lip_width": SHAPE["lip_width"], "larynx_height_cm": SHAPE["larynx_height"],
                     "tongue_shape": SHAPE["tongue_shape"], "lip_shape": SHAPE["lip_shape"]},
        "parameters": {"names": list(engine.names), "units": [UNITS[k] for k in engine.names],
                       "min": lo.tolist(), "max": hi.tolist()},
        "spectrum": {"sample_rate_hz": SAMPLE_RATE_HZ, "fft_size": FFT_SIZE,
                     "frequency_hz": HZ[BINS[0]:BINS[-1]].tolist(), "edges_hz": EDGES.tolist(),
                     "quantum_db": DB_QUANTUM},
        "nodes": nodes, "grids": grids, "plans": plans,
    }


def run(symbols, steps, diagnose):
    require(len(symbols) == 2, "symbols")
    error = validate_scalar_range("steps", steps, 2, 51, "steps", tol=0)
    if error:
        raise ValueError(error)
    require(type(steps) is int, "steps")
    bank = BANK.read_bytes()
    poses = endpoints(symbols, json.loads(bank))
    from dense_channel import DenseEngineManager
    from phonetic_core.vocal_tract.native_resources import resolve_libraries

    manager = DenseEngineManager()
    try:
        with manager.lease(**GEOMETRY) as engine:
            report = analyze(engine, poses, steps, diagnose)
            files = [
                Path(__file__), ROOT / "engine/dense_channel.py", ROOT / "engine/validation.py",
                ROOT / "engine/vtl_native/phonetic_core/vocal_tract/engine.py",
                engine.speaker_path, *resolve_libraries(manager.resource_dir),
            ]
            report["source"] = {
                "symbols": list(symbols), "vtl": engine.version, "numpy": np.__version__,
                "python": sys.version.split()[0], "bank_sha256": sha256(bank).hexdigest(),
                "files_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
            }
    finally:
        manager.close_all()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vowels", nargs=2, choices=tuple(VOWELS), metavar="IPA", help=VOWELS)
    parser.add_argument("--steps", type=int, default=9, metavar="2..51")
    parser.add_argument("--diagnose", action="store_true",
                        help="Add 65/129 nodes · 加测 65/129 点 · 65/129 点を追加")
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="NEW.json")
    args = parser.parse_args()
    try:
        require(not args.output.exists(), "output", "file_exists")
        require(args.output.parent.is_dir(), "output", "missing_directory")
        report = run(args.vowels, args.steps, args.diagnose)
        text = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text + "\n")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        error = exc.args[0] if exc.args and isinstance(exc.args[0], dict) else validation_error(
            "continuum", str(exc), code="analysis_failed",
        )
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
