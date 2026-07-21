#!/usr/bin/env python
"""External real-sensor stream check on the CWRU bearing data.

This is deliberately a sensor-level innovation experiment, not a field-level
mechanics twin. A small AR innovation model is fitted on a normal-bearing drive
end accelerometer trace, then used unchanged on a normal/fault concatenated
stream. The result tests whether the paper's innovation-gating narrative
survives real vibration noise and a public bearing-fault transition.
"""
from __future__ import annotations

import argparse
import os
import site
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT / "src"))
_USER_SITE = os.path.abspath(site.getusersitepackages())
sys.path = [p for p in sys.path if os.path.abspath(p) != _USER_SITE]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rfmdt.figure_style import OKABE_ITO, clean_axis, label_panels, save_figure
from rfmdt.utils import config_hash, load_config, write_metrics


def download_if_needed(urls: list[str], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1024:
        return "cached"
    last_error: Exception | None = None
    for url in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=120) as response, open(path, "wb") as fh:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            if path.stat().st_size > 1024:
                return url
        except Exception as exc:  # pragma: no cover - network contingency
            last_error = exc
    raise RuntimeError(f"could not download {path.name}: {last_error}")


def find_signal(mat: dict, suffix: str) -> tuple[str, np.ndarray]:
    suffix_lower = suffix.lower()
    candidates = []
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value).squeeze()
        if arr.ndim == 1 and arr.size > 1000 and key.lower().endswith(suffix_lower):
            candidates.append((key, arr.astype(float)))
    if not candidates:
        for key, value in mat.items():
            arr = np.asarray(value).squeeze()
            if arr.ndim == 1 and arr.size > 1000 and suffix_lower in key.lower():
                candidates.append((key, arr.astype(float)))
    if not candidates:
        keys = ", ".join(sorted(k for k in mat if not k.startswith("__")))
        raise KeyError(f"no channel ending in {suffix!r}; available keys: {keys}")
    return max(candidates, key=lambda kv: kv[1].size)


def find_rpm(mat: dict) -> float | None:
    for key, value in mat.items():
        if key.lower().endswith("rpm"):
            arr = np.asarray(value).squeeze()
            if arr.size:
                return float(arr.flat[0])
    return None


def ar_design(series: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = series.size - order
    X = np.ones((n, order + 1), dtype=float)
    for k in range(order):
        X[:, k + 1] = series[order - 1 - k : order - 1 - k + n]
    y = series[order:]
    target_index = np.arange(order, series.size, dtype=int)
    return X, y, target_index


def fit_ar(train: np.ndarray, order: int, ridge: float) -> tuple[np.ndarray, float]:
    X, y, _ = ar_design(train, order)
    penalty = np.eye(order + 1)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(X.T @ X + float(ridge) * penalty, X.T @ y)
    resid = y - X @ beta
    sigma = float(np.sqrt(np.mean(resid**2)))
    return beta, max(sigma, 1e-12)


def auc_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels.astype(bool)
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(~pos))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def event_rate(gated: np.ndarray, labels: np.ndarray, window: int, positive: bool) -> float:
    mask = labels.astype(bool) if positive else ~labels.astype(bool)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return 0.0
    starts = np.arange(idx[0], idx[-1] + 1, int(window))
    hits = [np.any(gated[s : min(s + int(window), idx[-1] + 1)] & mask[s : min(s + int(window), idx[-1] + 1)]) for s in starts]
    return float(np.mean(hits)) if hits else 0.0


def plot_results(figdir: Path, target_index, z, labels, gate, switch_index, scores):
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    step = max(1, target_index.size // 6000)
    idx = slice(None, None, step)
    ax.plot(target_index[idx], z[idx], lw=0.45, color=OKABE_ITO["blue"], alpha=0.80)
    fault_idx = labels[idx].astype(bool)
    ax.scatter(target_index[idx][fault_idx], z[idx][fault_idx], s=3, c=OKABE_ITO["vermillion"], alpha=0.42, edgecolors="none")
    ax.axhline(gate, color="0.15", ls="--", lw=0.8)
    ax.axhline(-gate, color="0.15", ls="--", lw=0.8)
    ax.axvline(switch_index, color=OKABE_ITO["vermillion"], ls=":", lw=1.0)
    ax.set_xlabel("stream sample index")
    ax.set_ylabel(r"standardised innovation $z$")
    clean_axis(ax, grid=True)

    ax = axes[1]
    bins = np.linspace(0.0, min(12.0, float(np.percentile(scores, 99.5))), 42)
    ax.hist(scores[~labels.astype(bool)], bins=bins, density=True, histtype="step", lw=1.2, color=OKABE_ITO["blue"], label="normal")
    ax.hist(scores[labels.astype(bool)], bins=bins, density=True, histtype="step", lw=1.2, color=OKABE_ITO["vermillion"], label="fault")
    ax.axvline(gate, color="0.15", ls="--", lw=0.8)
    ax.set_xlabel(r"$|z|$")
    ax.set_ylabel("density")
    clean_axis(ax, grid=True)
    ax.legend()
    label_panels(axes)
    fig.tight_layout(w_pad=0.55)
    paths = save_figure(fig, figdir, "cwru_bearing_innovation.png")
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(_ROOT / "configs" / "cwru_bearing.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    t0 = time.time()
    data_dir = _ROOT / cfg["data_dir"]
    out_dir = _ROOT / cfg["output_dir"]
    figdir = out_dir / "figures"
    data_records = {}
    mats = {}
    for name, item in cfg["dataset"].items():
        path = data_dir / item["filename"]
        source = download_if_needed(list(item["urls"]), path)
        mat = loadmat(path)
        key, signal = find_signal(mat, cfg["signal"]["channel_suffix"])
        rpm = find_rpm(mat)
        mats[name] = {"key": key, "signal": signal, "rpm": rpm}
        data_records[name] = {
            "label": item["label"],
            "file": str(path.relative_to(_ROOT)),
            "source": source,
            "channel": key,
            "n_samples": int(signal.size),
            "rpm": rpm,
        }

    normal = mats["normal_0hp"]["signal"]
    fault = mats["inner_007_0hp"]["signal"]
    skip = int(cfg["signal"]["skip_samples"])
    train_n = int(cfg["signal"]["train_samples"])
    test_n = int(cfg["signal"]["test_samples"])
    train = normal[skip : skip + train_n]
    normal_test = normal[skip + train_n : skip + train_n + test_n]
    fault_test = fault[skip : skip + test_n]
    mean = float(np.mean(train))
    std = float(np.std(train))
    scale = max(std, 1e-12)
    train_z = (train - mean) / scale
    normal_test_z = (normal_test - mean) / scale
    fault_test_z = (fault_test - mean) / scale

    order = int(cfg["ar_monitor"]["order"])
    beta, sigma = fit_ar(train_z, order, float(cfg["ar_monitor"]["ridge"]))
    stream = np.concatenate([normal_test_z, fault_test_z])
    X, y, target_index = ar_design(stream, order)
    resid = y - X @ beta
    z = resid / sigma
    switch_index = normal_test_z.size
    labels = target_index >= switch_index
    scores = np.abs(z)
    gate = float(cfg["ar_monitor"]["gate"])
    gated = scores > gate
    normal_mask = ~labels
    fault_mask = labels
    first_fault = np.where(gated & fault_mask)[0]
    first_delay = None if first_fault.size == 0 else int(target_index[first_fault[0]] - switch_index)
    window = int(cfg["ar_monitor"]["event_window_samples"])

    metrics = {
        "name": cfg["name"],
        "dataset": data_records,
        "sample_rate_hz": int(cfg["signal"]["sample_rate_hz"]),
        "monitor": {
            "model": f"AR({order}) ridge",
            "train_samples": int(train_n),
            "test_samples_per_condition": int(test_n),
            "gate": gate,
            "innovation_sigma_train": sigma,
            "normal_false_alarm_rate": float(np.mean(gated[normal_mask])),
            "fault_detection_rate": float(np.mean(gated[fault_mask])),
            "normal_event_false_alarm_rate": event_rate(gated, labels, window, positive=False),
            "fault_event_detection_rate": event_rate(gated, labels, window, positive=True),
            "first_fault_alarm_delay_samples": first_delay,
            "first_fault_alarm_delay_s": None if first_delay is None else float(first_delay / cfg["signal"]["sample_rate_hz"]),
            "normal_median_abs_z": float(np.median(scores[normal_mask])),
            "fault_median_abs_z": float(np.median(scores[fault_mask])),
            "normal_p95_abs_z": float(np.percentile(scores[normal_mask], 95)),
            "fault_p95_abs_z": float(np.percentile(scores[fault_mask], 95)),
            "max_abs_z_fault": float(np.max(scores[fault_mask])),
            "auc_abs_z": auc_from_scores(scores, labels),
        },
        "runtime_s": float(time.time() - t0),
    }
    fig_paths = plot_results(figdir, target_index, z, labels, gate, switch_index, scores)
    metrics["figures"] = list(map(str, fig_paths))
    path = write_metrics(out_dir / "metrics.json", metrics, config=cfg, seed=int(cfg["seed"]), config_hash=config_hash(cfg))
    mon = metrics["monitor"]
    print("=" * 72)
    print("CWRU BEARING REAL-SENSOR STREAM CHECK")
    print(f"  normal channel={data_records['normal_0hp']['channel']} fault channel={data_records['inner_007_0hp']['channel']}")
    print(
        f"  FAR={mon['normal_false_alarm_rate']:.4f} detect={mon['fault_detection_rate']:.4f} "
        f"event-detect={mon['fault_event_detection_rate']:.3f} AUC={mon['auc_abs_z']:.3f}"
    )
    print(f"  first fault alarm delay={mon['first_fault_alarm_delay_samples']} samples metrics -> {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
