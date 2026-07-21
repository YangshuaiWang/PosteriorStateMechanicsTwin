#!/usr/bin/env python
"""E15: sensor-calibrated covariance transport on a 3D FEM mechanics twin.

This is the mechanics counterpart of E14.  The state is a modal displacement
posterior on a clamped tetrahedral cantilever.  In every block the twin changes
both the retained modal subspace and the coefficient coordinates, and the
reference interface discrepancy is drawn from a dense, nonstationary,
component-dependent covariance that is not contained in the stationary
component-blind candidate family used for calibration.

Interface covariance candidates are ranked ONLY by commissioning sensor
prequential log-likelihood; reference displacement fields are never used for
selection.  All reported field metrics use independent held-out realisations.

The script also reports the interface projection diagnostic: how much of the
Gaussian information passed to the next block depends on the component of the
discrepancy covariance lying outside the range of the next-block basis.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from rfmdt.assimilation import GaussianPosterior, WLSAssembler, rank1_update
from rfmdt.assimilation.interface_covariance import (
    ComponentAwareInterfaceCovariance,
    StructuredInterfaceCovariance,
    candidate_grid,
    component_candidate_grid,
)
from rfmdt.assimilation.propagation import whiten_interface_rows
from rfmdt.features.elasticity3d import build_cuboid_cantilever_basis
from rfmdt.figure_style import (
    OKABE_ITO,
    clean_jcp_axis,
    label_panels,
    save_figure,
    setup_jcp_style,
)
from rfmdt.utils import config_hash, load_config, write_metrics

_COMP_INDEX = {"ux": 0, "uy": 1, "uz": 2}


# --------------------------------------------------------------------------- #
# geometry / basis
# --------------------------------------------------------------------------- #
def build_basis(cfg):
    mesh, mat = cfg["mesh"], cfg["material"]
    return build_cuboid_cantilever_basis(
        nx=int(mesh["nx"]),
        ny=int(mesh["ny"]),
        nz=int(mesh["nz"]),
        length=float(mesh["length"]),
        height=float(mesh["height"]),
        width=float(mesh["width"]),
        nu=float(mat["nu"]),
        n_modes=int(cfg["problem"]["truth_modes"]),
        density=float(mat["density"]),
    )


def free_dof_table(basis):
    """Return (coords, component index) for every free displacement dof."""
    dof = np.asarray(basis.free_dofs, dtype=int)
    node = dof // 3
    comp = dof % 3
    return basis.nodes[node], comp, node


def select_rows(basis, stride: int, components) -> np.ndarray:
    """Deterministic subsample of free-dof rows with the requested components."""
    _, comp, node = free_dof_table(basis)
    wanted = np.asarray([_COMP_INDEX[str(c)] for c in components], dtype=int)
    nodes_sorted = np.unique(node)
    keep_nodes = set(nodes_sorted[::int(stride)].tolist())
    rows = [
        i
        for i in range(comp.size)
        if int(node[i]) in keep_nodes and int(comp[i]) in wanted
    ]
    return np.asarray(rows, dtype=int)


def sensor_rows(basis, count: int, seed: int, components) -> np.ndarray:
    """Pseudo-random but reproducible sensor nodes, spread along the beam."""
    _, comp, node = free_dof_table(basis)
    rng = np.random.default_rng(int(seed))
    nodes_sorted = np.unique(node)
    chosen = rng.choice(nodes_sorted, size=int(count), replace=False)
    wanted = {_COMP_INDEX[str(c)] for c in components}
    rows = [
        i
        for i in range(comp.size)
        if int(node[i]) in set(chosen.tolist()) and int(comp[i]) in wanted
    ]
    return np.asarray(sorted(rows), dtype=int)


# --------------------------------------------------------------------------- #
# reference discrepancy covariance (outside the candidate family)
# --------------------------------------------------------------------------- #
def spatial_covariance(cfg, coords, comps) -> np.ndarray:
    spec = cfg["problem"]["true_covariance"]
    coords = np.asarray(coords, float)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))

    ell = float(spec["length_scale"])
    scaled = np.sqrt(3.0) * dist / ell
    matern = (1.0 + scaled) * np.exp(-scaled)

    # nonstationary amplitude ramp along the beam axis
    axis = coords[:, 0]
    span = max(float(axis.max() - axis.min()), 1e-12)
    ramp = (axis - axis.min()) / span
    strength = float(spec["nonstationary_strength"])
    amplitude = float(spec["corr_sigma"]) * (1.0 - 0.5 * strength + strength * ramp)

    # component-dependent scaling -> component-blind RBF candidates cannot match
    cscale = np.asarray(spec["component_scales"], float)[np.asarray(comps, int)]
    amplitude = amplitude * cscale

    cov = np.outer(amplitude, amplitude) * matern

    centre = np.asarray(spec["local_centre"], float)
    width = float(spec["local_width"])
    d2 = np.sum((coords - centre[None, :]) ** 2, axis=1)
    local = np.exp(-0.5 * d2 / (width * width)) * cscale
    cov = cov + float(spec["local_sigma"]) ** 2 * np.outer(local, local)

    cov = cov + float(spec["diag_sigma"]) ** 2 * np.eye(coords.shape[0])
    return 0.5 * (cov + cov.T)


def band_limited_truth_covariance(cfg, coords, comps, Psi):
    """Project the spatial discrepancy onto the always-retained modal band.

    The reference discrepancy is deliberately band-limited to the modal subspace
    that the online twin always retains.  This isolates the question under test
    -- misspecification of the *interface covariance model* -- from modal
    truncation error, which is a separate error source studied in Section 4.4.
    The resulting covariance is still dense, nonstationary and
    component-dependent, so it remains outside the stationary component-blind
    candidate family used for calibration.

    Returns ``(Q_band, chol_modal, Psi)`` where increments are drawn as
    ``Psi @ (chol_modal @ xi)``.
    """
    Q = spatial_covariance(cfg, coords, comps)
    pinv = np.linalg.pinv(Psi)                     # (n_band, m_I)
    lam = pinv @ Q @ pinv.T
    lam = 0.5 * (lam + lam.T)
    # symmetric PSD repair against round-off, then factor
    w, V = np.linalg.eigh(lam)
    w = np.clip(w, 0.0, None)
    lam = (V * w) @ V.T
    chol_modal = V * np.sqrt(w)                    # lam == chol_modal @ chol_modal.T
    Q_band = Psi @ lam @ Psi.T
    return 0.5 * (Q_band + Q_band.T), chol_modal, Psi


# --------------------------------------------------------------------------- #
# blockwise representation: cycling mode banks + per-block coefficient rotation
# --------------------------------------------------------------------------- #
def mode_banks(cfg):
    ecfg = cfg["engine"]
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    m = int(ecfg["M"])
    low_count = int(ecfg["low_modes"])
    low = np.arange(low_count, dtype=int)
    pool = np.arange(low_count, int(ecfg["mode_pool_max"]), dtype=int)
    high_count = m - low_count
    stride = int(ecfg["mode_stride"])
    banks = []
    for block in range(len(edges) - 1):
        start = (stride * block) % pool.size
        high = pool[(start + np.arange(high_count)) % pool.size]
        banks.append(np.sort(np.concatenate([low, high])))
    return banks


def block_rotations(cfg, banks):
    rotations = []
    for block, bank in enumerate(banks):
        rng = np.random.default_rng(int(cfg["engine"]["rotation_seed"]) + block)
        q, r = np.linalg.qr(rng.normal(size=(bank.size, bank.size)))
        q = q @ np.diag(np.where(np.diag(r) >= 0.0, 1.0, -1.0))
        rotations.append(q)
    return rotations


@dataclass
class ModalFeatures:
    """Rotated, mode-banked FEM modal basis anchored at t0."""

    modes: np.ndarray          # (n_free, n_truth_modes)
    eigvals: np.ndarray        # (n_truth_modes,)
    bank: np.ndarray           # (M,) mode indices retained in this block
    rotation: np.ndarray       # (M, M)
    young: float
    t0: float

    @property
    def M(self) -> int:
        return int(self.bank.size)

    def rows(self, row_ids: np.ndarray, t: float) -> np.ndarray:
        omega = np.sqrt(np.maximum(self.young * self.eigvals[self.bank], 0.0))
        base = self.modes[np.asarray(row_ids, int)][:, self.bank]
        return (base * np.cos(omega * (float(t) - self.t0))[None, :]) @ self.rotation


def feature_factory(cfg, basis):
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    banks = mode_banks(cfg)
    rotations = block_rotations(cfg, banks)
    young = float(cfg["material"]["young_true"])

    def factory(block: int) -> ModalFeatures:
        return ModalFeatures(
            modes=basis.modes,
            eigvals=basis.eigvals,
            bank=banks[block],
            rotation=rotations[block],
            young=young,
            t0=float(edges[block]),
        )

    return factory, banks


# --------------------------------------------------------------------------- #
# reference response
# --------------------------------------------------------------------------- #
@dataclass
class BlockwiseModalTruth:
    modes: np.ndarray
    eigvals: np.ndarray
    edges: np.ndarray
    young: float
    coefficients: np.ndarray   # (n_blocks, n_truth_modes)

    def block_of(self, t: float) -> int:
        idx = int(np.searchsorted(self.edges, float(t), side="right") - 1)
        return int(np.clip(idx, 0, len(self.edges) - 2))

    def displacement(self, row_ids: np.ndarray, t: float) -> np.ndarray:
        n = self.block_of(t)
        omega = np.sqrt(np.maximum(self.young * self.eigvals, 0.0))
        phase = np.cos(omega * (float(t) - self.edges[n]))
        return self.modes[np.asarray(row_ids, int)] @ (self.coefficients[n] * phase)


def make_truth(cfg, basis, iface_rows, band, rng) -> BlockwiseModalTruth:
    """``band`` is the ``(Psi_band, chol_modal)`` pair from
    :func:`band_limited_truth_covariance`."""
    Psi_band, chol_modal = band
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    young = float(cfg["material"]["young_true"])
    n_modes = int(cfg["problem"]["truth_modes"])
    n_blocks = len(edges) - 1

    coeffs = np.zeros((n_blocks, n_modes), float)
    raw = np.asarray(cfg["problem"]["modal_coeffs"], float)
    coeffs[0, : raw.size] = raw

    # interface-row modal matrix at each block anchor (cos(0) = 1)
    Phi_iface = basis.modes[iface_rows]                       # (m_I, n_modes)
    omega = np.sqrt(np.maximum(young * basis.eigvals, 0.0))

    for n in range(1, n_blocks):
        dt = float(edges[n] - edges[n - 1])
        carried = coeffs[n - 1] * np.cos(omega * dt)
        increment = Psi_band @ (chol_modal @ rng.normal(size=chol_modal.shape[1]))
        target = Phi_iface @ carried + increment
        coeffs[n] = np.linalg.lstsq(Phi_iface, target, rcond=1.0e-10)[0]

    return BlockwiseModalTruth(
        modes=basis.modes, eigvals=basis.eigvals, edges=edges, young=young, coefficients=coeffs
    )


def block_times(edges, offsets):
    return [
        [float(edges[n] + off) for off in offsets] for n in range(len(edges) - 1)
    ]


def sample_sensors(truth, rows, times_per_block, noise, rng):
    """Return per-block lists of (row_id, time, y, sigma)."""
    out = []
    for times in times_per_block:
        recs = []
        for t in times:
            clean = truth.displacement(rows, t)
            noisy = clean + rng.normal(0.0, noise, clean.size)
            for k, row in enumerate(rows):
                recs.append((int(row), float(t), float(noisy[k]), float(noise)))
        out.append(recs)
    return out


# --------------------------------------------------------------------------- #
# recursion
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    posts: list
    feats: list
    loglik: float
    innov: list


def run_twin(cfg, basis, factory, iface_rows, iface_points, covariance, truth, blocks,
             iface_comps=None):
    edges = np.asarray(cfg["problem"]["block_edges"], float)
    lam = float(cfg["engine"]["lam"])
    ic_sigma = float(cfg["engine"]["ic_sigma"])
    n_blocks = len(edges) - 1

    posts, feats_all, innov = [], [], []
    loglik = 0.0
    post = None
    feats_prev = None

    for n in range(n_blocks):
        feats = factory(n)
        asm = WLSAssembler(feats.M)
        if n == 0:
            Phi_ic = feats.rows(iface_rows, float(edges[0]))
            u0 = truth.displacement(iface_rows, float(edges[0]))
            asm.add(Phi_ic, u0, ic_sigma, tag="ic")
        else:
            t_iface = float(edges[n])
            Phi_curr = feats_prev.rows(iface_rows, t_iface)
            Phi_next = feats.rows(iface_rows, t_iface)
            u_bar = Phi_curr @ post.mu
            A_ic, b_ic = whiten_interface_rows(
                post, Phi_curr, Phi_next, u_bar, iface_points, covariance,
                components=iface_comps,
            )
            asm.add(A_ic, b_ic, sigma=1.0, tag="propagated_ic")
        asm.add_tikhonov(lam)
        post = asm.solve()

        for row, t, y, sigma in blocks[n]:
            a = feats.rows(np.array([row]), t).ravel()
            res = rank1_update(post, a, y, sigma, gate=None)
            loglik += res.log_pred
            innov.append({"block": n, "t": t, "z": res.z, "s2": res.s2})

        posts.append(post)
        feats_all.append(feats)
        feats_prev = feats

    return RunResult(posts=posts, feats=feats_all, loglik=loglik, innov=innov)


def field_metrics(cfg, run, truth, query_rows, query_times_per_block):
    means, stds, refs = [], [], []
    for n, times in enumerate(query_times_per_block):
        post, feats = run.posts[n], run.feats[n]
        for t in times:
            Phi = feats.rows(query_rows, t)
            m, v = post.predict(Phi)
            means.append(m)
            stds.append(np.sqrt(np.maximum(v, 1e-30)))
            refs.append(truth.displacement(query_rows, t))
    mean = np.concatenate(means)
    std = np.concatenate(stds)
    ref = np.concatenate(refs)
    err = ref - mean
    z = err / std
    nlpd = 0.5 * np.log(2.0 * np.pi * std**2) + 0.5 * z**2
    zz = np.asarray([r["z"] for r in run.innov], float)
    return {
        "relative_l2": float(np.linalg.norm(err) / np.linalg.norm(ref)),
        "coverage_95": float(np.mean(np.abs(z) <= norm.ppf(0.975))),
        "nlpd": float(np.mean(nlpd)),
        "mean_interval_halfwidth": float(np.mean(norm.ppf(0.975) * std)),
        "innovation_std": float(np.std(zz)),
        "loglik": float(run.loglik),
    }


# --------------------------------------------------------------------------- #
# interface projection diagnostic (does out-of-range discrepancy matter?)
# --------------------------------------------------------------------------- #
def projection_diagnostic(post, Phi_curr, Phi_next, points, structured):
    """Relative change in transferred Gaussian information when the discrepancy
    covariance is replaced by its projection onto range(Phi_next)."""
    U = structured.lowrank_factor(points)
    d2 = structured.diag_sigma ** 2
    B = Phi_curr @ post.Sigma @ Phi_curr.T
    Q = d2 * np.eye(points.shape[0]) + U @ U.T

    Qb, _ = np.linalg.qr(Phi_next)                 # orthonormal basis of range(Phi_next)
    P = Qb @ Qb.T
    Q_proj = P @ Q @ P
    # keep the floor so the projected model stays positive definite
    Q_proj = Q_proj + d2 * (np.eye(points.shape[0]) - P)

    info_full = Phi_next.T @ np.linalg.solve(B + Q, Phi_next)
    info_proj = Phi_next.T @ np.linalg.solve(B + Q_proj, Phi_next)
    denom = np.linalg.norm(info_full, "fro")
    return float(np.linalg.norm(info_full - info_proj, "fro") / max(denom, 1e-300))


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def covariance_candidates(cfg):
    ccfg = cfg["calibration"]
    scalar = [
        StructuredInterfaceCovariance(diag_sigma=float(v)) for v in ccfg["scalar_sigmas"]
    ]
    structured = candidate_grid(
        ccfg["diag_sigmas"], ccfg["corr_sigmas"], ccfg["length_scales"], ccfg["ranks"]
    )
    component = component_candidate_grid(
        ccfg["diag_sigmas"], ccfg["corr_sigmas"], ccfg["length_scales"], ccfg["ranks"],
        ccfg["component_scale_patterns"],
    )
    return (
        scalar,
        [c for c in structured if c.corr_sigma > 0.0],
        component,
    )


def aggregate(records):
    return {
        key: {
            "mean": float(np.mean([r[key] for r in records])),
            "std": float(np.std([r[key] for r in records], ddof=1)) if len(records) > 1 else 0.0,
        }
        for key in records[0]
    }


def candidate_record(item):
    if isinstance(item, ComponentAwareInterfaceCovariance):
        return {
            "label": item.label,
            "diag_sigma": item.diag_sigma,
            "corr_sigma": item.corr_sigma,
            "length_scale": item.length_scale,
            "rank": int(item.rank),
            "component_scales": [float(s) for s in item.component_scales],
        }
    if isinstance(item, StructuredInterfaceCovariance):
        return {
            "label": item.label,
            "diag_sigma": item.diag_sigma,
            "corr_sigma": item.corr_sigma,
            "length_scale": item.length_scale,
            "rank": int(item.rank),
        }
    return {"label": "dense nonstationary component-dependent oracle"}


def plot_results(figdir, summary):
    font_scale = 6.0 / 5.0
    setup_jcp_style(font_scale=font_scale)
    keys = ["fixed_scalar", "calibrated_scalar", "calibrated_structured", "component_aware", "dense_oracle"]
    labels = ["fixed\nscalar", "calibrated\nscalar", "calibrated\nstructured", "component\naware", "dense\noracle"]
    panels = [
        ("coverage_95", "empirical 95% coverage", 0.95),
        ("nlpd", "field NLPD", None),
        ("relative_l2", "relative $L^2$ error", None),
        ("innovation_std", "innovation standard deviation", 1.0),
    ]
    colors = [OKABE_ITO["gray"], OKABE_ITO["orange"], OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["green"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.6), constrained_layout=True)
    for ax, (metric, ylabel, reference) in zip(axes.ravel(), panels):
        means = [summary[k][metric]["mean"] for k in keys]
        errors = [summary[k][metric]["std"] for k in keys]
        xpos = np.arange(len(keys))
        ax.bar(
            xpos, means, yerr=errors, color=colors, edgecolor="0.20", linewidth=0.5,
            capsize=3.0, error_kw={"elinewidth": 1.0, "capthick": 1.0}, alpha=0.92,
        )
        if reference is not None:
            ax.axhline(reference, color="0.20", linestyle="--", linewidth=1.0)
        ax.set_xticks(xpos, labels)
        ax.set_ylabel(ylabel)
        ax.margins(x=0.06)
        clean_jcp_axis(ax)
    label_panels(axes.ravel(), labels=["(a)", "(b)", "(c)", "(d)"], fontsize=10.5 * font_scale)
    fig.align_ylabels(axes[:, 0])
    save_figure(fig, figdir, "F16_mechanics_handoff_stress.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=os.path.join(_ROOT, "configs", "e15_mechanics_handoff.yaml")
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])

    basis = build_basis(cfg)
    coords_all, comps_all, _ = free_dof_table(basis)

    iface_rows = select_rows(
        basis, int(cfg["engine"]["interface_stride"]), cfg["engine"]["interface_components"]
    )
    iface_points = coords_all[iface_rows]
    iface_comps = comps_all[iface_rows]

    query_rows = select_rows(basis, int(cfg["data"]["query_stride"]), ["ux", "uy", "uz"])

    comm_rows = sensor_rows(
        basis,
        int(cfg["data"]["commissioning_sensor_count"]),
        int(cfg["data"]["commissioning_sensor_seed"]),
        cfg["data"]["commissioning_components"],
    )
    online_rows = sensor_rows(
        basis,
        int(cfg["data"]["online_sensor_count"]),
        int(cfg["data"]["online_sensor_seed"]),
        cfg["data"]["online_components"],
    )

    edges = np.asarray(cfg["problem"]["block_edges"], float)
    comm_times = block_times(edges, cfg["data"]["commissioning_offsets"])
    online_times = block_times(edges, cfg["data"]["online_offsets"])
    query_times = block_times(edges, cfg["data"]["query_offsets"])

    # Reference discrepancy: band-limited to the always-retained modal subspace.
    n_band = int(cfg["engine"].get("discrepancy_band", cfg["engine"]["low_modes"]))
    Psi_band = basis.modes[iface_rows][:, :n_band]
    Q_band, chol_modal, _ = band_limited_truth_covariance(
        cfg, iface_points, iface_comps, Psi_band
    )
    band = (Psi_band, chol_modal)
    # The transport oracle is the generating covariance plus a minimal positive
    # floor, which is required for a valid (positive-definite) Gaussian handoff.
    oracle_floor = float(cfg["problem"]["true_covariance"]["diag_sigma"])
    dense_oracle = Q_band + oracle_floor**2 * np.eye(iface_rows.size)

    factory, banks = feature_factory(cfg, basis)
    noise = float(cfg["data"]["noise"])

    n_comm = 1 if args.smoke else int(cfg["data"]["commissioning_realisations"])
    n_test = 3 if args.smoke else int(cfg["data"]["test_realisations"])

    commissioning = []
    for i in range(n_comm):
        rng = np.random.default_rng(seed + 1000 + i)
        truth = make_truth(cfg, basis, iface_rows, band, rng)
        blocks = sample_sensors(truth, comm_rows, comm_times, noise, rng)
        commissioning.append((truth, blocks))

    scalar_grid, structured_grid, component_grid = covariance_candidates(cfg)
    if args.smoke:
        scalar_grid = scalar_grid[:3]
        structured_grid = structured_grid[:: max(1, len(structured_grid) // 6)][:6]
        component_grid = component_grid[:: max(1, len(component_grid) // 6)][:6]

    def score(candidate):
        total = 0.0
        for truth, blocks in commissioning:
            run = run_twin(
                cfg, basis, factory, iface_rows, iface_points, candidate, truth, blocks,
                iface_comps=iface_comps,
            )
            total += run.loglik
        return total

    scalar_scores = sorted(
        ((score(c), c) for c in scalar_grid), key=lambda p: -p[0]
    )
    structured_scores = sorted(
        ((score(c), c) for c in structured_grid), key=lambda p: -p[0]
    )
    component_scores = sorted(
        ((score(c), c) for c in component_grid), key=lambda p: -p[0]
    )
    best_scalar = scalar_scores[0][1]
    best_structured = structured_scores[0][1]
    best_component = component_scores[0][1]

    methods = {
        "fixed_scalar": StructuredInterfaceCovariance(
            diag_sigma=float(cfg["calibration"]["fixed_scalar"])
        ),
        "calibrated_scalar": best_scalar,
        "calibrated_structured": best_structured,
        "component_aware": best_component,
        "dense_oracle": dense_oracle,
    }

    raw = {k: [] for k in methods}
    for run_id in range(n_test):
        rng = np.random.default_rng(seed + 10000 + run_id)
        truth = make_truth(cfg, basis, iface_rows, band, rng)
        blocks = sample_sensors(truth, online_rows, online_times, noise, rng)
        for key, covariance in methods.items():
            run = run_twin(
                cfg, basis, factory, iface_rows, iface_points, covariance, truth, blocks,
                iface_comps=iface_comps,
            )
            raw[key].append(field_metrics(cfg, run, truth, query_rows, query_times))

    summary = {k: aggregate(v) for k, v in raw.items()}

    # paired comparisons and residual-gap accounting
    s = raw["calibrated_structured"]
    a_ = raw["component_aware"]
    c = raw["calibrated_scalar"]
    o = raw["dense_oracle"]
    mean_nlpd = {k: float(np.mean([r["nlpd"] for r in raw[k]])) for k in raw}
    gap_struct = mean_nlpd["calibrated_structured"] - mean_nlpd["dense_oracle"]
    gap_comp = mean_nlpd["component_aware"] - mean_nlpd["dense_oracle"]
    paired = {
        "nlpd_wins_vs_scalar": int(sum(1 for x, y in zip(s, c) if x["nlpd"] < y["nlpd"])),
        "l2_wins_vs_scalar": int(sum(1 for x, y in zip(s, c) if x["relative_l2"] < y["relative_l2"])),
        "component_nlpd_wins_vs_structured": int(sum(1 for x, y in zip(a_, s) if x["nlpd"] < y["nlpd"])),
        "component_l2_wins_vs_structured": int(sum(1 for x, y in zip(a_, s) if x["relative_l2"] < y["relative_l2"])),
        "n_realisations": len(s),
        "mean_nlpd_gap_to_oracle": gap_struct,
        "mean_nlpd_gap_scalar_to_oracle": mean_nlpd["calibrated_scalar"] - mean_nlpd["dense_oracle"],
        "mean_nlpd_gap_component_to_oracle": gap_comp,
        "component_fraction_of_gap_closed": float(1.0 - gap_comp / gap_struct) if gap_struct != 0 else 0.0,
    }

    # interface projection diagnostic on the first held-out realisation
    rng = np.random.default_rng(seed + 10000)
    truth = make_truth(cfg, basis, iface_rows, band, rng)
    blocks = sample_sensors(truth, online_rows, online_times, noise, rng)
    diag_run = run_twin(
        cfg, basis, factory, iface_rows, iface_points, best_structured, truth, blocks,
        iface_comps=iface_comps,
    )
    proj_errors = []
    for n in range(1, len(edges) - 1):
        t_iface = float(edges[n])
        f_prev, f_next = diag_run.feats[n - 1], diag_run.feats[n]
        proj_errors.append(
            projection_diagnostic(
                diag_run.posts[n - 1],
                f_prev.rows(iface_rows, t_iface),
                f_next.rows(iface_rows, t_iface),
                iface_points,
                best_structured,
            )
        )

    overlaps = [
        len(set(a.tolist()) & set(b.tolist())) / len(set(a.tolist()) | set(b.tolist()))
        for a, b in zip(banks[:-1], banks[1:])
    ]

    out = os.path.join(_ROOT, cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    plot_results(os.path.join(out, "figures"), summary)

    metrics = {
        "selection_uses_reference_field": False,
        "truth_covariance_in_candidate_family": False,
        "representation_changes_between_blocks": True,
        "problem": "3D tetrahedral cantilever, modal displacement posterior",
        "mesh": {
            "n_nodes": int(basis.nodes.shape[0]),
            "n_elements": int(basis.elements.shape[0]),
            "n_free_dofs": int(basis.n_free),
        },
        "representation": {
            "truth_modes": int(cfg["problem"]["truth_modes"]),
            "twin_modes": int(cfg["engine"]["M"]),
            "mean_consecutive_jaccard": float(np.mean(overlaps)),
            "coefficient_rotation_changes_each_block": True,
            "block_mode_banks": [b.astype(int).tolist() for b in banks],
        },
        "interface": {
            "n_interface_rows": int(iface_rows.size),
            "components": list(cfg["engine"]["interface_components"]),
            "projection_diagnostic_rel_info_change": {
                "per_block": [float(v) for v in proj_errors],
                "max": float(np.max(proj_errors)) if proj_errors else 0.0,
                "mean": float(np.mean(proj_errors)) if proj_errors else 0.0,
            },
        },
        "sensors": {
            "commissioning_rows": int(comm_rows.size),
            "online_rows": int(online_rows.size),
            "query_rows": int(query_rows.size),
            "noise": noise,
        },
        "commissioning_realisations": n_comm,
        "heldout_realisations": n_test,
        "selected_scalar": candidate_record(best_scalar),
        "selected_structured": candidate_record(best_structured),
        "selected_component_aware": candidate_record(best_component),
        "component_generating_scales": [
            float(s) for s in cfg["problem"]["true_covariance"]["component_scales"]
        ],
        "scalar_scores": [
            {**candidate_record(c), "loglik": float(v)} for v, c in scalar_scores
        ],
        "structured_top10": [
            {**candidate_record(c), "loglik": float(v)} for v, c in structured_scores[:10]
        ],
        "component_top10": [
            {**candidate_record(c), "loglik": float(v)} for v, c in component_scores[:10]
        ],
        "summary": summary,
        "paired": paired,
        "per_realisation": raw,
    }
    path = write_metrics(
        os.path.join(out, "metrics.json"),
        metrics,
        config=cfg,
        seed=seed,
        config_hash=config_hash(cfg),
    )

    print("E15 mechanics representation-changing covariance transport")
    print(f"  mesh                : {basis.nodes.shape[0]} nodes, {basis.n_free} free dofs")
    print(f"  interface rows      : {iface_rows.size}")
    print(f"  mean Jaccard overlap: {np.mean(overlaps):.3f}")
    print(f"  selected scalar     : {best_scalar.label}")
    print(f"  selected structured : {best_structured.label}")
    print(f"  selected component  : {best_component.label}")
    print(f"  generating scales   : {cfg['problem']['true_covariance']['component_scales']}")
    for key, values in summary.items():
        print(
            f"  {key:22s} coverage={values['coverage_95']['mean']:.3f} "
            f"NLPD={values['nlpd']['mean']:.3f} relL2={values['relative_l2']['mean']:.4f} "
            f"innov_std={values['innovation_std']['mean']:.3f}"
        )
    print(f"  paired NLPD wins vs scalar          : {paired['nlpd_wins_vs_scalar']}/{paired['n_realisations']}")
    print(f"  component NLPD wins vs structured    : {paired['component_nlpd_wins_vs_structured']}/{paired['n_realisations']}")
    print(f"  mean NLPD gap struct->oracle         : {paired['mean_nlpd_gap_to_oracle']:.4f}")
    print(f"  mean NLPD gap component->oracle      : {paired['mean_nlpd_gap_component_to_oracle']:.4f}")
    print(f"  fraction of struct-oracle gap closed : {paired['component_fraction_of_gap_closed']:.3f}")
    if proj_errors:
        print(f"  interface projection diag  : max {np.max(proj_errors):.3e}, mean {np.mean(proj_errors):.3e}")
    print(f"  metrics -> {path}")


if __name__ == "__main__":
    main()
