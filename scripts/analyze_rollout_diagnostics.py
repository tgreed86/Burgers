#!/usr/bin/env python3
"""Analyze rollout_eval.npz produced by rollout_gnn_burgers.py.

In addition to aggregate diagnostics, this script can generate per-sample
comparison figures mirroring dataset-style plots:
  - spatiotemporal.png (GT / Pred / Delta heatmaps)
  - snapshots.png (single-time overlays, one time step per subplot)
  - delta_u_distribution.png (GT and Pred delta_u histograms)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SPATIOTEMPORAL_DELTA_MODE_GLOBAL_PERCENT = "global_percent"
SPATIOTEMPORAL_DELTA_MODE_ABS_SAME_SCALE = "absolute_same_scale"
SPATIOTEMPORAL_DELTA_MODES = {
    SPATIOTEMPORAL_DELTA_MODE_GLOBAL_PERCENT,
    SPATIOTEMPORAL_DELTA_MODE_ABS_SAME_SCALE,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Burgers rollout diagnostics.")
    parser.add_argument(
        "--rollout-npz",
        type=Path,
        required=True,
        help="Path to rollout_eval.npz.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional JSON summary path. Default: <rollout-npz-dir>/rollout_diagnostics.json",
    )
    parser.add_argument(
        "--out-plot",
        type=Path,
        default=None,
        help="Optional PNG path for aggregate finite-fraction and quantile curves.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help=(
            "Directory for per-sample comparison figures "
            "(spatiotemporal/snapshots/delta_u_distribution). "
            "Default: <rollout-npz-dir>/figures"
        ),
    )
    parser.add_argument(
        "--sample-id",
        type=int,
        default=None,
        help=(
            "Optional pair index (from rollout sample_ids) for per-sample figures. "
            "If omitted, one available sample is chosen randomly."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=1234,
        help="Seed for random sample selection when --sample-id is omitted.",
    )
    parser.add_argument(
        "--num-snapshots",
        type=int,
        default=4,
        help="Number of snapshot subplots when --snapshot-steps is not provided.",
    )
    parser.add_argument(
        "--snapshot-steps",
        type=str,
        default=None,
        help=(
            "Comma-separated rollout step indices for snapshots plot "
            "(example: '0,25,50,100')."
        ),
    )
    parser.add_argument(
        "--spatiotemporal-delta-mode",
        type=str,
        default=SPATIOTEMPORAL_DELTA_MODE_GLOBAL_PERCENT,
        choices=sorted(SPATIOTEMPORAL_DELTA_MODES),
        help=(
            "Delta panel mode for spatiotemporal.png. "
            "'global_percent' uses 100*(Pred-GT)/max|GT|. "
            "'absolute_same_scale' uses |Pred-GT| with GT/pred vmin/vmax scale."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip all plot generation (aggregate + per-sample).",
    )
    return parser.parse_args()


def _nanquantile_safe(arr: np.ndarray, q: float) -> np.ndarray:
    out = np.full((arr.shape[1],), np.nan, dtype=np.float64)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        finite = col[np.isfinite(col)]
        if finite.size > 0:
            out[j] = float(np.quantile(finite, q))
    return out


def _infer_valid_steps(true_traj: np.ndarray, pred_traj: np.ndarray) -> int:
    n = int(min(true_traj.shape[0], pred_traj.shape[0]))
    if n <= 0:
        return 0

    valid_count = 0
    for i in range(n):
        row_ok = np.all(np.isfinite(true_traj[i])) and np.all(np.isfinite(pred_traj[i]))
        if row_ok:
            valid_count += 1
        else:
            break

    return max(0, valid_count - 1)


def _resolve_snapshot_steps(
    *,
    valid_steps: int,
    snapshot_steps_arg: str | None,
    num_snapshots: int,
) -> np.ndarray:
    if snapshot_steps_arg is not None and snapshot_steps_arg.strip() != "":
        raw = [s.strip() for s in snapshot_steps_arg.split(",") if s.strip() != ""]
        if len(raw) == 0:
            raise ValueError("--snapshot-steps was provided but no indices were parsed.")
        steps = np.asarray([int(s) for s in raw], dtype=np.int64)
        if np.any(steps < 0) or np.any(steps > valid_steps):
            raise ValueError(
                "--snapshot-steps contains out-of-range indices. "
                f"Valid range is [0, {valid_steps}], got {steps.tolist()}."
            )
        return np.unique(steps)

    n = int(max(1, num_snapshots))
    n = min(n, valid_steps + 1)
    return np.unique(np.linspace(0, valid_steps, n, dtype=np.int64))


def _pick_visual_sample(
    *,
    data: Mapping[str, np.ndarray],
    sample_id: int | None,
    sample_seed: int,
) -> dict[str, Any]:
    sample_ids = np.asarray(data["sample_ids"], dtype=np.int64)
    if sample_ids.size <= 0:
        raise ValueError("rollout npz contains empty sample_ids.")

    has_all = (
        "sample_pred_traj_by_sample" in data
        and "sample_true_traj_by_sample" in data
        and "sample_valid_steps" in data
    )

    if has_all:
        pred_all = np.asarray(data["sample_pred_traj_by_sample"], dtype=np.float64)
        true_all = np.asarray(data["sample_true_traj_by_sample"], dtype=np.float64)
        valid_steps_all = np.asarray(data["sample_valid_steps"], dtype=np.int64)

        if pred_all.shape[0] != sample_ids.size or true_all.shape[0] != sample_ids.size:
            raise ValueError(
                "sample_pred/true_traj_by_sample first dimension must match sample_ids size."
            )

        if sample_id is None:
            rng = np.random.default_rng(int(sample_seed))
            idx = int(rng.integers(0, sample_ids.size))
        else:
            matches = np.nonzero(sample_ids == int(sample_id))[0]
            if matches.size == 0:
                raise ValueError(
                    f"Requested --sample-id={sample_id} is not in rollout sample_ids."
                )
            idx = int(matches[0])

        x_nodes = None
        if "x_nodes" in data:
            x_nodes = np.asarray(data["x_nodes"], dtype=np.float64).reshape(-1)

        time_index = None
        if "sample_time_index" in data:
            time_index = int(np.asarray(data["sample_time_index"])[idx].item())

        global_traj_id = None
        if "sample_global_traj_id" in data:
            global_traj_id = int(np.asarray(data["sample_global_traj_id"])[idx].item())

        return {
            "sample_pair_id": int(sample_ids[idx]),
            "sample_index_in_rollout": idx,
            "pred_traj": pred_all[idx],
            "true_traj": true_all[idx],
            "valid_steps": int(valid_steps_all[idx]),
            "x_nodes": x_nodes,
            "time_index": time_index,
            "global_traj_id": global_traj_id,
        }

    # Backward-compatible fallback: only one representative sample trajectory stored.
    if "sample_pred_traj" not in data or "sample_true_traj" not in data:
        raise ValueError(
            "rollout npz does not contain per-sample trajectories required for per-sample figures."
        )

    rep_pair_id = int(np.asarray(data.get("sample_pair_id", np.array(sample_ids[0]))).item())
    if sample_id is not None and int(sample_id) != rep_pair_id:
        raise ValueError(
            "This rollout npz stores only one representative trajectory "
            f"(sample_pair_id={rep_pair_id}). Re-run rollout evaluation to store "
            "all sample trajectories."
        )

    pred_traj = np.asarray(data["sample_pred_traj"], dtype=np.float64)
    true_traj = np.asarray(data["sample_true_traj"], dtype=np.float64)
    valid_steps = _infer_valid_steps(true_traj=true_traj, pred_traj=pred_traj)

    x_nodes = None
    if "x_nodes" in data:
        x_nodes = np.asarray(data["x_nodes"], dtype=np.float64).reshape(-1)

    return {
        "sample_pair_id": rep_pair_id,
        "sample_index_in_rollout": 0,
        "pred_traj": pred_traj,
        "true_traj": true_traj,
        "valid_steps": int(valid_steps),
        "x_nodes": x_nodes,
        "time_index": None,
        "global_traj_id": None,
    }


def _write_aggregate_plot(
    *,
    out_plot: Path,
    horizon: int,
    mean_rmse: np.ndarray,
    mean_rel_l2: np.ndarray,
    rmse_q50: np.ndarray,
    rmse_q90: np.ndarray,
    rel_q50: np.ndarray,
    rel_q90: np.ndarray,
    frac_finite_rmse: np.ndarray,
    frac_finite_rel: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = np.arange(1, horizon + 1)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    ax00, ax01 = axes[0]
    ax10, ax11 = axes[1]

    ax00.plot(steps, mean_rmse, lw=2.0, color="tab:blue", label="mean")
    ax00.plot(steps, rmse_q50, lw=1.6, color="tab:blue", ls="--", label="q50")
    ax00.plot(steps, rmse_q90, lw=1.2, color="tab:blue", ls=":", label="q90")
    ax00.set_title("RMSE Curves")
    ax00.set_xlabel("step")
    ax00.set_ylabel("RMSE")
    ax00.grid(alpha=0.3)
    ax00.legend(loc="best")

    ax01.plot(steps, mean_rel_l2, lw=2.0, color="tab:orange", label="mean")
    ax01.plot(steps, rel_q50, lw=1.6, color="tab:orange", ls="--", label="q50")
    ax01.plot(steps, rel_q90, lw=1.2, color="tab:orange", ls=":", label="q90")
    ax01.set_title("Relative L2 Curves")
    ax01.set_xlabel("step")
    ax01.set_ylabel("rel-L2")
    ax01.grid(alpha=0.3)
    ax01.legend(loc="best")

    ax10.plot(steps, frac_finite_rmse, lw=2.0, color="tab:green")
    ax10.set_ylim(0.0, 1.02)
    ax10.set_title("Finite Fraction (RMSE)")
    ax10.set_xlabel("step")
    ax10.set_ylabel("fraction finite")
    ax10.grid(alpha=0.3)

    ax11.plot(steps, frac_finite_rel, lw=2.0, color="tab:purple")
    ax11.set_ylim(0.0, 1.02)
    ax11.set_title("Finite Fraction (rel-L2)")
    ax11.set_xlabel("step")
    ax11.set_ylabel("fraction finite")
    ax11.grid(alpha=0.3)

    fig.suptitle("Burgers Rollout Diagnostics", fontsize=12)
    fig.savefig(out_plot, dpi=170)
    plt.close(fig)


def _write_spatiotemporal_plot(
    *,
    out_path: Path,
    true_traj: np.ndarray,
    pred_traj: np.ndarray,
    x_nodes: np.ndarray,
    sample_pair_id: int,
    delta_mode: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    delta = pred_traj - true_traj

    finite_true = true_traj[np.isfinite(true_traj)]
    finite_pred = pred_traj[np.isfinite(pred_traj)]
    if finite_true.size == 0 or finite_pred.size == 0:
        raise ValueError("Non-finite spatiotemporal arrays for selected sample.")

    # Use GT-only limits so GT/Pred panels share the same z-scale referenced to GT.
    vmin = float(np.min(finite_true))
    vmax = float(np.max(finite_true))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError("Non-finite GT limits for spatiotemporal plot.")
    if vmax <= vmin:
        eps = max(1e-12, abs(vmin) * 1e-12)
        vmin -= eps
        vmax += eps

    if delta_mode == SPATIOTEMPORAL_DELTA_MODE_GLOBAL_PERCENT:
        # Global-percent delta: normalize by one global GT scale for this sample.
        gt_scale = float(np.max(np.abs(finite_true)))
        if not np.isfinite(gt_scale) or gt_scale <= 1e-12:
            delta_plot = np.zeros_like(delta, dtype=np.float64)
        else:
            delta_plot = (100.0 * delta) / gt_scale

        finite_delta_plot = delta_plot[np.isfinite(delta_plot)]
        dv = float(np.max(np.abs(finite_delta_plot))) if finite_delta_plot.size > 0 else 1.0
        if not np.isfinite(dv) or dv <= 0.0:
            dv = 1.0
        delta_vmin, delta_vmax = -dv, dv
        delta_cmap = "coolwarm"
        delta_title = "Global % Delta (Pred - GT)"
        delta_cbar_label = "% of max|GT u|"
    elif delta_mode == SPATIOTEMPORAL_DELTA_MODE_ABS_SAME_SCALE:
        delta_plot = np.abs(delta)
        delta_vmin, delta_vmax = vmin, vmax
        delta_cmap = "RdBu_r"
        delta_title = "Abs Delta |Pred - GT| (GT Scale)"
        delta_cbar_label = "u (GT scale)"
    else:
        raise ValueError(
            "Invalid delta_mode. "
            f"Expected one of {sorted(SPATIOTEMPORAL_DELTA_MODES)}, got '{delta_mode}'."
        )

    t_max = int(true_traj.shape[0] - 1)
    extent = [float(x_nodes[0]), float(x_nodes[-1]), 0.0, float(t_max)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2), constrained_layout=True)
    ax0, ax1, ax2 = axes

    im0 = ax0.imshow(
        true_traj,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
    )
    im1 = ax1.imshow(
        pred_traj,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
    )
    im2 = ax2.imshow(
        delta_plot,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=delta_cmap,
        vmin=delta_vmin,
        vmax=delta_vmax,
    )

    ax0.set_title("GT Spatiotemporal")
    ax1.set_title("Predicted Spatiotemporal")
    ax2.set_title(delta_title)

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("time-step")

    c0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    c1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    c2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    c0.set_label("u")
    c1.set_label("u")
    c2.set_label(delta_cbar_label)

    fig.suptitle(f"Spatiotemporal Comparison | pair_index={sample_pair_id}", fontsize=11)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _write_snapshots_plot(
    *,
    out_path: Path,
    true_traj: np.ndarray,
    pred_traj: np.ndarray,
    x_nodes: np.ndarray,
    snapshot_steps: np.ndarray,
    sample_pair_id: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = int(snapshot_steps.size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=(9.5, 2.6 * n),
        constrained_layout=True,
        sharex=True,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for i, step in enumerate(snapshot_steps.tolist()):
        ax = axes[i]
        u_true = true_traj[step]
        u_pred = pred_traj[step]

        err = u_pred - u_true
        rel_l2 = float(np.linalg.norm(err) / max(np.linalg.norm(u_true), 1e-12))

        ax.plot(x_nodes, u_true, lw=2.0, color="tab:blue", label="GT")
        ax.plot(x_nodes, u_pred, lw=1.8, color="tab:orange", ls="--", label="Pred")
        ax.set_ylabel("u")
        ax.grid(alpha=0.3)
        ax.set_title(f"step={step} | rel-L2={rel_l2:.3e}", fontsize=10)
        if i == 0:
            ax.legend(loc="best")

    axes[-1].set_xlabel("x")
    fig.suptitle(f"Snapshot Comparison | pair_index={sample_pair_id}", fontsize=11)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _write_delta_u_distribution_plot(
    *,
    out_path: Path,
    true_traj: np.ndarray,
    pred_traj: np.ndarray,
    sample_pair_id: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true_delta = (true_traj[1:] - true_traj[:-1]).reshape(-1)
    pred_delta = (pred_traj[1:] - pred_traj[:-1]).reshape(-1)

    true_delta = true_delta[np.isfinite(true_delta)]
    pred_delta = pred_delta[np.isfinite(pred_delta)]

    if true_delta.size == 0 or pred_delta.size == 0:
        raise ValueError("Cannot build delta_u distribution: empty finite arrays.")

    all_vals = np.concatenate([true_delta, pred_delta], axis=0)
    vmin = float(np.min(all_vals))
    vmax = float(np.max(all_vals))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError("Non-finite delta_u values for histogram.")
    if vmax <= vmin:
        vmax = vmin + 1e-12

    bins = np.linspace(vmin, vmax, 80)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    ax.hist(
        true_delta,
        bins=bins,
        density=True,
        alpha=0.55,
        color="tab:blue",
        label="GT delta_u",
    )
    ax.hist(
        pred_delta,
        bins=bins,
        density=True,
        alpha=0.45,
        color="tab:orange",
        label="Pred delta_u",
    )
    ax.set_title(f"Delta-u Distribution | pair_index={sample_pair_id}")
    ax.set_xlabel("delta_u")
    ax.set_ylabel("density")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if int(args.num_snapshots) < 1:
        raise ValueError(f"--num-snapshots must be >= 1, got {args.num_snapshots}.")

    with np.load(args.rollout_npz) as data_npz:
        data = {k: data_npz[k] for k in data_npz.files}

    rmse = np.asarray(data["rmse_by_sample"], dtype=np.float64)
    rel_l2 = np.asarray(data["rel_l2_by_sample"], dtype=np.float64)
    mean_rmse = np.asarray(data["mean_rmse"], dtype=np.float64)
    mean_rel_l2 = np.asarray(data["mean_rel_l2"], dtype=np.float64)
    horizon = int(np.asarray(data["horizon"]).item())
    sample_ids = np.asarray(data["sample_ids"], dtype=np.int64)

    if rmse.ndim != 2 or rel_l2.ndim != 2:
        raise ValueError("Expected rmse_by_sample and rel_l2_by_sample to be 2D arrays.")

    finite_rmse = np.isfinite(rmse)
    finite_rel = np.isfinite(rel_l2)

    frac_finite_rmse = finite_rmse.mean(axis=0)
    frac_finite_rel = finite_rel.mean(axis=0)

    rmse_q50 = _nanquantile_safe(rmse, 0.50)
    rmse_q90 = _nanquantile_safe(rmse, 0.90)
    rel_q50 = _nanquantile_safe(rel_l2, 0.50)
    rel_q90 = _nanquantile_safe(rel_l2, 0.90)

    visual = _pick_visual_sample(
        data=data,
        sample_id=args.sample_id,
        sample_seed=int(args.sample_seed),
    )

    pred_traj_full = np.asarray(visual["pred_traj"], dtype=np.float64)
    true_traj_full = np.asarray(visual["true_traj"], dtype=np.float64)
    valid_steps = int(visual["valid_steps"])

    # Keep only valid prefix [0 .. valid_steps].
    n_states_keep = int(valid_steps + 1)
    if n_states_keep < 2:
        raise ValueError(
            "Selected sample has fewer than 2 valid rollout states; cannot build figures."
        )
    pred_traj = pred_traj_full[:n_states_keep]
    true_traj = true_traj_full[:n_states_keep]

    x_nodes = visual["x_nodes"]
    if x_nodes is None:
        x_nodes = np.arange(pred_traj.shape[1], dtype=np.float64)

    snapshot_steps = _resolve_snapshot_steps(
        valid_steps=valid_steps,
        snapshot_steps_arg=args.snapshot_steps,
        num_snapshots=int(args.num_snapshots),
    )

    figures_dir = args.figures_dir or (args.rollout_npz.parent / "figures")
    spatiotemporal_path = figures_dir / "spatiotemporal.png"
    snapshots_path = figures_dir / "snapshots.png"
    delta_dist_path = figures_dir / "delta_u_distribution.png"

    summary = {
        "rollout_npz": str(args.rollout_npz),
        "num_samples": int(rmse.shape[0]),
        "horizon": int(horizon),
        "sample_ids_count": int(sample_ids.size),
        "nonfinite_rmse_count": int((~finite_rmse).sum()),
        "nonfinite_rel_l2_count": int((~finite_rel).sum()),
        "final_mean_rmse": (
            float(mean_rmse[-1]) if mean_rmse.size > 0 and np.isfinite(mean_rmse[-1]) else None
        ),
        "final_mean_rel_l2": (
            float(mean_rel_l2[-1]) if mean_rel_l2.size > 0 and np.isfinite(mean_rel_l2[-1]) else None
        ),
        "final_finite_fraction_rmse": (
            float(frac_finite_rmse[-1]) if frac_finite_rmse.size > 0 else None
        ),
        "final_finite_fraction_rel_l2": (
            float(frac_finite_rel[-1]) if frac_finite_rel.size > 0 else None
        ),
        "selected_sample": {
            "pair_index": int(visual["sample_pair_id"]),
            "index_in_rollout_sample_ids": int(visual["sample_index_in_rollout"]),
            "time_index": (None if visual["time_index"] is None else int(visual["time_index"])),
            "global_trajectory_id": (
                None if visual["global_traj_id"] is None else int(visual["global_traj_id"])
            ),
            "valid_steps": int(valid_steps),
            "snapshot_steps": snapshot_steps.tolist(),
            "spatiotemporal_delta_mode": str(args.spatiotemporal_delta_mode),
        },
    }

    out_json = args.out_json or (args.rollout_npz.parent / "rollout_diagnostics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_plot:
        out_plot = args.out_plot or (args.rollout_npz.parent / "rollout_diagnostics.png")
        _write_aggregate_plot(
            out_plot=out_plot,
            horizon=horizon,
            mean_rmse=mean_rmse,
            mean_rel_l2=mean_rel_l2,
            rmse_q50=rmse_q50,
            rmse_q90=rmse_q90,
            rel_q50=rel_q50,
            rel_q90=rel_q90,
            frac_finite_rmse=frac_finite_rmse,
            frac_finite_rel=frac_finite_rel,
        )

        _write_spatiotemporal_plot(
            out_path=spatiotemporal_path,
            true_traj=true_traj,
            pred_traj=pred_traj,
            x_nodes=x_nodes,
            sample_pair_id=int(visual["sample_pair_id"]),
            delta_mode=str(args.spatiotemporal_delta_mode),
        )
        _write_snapshots_plot(
            out_path=snapshots_path,
            true_traj=true_traj,
            pred_traj=pred_traj,
            x_nodes=x_nodes,
            snapshot_steps=snapshot_steps,
            sample_pair_id=int(visual["sample_pair_id"]),
        )
        _write_delta_u_distribution_plot(
            out_path=delta_dist_path,
            true_traj=true_traj,
            pred_traj=pred_traj,
            sample_pair_id=int(visual["sample_pair_id"]),
        )

        summary["aggregate_plot"] = str(out_plot)
        summary["sample_plots"] = {
            "spatiotemporal": str(spatiotemporal_path),
            "snapshots": str(snapshots_path),
            "delta_u_distribution": str(delta_dist_path),
        }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.no_plot:
        print(f"Saved diagnostics plot: {summary['aggregate_plot']}")
        print(f"Saved sample plot: {spatiotemporal_path}")
        print(f"Saved sample plot: {snapshots_path}")
        print(f"Saved sample plot: {delta_dist_path}")

    print(f"Saved diagnostics summary: {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
