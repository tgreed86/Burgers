#!/usr/bin/env python3
"""Diagnose advection-input normalization behavior for Burgers GNN runs.

This script helps answer whether advection normalization ranges fitted at
training time (adv_min/adv_max) are representative of the states seen later
during rollout/evaluation.

It reports:
1) Per-split advection stats on dataset pair states (u_t from x_full).
2) Optional advection stats on compare-rollout trajectories
   (true and GNN-predicted states from gnn_vs_godunov_eval.npz).
3) Normalized-value coverage, including fraction outside [-1, 1] before clip.
4) Optional diagnostic plots (histograms and out-of-range fraction bars).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from burgers_data import filter_burgers_dataset_by_regime, load_burgers_dataset
from gnn_burgers import build_batched_edge_index, resolve_device, save_json
from physics_inputs import PhysicsInputConfig, compute_adv_input_channel_1d, resolve_physics_input_cfg

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diagnose Burgers advection normalization coverage.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoint_best.pt or checkpoint_last.pt.",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional dataset path override (defaults to checkpoint config).",
    )
    p.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma-separated splits to analyze (subset of train,val,test).",
    )
    p.add_argument(
        "--batch-size-states",
        type=int,
        default=64,
        help="Number of states per batched advection-eval call.",
    )
    p.add_argument(
        "--max-states-per-split",
        type=int,
        default=0,
        help=(
            "Optional cap on number of pair states analyzed per split "
            "(0 means use all)."
        ),
    )
    p.add_argument(
        "--state-sample-seed",
        type=int,
        default=1234,
        help="Seed used when --max-states-per-split subsampling is active.",
    )
    p.add_argument(
        "--compare-npz",
        type=Path,
        default=None,
        help=(
            "Optional gnn_vs_godunov_eval.npz path. If omitted and "
            "<checkpoint_dir>/gnn_vs_godunov_eval.npz exists, it is used."
        ),
    )
    p.add_argument(
        "--skip-compare-npz",
        action="store_true",
        help="Disable compare-rollout trajectory diagnostics.",
    )
    p.add_argument(
        "--max-rollout-steps",
        type=int,
        default=0,
        help="Optional cap on rollout steps analyzed from compare npz (0 means all).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for advection computations: auto | cpu | cuda | mps.",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output JSON path. Default: <checkpoint_dir>/adv_norm_diagnostics.json",
    )
    p.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Directory for diagnostic plots. Default: <checkpoint_dir>/adv_norm_plots",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable plot generation and only write JSON.",
    )
    p.add_argument(
        "--hist-bins",
        type=int,
        default=120,
        help="Histogram bin count for distribution plots.",
    )
    return p.parse_args()


def _parse_splits(raw: str) -> List[str]:
    items = [s.strip().lower() for s in str(raw).split(",") if s.strip()]
    if len(items) == 0:
        raise ValueError("--splits resolved to empty list.")
    bad = [s for s in items if s not in SPLITS]
    if bad:
        raise ValueError(f"Unknown split(s) in --splits: {bad}. Valid: {list(SPLITS)}.")
    # preserve order, remove duplicates
    out: List[str] = []
    seen = set()
    for s in items:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def _load_data_source_from_cfg(
    data_cfg: Mapping[str, Any],
    *,
    override_data_dir: Path | None,
) -> Tuple[Path, str, Dict[str, Any]]:
    source_format = str(data_cfg.get("source_format", "auto")).strip().lower()
    data_dir = Path(data_cfg.get("data_dir", "data/burgers_1d_dataset_v1/burgers_data"))
    if "wenoa_pt_path" in data_cfg:
        data_dir = Path(data_cfg["wenoa_pt_path"])
    if override_data_dir is not None:
        data_dir = Path(override_data_dir)

    source_options: Dict[str, Any] = {}
    if "wenoa_split_fractions" in data_cfg:
        source_options["split_fractions"] = data_cfg["wenoa_split_fractions"]
    if "wenoa_split_seed" in data_cfg:
        source_options["split_seed"] = int(data_cfg["wenoa_split_seed"])
    if "wenoa_nu" in data_cfg:
        source_options["nu_value"] = float(data_cfg["wenoa_nu"])
    if "wenoa_split_paths" in data_cfg:
        source_options["split_paths"] = data_cfg["wenoa_split_paths"]

    return data_dir, source_format, source_options


def _stats_1d(arr: np.ndarray) -> Dict[str, Any]:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    total = int(x.size)
    finite = x[np.isfinite(x)]
    out: Dict[str, Any] = {
        "count": total,
        "finite_count": int(finite.size),
        "finite_fraction": (float(finite.size) / float(total)) if total > 0 else None,
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
        "q01": None,
        "q05": None,
        "q50": None,
        "q95": None,
        "q99": None,
    }
    if finite.size == 0:
        return out
    out["min"] = float(np.min(finite))
    out["max"] = float(np.max(finite))
    out["mean"] = float(np.mean(finite))
    out["std"] = float(np.std(finite))
    out["q01"] = float(np.quantile(finite, 0.01))
    out["q05"] = float(np.quantile(finite, 0.05))
    out["q50"] = float(np.quantile(finite, 0.50))
    out["q95"] = float(np.quantile(finite, 0.95))
    out["q99"] = float(np.quantile(finite, 0.99))
    return out


def _normalize_minus1_1(
    x: np.ndarray,
    *,
    x_min: float,
    x_max: float,
    clip: bool,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    denom = float(x_max) - float(x_min)
    if abs(denom) <= float(eps):
        pre = np.zeros_like(arr)
    else:
        pre = (2.0 * (arr - float(x_min)) / denom) - 1.0
    post = np.clip(pre, -1.0, 1.0) if clip else pre.copy()
    return pre, post


def _normalize_report(raw_adv: np.ndarray, physics_cfg: PhysicsInputConfig) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": bool(physics_cfg.normalize_adv_to_minus1_1),
        "available": False,
        "clip": bool(physics_cfg.normalize_adv_clip),
        "adv_min": None if physics_cfg.adv_min is None else float(physics_cfg.adv_min),
        "adv_max": None if physics_cfg.adv_max is None else float(physics_cfg.adv_max),
        "preclip_stats": None,
        "postclip_stats": None,
        "preclip_fraction_lt_minus1": None,
        "preclip_fraction_gt_plus1": None,
        "preclip_fraction_outside_minus1_1": None,
        "raw_fraction_within_adv_minmax": None,
    }
    if not physics_cfg.normalize_adv_to_minus1_1:
        return out
    if physics_cfg.adv_min is None or physics_cfg.adv_max is None:
        return out

    pre, post = _normalize_minus1_1(
        raw_adv,
        x_min=float(physics_cfg.adv_min),
        x_max=float(physics_cfg.adv_max),
        clip=bool(physics_cfg.normalize_adv_clip),
    )
    finite_raw = np.asarray(raw_adv, dtype=np.float64).reshape(-1)
    finite_raw = finite_raw[np.isfinite(finite_raw)]

    out["available"] = True
    out["preclip_stats"] = _stats_1d(pre)
    out["postclip_stats"] = _stats_1d(post)
    if pre.size > 0:
        out["preclip_fraction_lt_minus1"] = float(np.mean(pre < -1.0))
        out["preclip_fraction_gt_plus1"] = float(np.mean(pre > 1.0))
        out["preclip_fraction_outside_minus1_1"] = float(np.mean(np.abs(pre) > 1.0))
    if finite_raw.size > 0:
        mn = float(physics_cfg.adv_min)
        mx = float(physics_cfg.adv_max)
        out["raw_fraction_within_adv_minmax"] = float(np.mean((finite_raw >= mn) & (finite_raw <= mx)))
    return out


def _compute_adv_from_states(
    *,
    states_batched: torch.Tensor,  # [S,N,1]
    edge_index: torch.Tensor,      # [2,E]
    edge_attr: torch.Tensor,       # [E,D]
    dt: float,
    dx: float,
    physics_cfg: PhysicsInputConfig,
    step_k: int,
    batch_size_states: int,
    device: torch.device,
) -> np.ndarray:
    if states_batched.ndim != 3 or states_batched.shape[-1] != 1:
        raise ValueError(
            "states_batched must have shape [S,N,1], got "
            f"{tuple(states_batched.shape)}."
        )
    s = int(states_batched.shape[0])
    n_nodes = int(states_batched.shape[1])
    if s <= 0:
        return np.empty((0,), dtype=np.float64)
    if batch_size_states <= 0:
        raise ValueError(f"batch_size_states must be > 0, got {batch_size_states}.")

    edge_index_cpu = edge_index.detach().cpu()
    edge_attr_cpu = edge_attr.detach().cpu()
    out_chunks: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, s, batch_size_states):
            end = min(start + batch_size_states, s)
            chunk = states_batched[start:end].to(device=device, dtype=torch.float32)
            bsz = int(chunk.shape[0])
            x_state_flat = chunk.reshape(bsz * n_nodes, 1)

            ei_batched = build_batched_edge_index(
                edge_index=edge_index_cpu,
                num_nodes=n_nodes,
                batch_size=bsz,
                device=device,
            )
            ea_batched = edge_attr_cpu.to(device=device, dtype=x_state_flat.dtype).repeat(bsz, 1)

            adv_flat = compute_adv_input_channel_1d(
                x_state=x_state_flat,
                edge_index=ei_batched,
                edge_attr=ea_batched,
                dt=float(dt),
                dx=float(dx),
                physics_cfg=physics_cfg,
                step_k=int(step_k),
            )
            adv_vals = adv_flat.reshape(bsz, n_nodes).detach().cpu().numpy().astype(np.float64, copy=False)
            out_chunks.append(adv_vals.reshape(-1))

    if len(out_chunks) == 0:
        return np.empty((0,), dtype=np.float64)
    return np.concatenate(out_chunks, axis=0)


def _subsample_states(
    states: torch.Tensor,
    *,
    max_states: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if states.ndim != 3 or states.shape[-1] != 1:
        raise ValueError(f"states must have shape [S,N,1], got {tuple(states.shape)}.")
    s = int(states.shape[0])
    if max_states <= 0 or s <= max_states:
        return states, {"used_subsample": False, "num_states_used": s, "num_states_total": s}
    keep = np.sort(rng.choice(s, size=max_states, replace=False))
    idx = torch.as_tensor(keep, dtype=torch.long)
    return (
        states.index_select(0, idx),
        {
            "used_subsample": True,
            "num_states_used": int(max_states),
            "num_states_total": s,
        },
    )


def _summarize_adv_array(raw_adv: np.ndarray, physics_cfg: PhysicsInputConfig) -> Dict[str, Any]:
    return {
        "raw_stats": _stats_1d(raw_adv),
        "normalized": _normalize_report(raw_adv, physics_cfg),
    }


def _finite_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    return x[np.isfinite(x)]


def _normalize_preclip(raw_adv: np.ndarray, physics_cfg: PhysicsInputConfig) -> np.ndarray | None:
    if not bool(physics_cfg.normalize_adv_to_minus1_1):
        return None
    if physics_cfg.adv_min is None or physics_cfg.adv_max is None:
        return None
    pre, _ = _normalize_minus1_1(
        raw_adv,
        x_min=float(physics_cfg.adv_min),
        x_max=float(physics_cfg.adv_max),
        clip=bool(physics_cfg.normalize_adv_clip),
    )
    return pre


def _maybe_import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception as exc:  # pragma: no cover - environment-dependent
        print(
            "[WARN] Plot generation skipped: failed to import matplotlib "
            f"({type(exc).__name__}: {exc})",
            flush=True,
        )
        return None


def _robust_xlim(arrays: List[np.ndarray]) -> tuple[float, float] | None:
    finite_parts = [_finite_1d(a) for a in arrays]
    finite_parts = [a for a in finite_parts if a.size > 0]
    if len(finite_parts) == 0:
        return None
    x = np.concatenate(finite_parts, axis=0)
    lo = float(np.quantile(x, 0.005))
    hi = float(np.quantile(x, 0.995))
    if not np.isfinite(lo) or not np.isfinite(hi):
        lo = float(np.min(x))
        hi = float(np.max(x))
    if lo == hi:
        pad = 1.0 if lo == 0.0 else 0.05 * abs(lo)
        return lo - pad, hi + pad
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def _plot_hist_overlay(
    *,
    plt,
    arrays_by_label: Mapping[str, np.ndarray],
    out_path: Path,
    title: str,
    xlabel: str,
    bins: int,
    xlim: tuple[float, float] | None = None,
) -> bool:
    labels = list(arrays_by_label.keys())
    arrays = [arrays_by_label[k] for k in labels]
    finite_flags = [_finite_1d(a).size > 0 for a in arrays]
    if not any(finite_flags):
        return False

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for label, arr in arrays_by_label.items():
        finite = _finite_1d(arr)
        if finite.size == 0:
            continue
        ax.hist(
            finite,
            bins=int(max(5, bins)),
            density=True,
            histtype="step",
            linewidth=1.8,
            label=f"{label} (n={finite.size:,})",
        )
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def _plot_split_oob_bars(
    *,
    plt,
    split_order: List[str],
    preclip_by_split: Mapping[str, np.ndarray],
    out_path: Path,
) -> bool:
    if len(split_order) == 0:
        return False
    lt_vals: List[float] = []
    gt_vals: List[float] = []
    valid_labels: List[str] = []
    for split in split_order:
        if split not in preclip_by_split:
            continue
        pre = _finite_1d(preclip_by_split[split])
        if pre.size == 0:
            continue
        lt_vals.append(float(np.mean(pre < -1.0)))
        gt_vals.append(float(np.mean(pre > 1.0)))
        valid_labels.append(split)
    if len(valid_labels) == 0:
        return False

    x = np.arange(len(valid_labels), dtype=np.float64)
    lt = 100.0 * np.asarray(lt_vals, dtype=np.float64)
    gt = 100.0 * np.asarray(gt_vals, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x, lt, label="< -1", alpha=0.9)
    ax.bar(x, gt, bottom=lt, label="> +1", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(valid_labels)
    ax.set_ylabel("Percent of Values (%)")
    ax.set_title("Normalized Advection Outside [-1, 1] (Pre-clip)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def _plot_two_source_oob_bars(
    *,
    plt,
    preclip_true: np.ndarray | None,
    preclip_pred: np.ndarray | None,
    out_path: Path,
) -> bool:
    rows: List[tuple[str, np.ndarray]] = []
    if preclip_true is not None:
        rows.append(("true", _finite_1d(preclip_true)))
    if preclip_pred is not None:
        rows.append(("pred", _finite_1d(preclip_pred)))
    rows = [(k, v) for (k, v) in rows if v.size > 0]
    if len(rows) == 0:
        return False

    labels = [r[0] for r in rows]
    lt = np.asarray([100.0 * float(np.mean(r[1] < -1.0)) for r in rows], dtype=np.float64)
    gt = np.asarray([100.0 * float(np.mean(r[1] > 1.0)) for r in rows], dtype=np.float64)
    x = np.arange(len(labels), dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.bar(x, lt, label="< -1", alpha=0.9)
    ax.bar(x, gt, bottom=lt, label="> +1", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent of Values (%)")
    ax.set_title("Compare-Rollout Normalized Advection Outside [-1, 1] (Pre-clip)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def _load_compare_rollout_trajs(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    if "sample_true_traj_by_sample" in data and "sample_gnn_traj_by_sample" in data:
        true = np.asarray(data["sample_true_traj_by_sample"], dtype=np.float64)
        pred = np.asarray(data["sample_gnn_traj_by_sample"], dtype=np.float64)
        valid = np.asarray(data.get("sample_valid_steps", np.full((true.shape[0],), true.shape[1] - 1)), dtype=np.int64)
    elif "sample_true_traj" in data and "sample_gnn_traj" in data:
        true = np.asarray(data["sample_true_traj"], dtype=np.float64)[None, ...]
        pred = np.asarray(data["sample_gnn_traj"], dtype=np.float64)[None, ...]
        valid = np.asarray([true.shape[1] - 1], dtype=np.int64)
    else:
        raise ValueError(
            f"{npz_path} does not contain expected keys for compare trajectories."
        )
    if true.shape != pred.shape:
        raise ValueError(
            "compare npz true/pred trajectory shape mismatch: "
            f"true={true.shape}, pred={pred.shape}."
        )
    if true.ndim != 3:
        raise ValueError(
            f"Expected compare trajectories shape [S,T,N], got {true.shape}."
        )
    if valid.shape != (true.shape[0],):
        raise ValueError(
            f"sample_valid_steps must have shape [{true.shape[0]}], got {valid.shape}."
        )
    return true, pred, valid


def _adv_from_rollout_trajs(
    *,
    trajs: np.ndarray,  # [S,T,N]
    valid_steps: np.ndarray,  # [S], max predicted step index count
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    dt: float,
    dx: float,
    physics_cfg: PhysicsInputConfig,
    batch_size_states: int,
    max_rollout_steps: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray]:
    s, t, n = trajs.shape
    max_k = max(0, t - 1)
    if max_rollout_steps > 0:
        max_k = min(max_k, int(max_rollout_steps))

    raw_chunks: List[np.ndarray] = []
    steps_used = 0
    states_used = 0

    for k in range(max_k):
        mask = valid_steps > k
        if not np.any(mask):
            continue
        states_k = trajs[mask, k, :].astype(np.float32, copy=False)
        states_used += int(states_k.shape[0])
        steps_used += 1
        states_tensor = torch.from_numpy(states_k[..., None])  # [S_k,N,1]
        raw_k = _compute_adv_from_states(
            states_batched=states_tensor,
            edge_index=edge_index,
            edge_attr=edge_attr,
            dt=float(dt),
            dx=float(dx),
            physics_cfg=physics_cfg,
            step_k=k,
            batch_size_states=batch_size_states,
            device=device,
        )
        raw_chunks.append(raw_k)

    if len(raw_chunks) == 0:
        raw = np.empty((0,), dtype=np.float64)
    else:
        raw = np.concatenate(raw_chunks, axis=0)

    return (
        {
            "shape": [int(s), int(t), int(n)],
            "steps_considered": int(max_k),
            "steps_with_any_valid_sample": int(steps_used),
            "num_state_slices_used": int(states_used),
            "summary": _summarize_adv_array(raw, physics_cfg),
        },
        raw,
    )


def main() -> None:
    args = parse_args()
    if args.batch_size_states <= 0:
        raise ValueError("--batch-size-states must be > 0.")
    if args.max_states_per_split < 0:
        raise ValueError("--max-states-per-split must be >= 0.")
    if args.max_rollout_steps < 0:
        raise ValueError("--max-rollout-steps must be >= 0.")
    if args.hist_bins <= 0:
        raise ValueError("--hist-bins must be > 0.")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if "config" not in ckpt:
        raise ValueError("Checkpoint is missing 'config'.")
    cfg = ckpt["config"]
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Checkpoint config must be a mapping, got {type(cfg)}.")

    data_cfg = dict(cfg.get("data", {}))
    regime_filter = str(data_cfg.get("regime_filter", "all")).strip().lower()
    data_dir, source_format, source_options = _load_data_source_from_cfg(
        data_cfg,
        override_data_dir=args.data_dir,
    )
    physics_cfg = resolve_physics_input_cfg(cfg)
    device = resolve_device(str(args.device))
    splits = _parse_splits(args.splits)

    if not physics_cfg.include_adv:
        print(
            "[WARN] physics_inputs.include_adv is false in checkpoint config; "
            "advection channel is not used by the model.",
            flush=True,
        )

    if physics_cfg.normalize_adv_to_minus1_1 and (
        physics_cfg.adv_min is None or physics_cfg.adv_max is None
    ):
        print(
            "[WARN] normalize_adv_to_minus1_1 is enabled but adv_min/adv_max are missing. "
            "Normalized-range diagnostics will be unavailable.",
            flush=True,
        )

    rng = np.random.default_rng(int(args.state_sample_seed))
    results: Dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "data_source": {
            "data_dir": str(data_dir),
            "source_format": str(source_format),
            "source_options": source_options,
            "regime_filter": regime_filter,
        },
        "physics_inputs": {
            "enabled": bool(physics_cfg.enabled),
            "include_adv": bool(physics_cfg.include_adv),
            "input_form": str(physics_cfg.input_form),
            "advection_scheme": str(physics_cfg.advection_scheme),
            "adv_all_steps": bool(physics_cfg.adv_all_steps),
            "input_weighted": bool(physics_cfg.input_weighted),
            "adv_weight": float(physics_cfg.adv_weight),
            "normalize_adv_to_minus1_1": bool(physics_cfg.normalize_adv_to_minus1_1),
            "normalize_adv_percentile_low": float(physics_cfg.normalize_adv_percentile_low),
            "normalize_adv_percentile_high": float(physics_cfg.normalize_adv_percentile_high),
            "normalize_adv_clip": bool(physics_cfg.normalize_adv_clip),
            "adv_min": None if physics_cfg.adv_min is None else float(physics_cfg.adv_min),
            "adv_max": None if physics_cfg.adv_max is None else float(physics_cfg.adv_max),
            "detach_inputs": bool(physics_cfg.detach_inputs),
        },
        "splits": {},
        "compare_rollout": None,
    }
    plot_split_raw: Dict[str, np.ndarray] = {}
    plot_split_preclip: Dict[str, np.ndarray] = {}

    for split in splits:
        dset = load_burgers_dataset(
            data_dir,
            split=split,
            include_rollout_states=False,
            dtype=torch.float32,
            source_format=source_format,
            source_options=source_options,
        )
        dset = filter_burgers_dataset_by_regime(dset, regime_filter)

        dt = float(dset.metadata["dt"])
        dx = float(dset.metadata["dx"])
        n_pairs = int(dset.x_full.shape[0])
        n_nodes = int(dset.x_full.shape[1])
        states = dset.x_full[..., 3:4].detach().cpu()  # [S,N,1]
        states_sub, sub_info = _subsample_states(
            states,
            max_states=int(args.max_states_per_split),
            rng=rng,
        )

        raw_adv = _compute_adv_from_states(
            states_batched=states_sub,
            edge_index=dset.edge_index.detach().cpu(),
            edge_attr=dset.edge_attr.detach().cpu(),
            dt=dt,
            dx=dx,
            physics_cfg=physics_cfg,
            step_k=0,
            batch_size_states=int(args.batch_size_states),
            device=device,
        )
        split_report = {
            "num_pairs": n_pairs,
            "num_nodes": n_nodes,
            "dt": dt,
            "dx": dx,
            "states_analyzed": sub_info,
            "pair_state_step0": _summarize_adv_array(raw_adv, physics_cfg),
        }
        results["splits"][split] = split_report
        plot_split_raw[split] = raw_adv
        preclip_split = _normalize_preclip(raw_adv, physics_cfg)
        if preclip_split is not None:
            plot_split_preclip[split] = preclip_split

        raw_stats = split_report["pair_state_step0"]["raw_stats"]
        norm_info = split_report["pair_state_step0"]["normalized"]
        print(
            f"[INFO] split={split}: states={sub_info['num_states_used']} "
            f"raw_min={raw_stats['min']:.6e} raw_max={raw_stats['max']:.6e}",
            flush=True,
        )
        if bool(norm_info["available"]):
            frac_oob = norm_info["preclip_fraction_outside_minus1_1"]
            print(
                f"[INFO] split={split}: normalized preclip outside[-1,1]="
                f"{(100.0 * float(frac_oob)):.3f}%",
                flush=True,
            )

    compare_npz: Path | None
    if args.skip_compare_npz:
        compare_npz = None
    elif args.compare_npz is not None:
        compare_npz = Path(args.compare_npz)
    else:
        auto_npz = args.checkpoint.parent / "gnn_vs_godunov_eval.npz"
        compare_npz = auto_npz if auto_npz.exists() else None

    plot_compare_true_raw: np.ndarray | None = None
    plot_compare_pred_raw: np.ndarray | None = None
    plot_compare_true_preclip: np.ndarray | None = None
    plot_compare_pred_preclip: np.ndarray | None = None

    if compare_npz is not None:
        if not compare_npz.exists():
            raise FileNotFoundError(f"Compare npz not found: {compare_npz}")

        ref_split = splits[-1]
        dset_ref = load_burgers_dataset(
            data_dir,
            split=ref_split,
            include_rollout_states=False,
            dtype=torch.float32,
            source_format=source_format,
            source_options=source_options,
        )
        dset_ref = filter_burgers_dataset_by_regime(dset_ref, regime_filter)
        dt_ref = float(dset_ref.metadata["dt"])
        dx_ref = float(dset_ref.metadata["dx"])
        edge_index_ref = dset_ref.edge_index.detach().cpu()
        edge_attr_ref = dset_ref.edge_attr.detach().cpu()

        true_traj, pred_traj, valid_steps = _load_compare_rollout_trajs(compare_npz)
        true_report, true_raw = _adv_from_rollout_trajs(
            trajs=true_traj,
            valid_steps=valid_steps,
            edge_index=edge_index_ref,
            edge_attr=edge_attr_ref,
            dt=dt_ref,
            dx=dx_ref,
            physics_cfg=physics_cfg,
            batch_size_states=int(args.batch_size_states),
            max_rollout_steps=int(args.max_rollout_steps),
            device=device,
        )
        pred_report, pred_raw = _adv_from_rollout_trajs(
            trajs=pred_traj,
            valid_steps=valid_steps,
            edge_index=edge_index_ref,
            edge_attr=edge_attr_ref,
            dt=dt_ref,
            dx=dx_ref,
            physics_cfg=physics_cfg,
            batch_size_states=int(args.batch_size_states),
            max_rollout_steps=int(args.max_rollout_steps),
            device=device,
        )
        results["compare_rollout"] = {
            "npz_path": str(compare_npz),
            "dt": dt_ref,
            "dx": dx_ref,
            "valid_steps_stats": _stats_1d(valid_steps.astype(np.float64)),
            "true_state_inputs": true_report,
            "pred_state_inputs": pred_report,
        }
        plot_compare_true_raw = true_raw
        plot_compare_pred_raw = pred_raw
        plot_compare_true_preclip = _normalize_preclip(true_raw, physics_cfg)
        plot_compare_pred_preclip = _normalize_preclip(pred_raw, physics_cfg)
        pred_norm = pred_report["summary"]["normalized"]
        if bool(pred_norm["available"]):
            frac_oob_pred = pred_norm["preclip_fraction_outside_minus1_1"]
            print(
                "[INFO] compare-rollout pred states: normalized preclip "
                f"outside[-1,1]={100.0 * float(frac_oob_pred):.3f}%",
                flush=True,
            )

    plot_files: List[str] = []
    if not bool(args.no_plots):
        plt = _maybe_import_pyplot()
        if plt is not None:
            plots_dir = args.plots_dir if args.plots_dir is not None else (args.checkpoint.parent / "adv_norm_plots")
            plots_dir.mkdir(parents=True, exist_ok=True)

            split_raw_for_plot = {split: plot_split_raw[split] for split in splits if split in plot_split_raw}
            if len(split_raw_for_plot) > 0:
                out_raw = plots_dir / "split_pair_state_raw_adv_hist.png"
                ok = _plot_hist_overlay(
                    plt=plt,
                    arrays_by_label=split_raw_for_plot,
                    out_path=out_raw,
                    title="Advection Input Distribution by Split (Raw Units)",
                    xlabel="advection input",
                    bins=int(args.hist_bins),
                    xlim=_robust_xlim(list(split_raw_for_plot.values())),
                )
                if ok:
                    plot_files.append(str(out_raw))

            split_pre_for_plot = {split: plot_split_preclip[split] for split in splits if split in plot_split_preclip}
            if len(split_pre_for_plot) > 0:
                out_norm = plots_dir / "split_pair_state_norm_preclip_hist.png"
                ok_hist_norm = _plot_hist_overlay(
                    plt=plt,
                    arrays_by_label=split_pre_for_plot,
                    out_path=out_norm,
                    title="Advection Input Distribution by Split (Normalized, Pre-clip)",
                    xlabel="normalized advection input",
                    bins=int(args.hist_bins),
                    xlim=_robust_xlim(list(split_pre_for_plot.values())),
                )
                if ok_hist_norm:
                    plot_files.append(str(out_norm))

                out_oob = plots_dir / "split_pair_state_norm_outside_fraction.png"
                ok_oob = _plot_split_oob_bars(
                    plt=plt,
                    split_order=splits,
                    preclip_by_split=split_pre_for_plot,
                    out_path=out_oob,
                )
                if ok_oob:
                    plot_files.append(str(out_oob))

            if plot_compare_true_raw is not None or plot_compare_pred_raw is not None:
                compare_raw_for_plot: Dict[str, np.ndarray] = {}
                if plot_compare_true_raw is not None:
                    compare_raw_for_plot["true"] = plot_compare_true_raw
                if plot_compare_pred_raw is not None:
                    compare_raw_for_plot["pred"] = plot_compare_pred_raw
                if len(compare_raw_for_plot) > 0:
                    out_cmp_raw = plots_dir / "compare_rollout_raw_adv_hist.png"
                    ok_cmp_raw = _plot_hist_overlay(
                        plt=plt,
                        arrays_by_label=compare_raw_for_plot,
                        out_path=out_cmp_raw,
                        title="Compare-Rollout Advection Distribution (Raw Units)",
                        xlabel="advection input",
                        bins=int(args.hist_bins),
                        xlim=_robust_xlim(list(compare_raw_for_plot.values())),
                    )
                    if ok_cmp_raw:
                        plot_files.append(str(out_cmp_raw))

            if plot_compare_true_preclip is not None or plot_compare_pred_preclip is not None:
                compare_pre_for_plot: Dict[str, np.ndarray] = {}
                if plot_compare_true_preclip is not None:
                    compare_pre_for_plot["true"] = plot_compare_true_preclip
                if plot_compare_pred_preclip is not None:
                    compare_pre_for_plot["pred"] = plot_compare_pred_preclip
                if len(compare_pre_for_plot) > 0:
                    out_cmp_norm = plots_dir / "compare_rollout_norm_preclip_hist.png"
                    ok_cmp_norm = _plot_hist_overlay(
                        plt=plt,
                        arrays_by_label=compare_pre_for_plot,
                        out_path=out_cmp_norm,
                        title="Compare-Rollout Advection Distribution (Normalized, Pre-clip)",
                        xlabel="normalized advection input",
                        bins=int(args.hist_bins),
                        xlim=_robust_xlim(list(compare_pre_for_plot.values())),
                    )
                    if ok_cmp_norm:
                        plot_files.append(str(out_cmp_norm))

                    out_cmp_oob = plots_dir / "compare_rollout_norm_outside_fraction.png"
                    ok_cmp_oob = _plot_two_source_oob_bars(
                        plt=plt,
                        preclip_true=plot_compare_true_preclip,
                        preclip_pred=plot_compare_pred_preclip,
                        out_path=out_cmp_oob,
                    )
                    if ok_cmp_oob:
                        plot_files.append(str(out_cmp_oob))

            if len(plot_files) > 0:
                print(
                    f"[INFO] wrote {len(plot_files)} diagnostic plot(s) to {plots_dir}",
                    flush=True,
                )
            else:
                print("[WARN] No plots were generated (no finite data).", flush=True)
        else:
            print("[WARN] Plot generation skipped due to matplotlib import failure.", flush=True)

    results["plot_files"] = plot_files

    out_json = args.out_json if args.out_json is not None else (args.checkpoint.parent / "adv_norm_diagnostics.json")
    save_json(results, out_json)
    print(f"[INFO] wrote diagnostics JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
