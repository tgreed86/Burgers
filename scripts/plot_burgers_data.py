#!/usr/bin/env python3
"""Quick visualization for provided 1D Burgers dataset splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from burgers_data import load_burgers_dataset

PLOT_SUFFIXES = {".png", ".pdf", ".svg", ".jpg", ".jpeg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot preview of Burgers split data.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/burgers_1d_dataset_v1/burgers_data"),
        help=(
            "Dataset source: converted bundle directory with metadata.json, "
            "WENO-A .pt file, or a directory containing exactly one WENO-A .pt file."
        ),
    )
    parser.add_argument(
        "--source-format",
        type=str,
        default="auto",
        choices=("auto", "npz_bundle", "wenoa_pt"),
        help="Dataset source format. Default: auto-detect from --data-dir.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=("train", "val", "test"),
        help="Dataset split to visualize.",
    )
    parser.add_argument(
        "--num-plot",
        type=int,
        default=4,
        help="Number of random one-step samples to plot and summarize with spacetime panels.",
    )
    parser.add_argument(
        "--show-next",
        action="store_true",
        help="Also overlay u^{n+1} on the one-step line preview.",
    )
    parser.add_argument(
        "--show-delta",
        action="store_true",
        help="Also overlay delta_u = u^{n+1} - u^n on the one-step line preview.",
    )
    parser.add_argument(
        "--no-spacetime",
        action="store_true",
        help="Skip the additional spacetime heatmap figure.",
    )
    parser.add_argument(
        "--spacetime-cmap",
        type=str,
        default="viridis",
        help="Matplotlib colormap for the spacetime heatmaps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="RNG seed for selecting preview samples.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output image path or directory. If a directory or suffix-less path is "
            "given, writes a default preview PNG inside it."
        ),
    )
    return parser.parse_args()


def resolve_data_source(data_dir: Path, source_format: str) -> Path:
    """Resolve a user-provided dataset path to the file/dir the loader expects."""
    source = Path(data_dir)
    fmt = str(source_format).strip().lower()

    if source.is_file():
        return source
    if not source.exists():
        return source

    has_metadata = (source / "metadata.json").is_file()
    if has_metadata or fmt == "npz_bundle":
        return source

    pt_files = sorted(p for p in source.glob("*.pt") if p.is_file())
    if not pt_files:
        return source
    if len(pt_files) == 1:
        return pt_files[0]

    choices = "\n".join(f"  - {p}" for p in pt_files)
    raise ValueError(
        "Found multiple .pt files under --data-dir; please point --data-dir at one file:\n"
        f"{choices}"
    )


def default_output_name(data_source: Path, split: str, kind: str) -> str:
    if data_source.is_file():
        stem = data_source.stem
        if stem.endswith(f"_{split}"):
            return f"{stem}_{kind}.png"
        return f"{stem}_{split}_{kind}.png"
    return f"{split}_{kind}.png"


def resolve_output_path(out: Path | None, data_source: Path, split: str, kind: str) -> Path:
    if out is None:
        if data_source.is_file():
            return data_source.with_name(default_output_name(data_source, split, kind))
        return data_source / default_output_name(data_source, split, kind)

    out = Path(out)
    if out.exists() and out.is_dir():
        return out / default_output_name(data_source, split, kind)
    if out.suffix.lower() in PLOT_SUFFIXES:
        if kind == "preview":
            return out
        return out.with_name(f"{out.stem}_{kind}{out.suffix}")
    return out / default_output_name(data_source, split, kind)


def finite_minmax(arrays: list[np.ndarray]) -> tuple[float, float]:
    finite_chunks = []
    for arr in arrays:
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            finite_chunks.append(finite)

    if not finite_chunks:
        return -1.0, 1.0

    values = np.concatenate(finite_chunks)
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return -1.0, 1.0
    if vmax <= vmin:
        eps = max(1e-6, abs(vmin) * 1e-6)
        vmin -= eps
        vmax += eps
    return vmin, vmax


def plot_spacetime_panels(
    *,
    dset,
    sample_ids: np.ndarray,
    x_nodes: np.ndarray,
    cmap: str,
    out: Path,
) -> int:
    if dset.rollout_states is None:
        raise ValueError(
            "Spacetime plotting requires rollout states, but this dataset did not load any."
        )

    rollout = dset.rollout_states.detach().cpu().numpy()
    if rollout.ndim != 4 or rollout.shape[-1] != 1:
        raise ValueError(
            "Expected rollout_states with shape [num_traj, Nt+1, N, 1], got "
            f"{rollout.shape}."
        )

    sample_idx_list = sample_ids.tolist()
    local_traj_ids = (
        dset.pair_trajectory_id[sample_idx_list].detach().cpu().numpy().astype(np.int64)
    )
    time_indices = (
        dset.pair_time_index[sample_idx_list].detach().cpu().numpy().astype(np.int64)
    )
    global_traj_ids = (
        dset.trajectory_ids[local_traj_ids.tolist()].detach().cpu().numpy().astype(np.int64)
    )
    traj_arrays = [rollout[int(tid), :, :, 0] for tid in local_traj_ids.tolist()]
    vmin, vmax = finite_minmax(traj_arrays)

    import matplotlib.pyplot as plt

    k = len(sample_ids)
    fig, axes = plt.subplots(k, 1, figsize=(9.5, 2.9 * k), constrained_layout=True, sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    dt = float(dset.metadata.get("dt", 1.0))
    x_min = float(np.min(x_nodes))
    x_max = float(np.max(x_nodes))

    last_im = None
    for ax, pid, local_tid, global_tid, t_idx, traj in zip(
        axes,
        sample_ids.tolist(),
        local_traj_ids.tolist(),
        global_traj_ids.tolist(),
        time_indices.tolist(),
        traj_arrays,
    ):
        traj_plot = traj.astype(np.float32, copy=True)
        traj_plot[~np.isfinite(traj_plot)] = np.nan
        t_axis = np.arange(traj_plot.shape[0], dtype=np.float64) * dt
        extent = [x_min, x_max, float(t_axis.max()), float(t_axis.min())]
        last_im = ax.imshow(
            traj_plot,
            aspect="auto",
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.axhline(float(t_idx) * dt, color="white", lw=1.0, ls="--", alpha=0.9)
        ax.set_ylabel("time")
        ax.set_title(
            f"pair={pid} | local_traj={local_tid} | traj={global_tid} | highlighted t={t_idx}",
            fontsize=10,
        )

    axes[-1].set_xlabel("x")
    fig.suptitle("Burgers Dataset Spacetime Heatmaps", fontsize=12)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes, fraction=0.025, pad=0.02, label="u")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return k


def main() -> None:
    args = parse_args()
    data_source = resolve_data_source(args.data_dir, args.source_format)
    dset = load_burgers_dataset(
        data_source,
        split=args.split,
        include_rollout_states=not args.no_spacetime,
        source_format=args.source_format,
    )

    n = len(dset)
    if n <= 0:
        raise ValueError(f"Split '{args.split}' is empty.")

    k = max(1, min(int(args.num_plot), n))
    rng = np.random.default_rng(int(args.seed))
    sample_ids = np.sort(rng.choice(n, size=k, replace=False))

    x_nodes = dset.pos.detach().cpu().numpy().reshape(-1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(k, 1, figsize=(9.5, 2.7 * k), constrained_layout=True, sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ai, pid in enumerate(sample_ids.tolist()):
        ax = axes[ai]
        x_full = dset.x_full[pid].detach().cpu().numpy()
        u_now = x_full[:, 3]
        nu = float(x_full[0, 4])

        traj_local = int(dset.pair_trajectory_id[pid].item())
        traj_global = int(dset.trajectory_ids[traj_local].item())
        t_idx = int(dset.pair_time_index[pid].item())

        ax.plot(x_nodes, u_now, lw=2.0, color="tab:blue", label="u^n")
        if args.show_next:
            u_next = dset.u_next[pid, :, 0].detach().cpu().numpy()
            ax.plot(x_nodes, u_next, lw=1.8, color="tab:orange", ls="--", label="u^{n+1}")
        if args.show_delta:
            delta = dset.target_delta_u[pid, :, 0].detach().cpu().numpy()
            ax.plot(x_nodes, delta, lw=1.2, color="tab:red", alpha=0.8, label="delta_u")
        ax.set_ylabel("u")
        ax.grid(alpha=0.25)
        ax.set_title(
            f"pair={pid} | traj={traj_global} | t={t_idx} | nu={nu:g}",
            fontsize=10,
        )
        if ai == 0:
            ax.legend(loc="best")

    axes[-1].set_xlabel("x")
    fig.suptitle(f"Burgers Dataset Preview ({args.split})", fontsize=12)

    out = resolve_output_path(args.out, data_source, args.split, "preview")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)

    spacetime_out = None
    spacetime_count = 0
    if not args.no_spacetime:
        spacetime_out = resolve_output_path(args.out, data_source, args.split, "spacetime")
        spacetime_count = plot_spacetime_panels(
            dset=dset,
            sample_ids=sample_ids,
            x_nodes=x_nodes,
            cmap=args.spacetime_cmap,
            out=spacetime_out,
        )

    print(f"Loaded source: {data_source}")
    print(f"Source format: {dset.metadata.get('source_format', args.source_format)}")
    print(f"Saved preview: {out}")
    if spacetime_out is not None:
        print(f"Saved spacetime heatmaps: {spacetime_out}")
    print(f"Plotted {k} random one-step pairs from split='{args.split}'.")
    if spacetime_count:
        print(f"Plotted {spacetime_count} matching spacetime trajectories.")


if __name__ == "__main__":
    main()
