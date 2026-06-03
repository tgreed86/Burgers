from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from burgers_data import load_burgers_dataset


def _write_wenoa_pt(path: Path, *, n_traj: int = 10, nt: int = 4, nx: int = 8) -> None:
    rng = np.random.default_rng(1234)
    traj = rng.normal(size=(n_traj, nt + 1, nx)).astype(np.float32)
    payload = {
        "trajectories": torch.from_numpy(traj),
        "dts": torch.full((n_traj,), 1.5e-3, dtype=torch.float32),
        "dx": 1.0 / float(nx),
        "meta": {"domain_length": 1.0, "Nx": nx, "n_steps": nt},
    }
    torch.save(payload, path)


def _source_opts() -> dict[str, object]:
    return {
        "split_seed": 7,
        "split_fractions": {"train": 0.8, "val": 0.1, "test": 0.1},
        "nu_value": 0.0,
    }


def test_load_wenoa_pt_split_shapes(tmp_path: Path) -> None:
    pt_path = tmp_path / "toy_wenoa.pt"
    _write_wenoa_pt(pt_path)

    train = load_burgers_dataset(
        pt_path,
        split="train",
        include_rollout_states=True,
        source_format="wenoa_pt",
        source_options=_source_opts(),
    )
    val = load_burgers_dataset(
        pt_path,
        split="val",
        include_rollout_states=False,
        source_format="wenoa_pt",
        source_options=_source_opts(),
    )
    test = load_burgers_dataset(
        pt_path,
        split="test",
        include_rollout_states=False,
        source_format="wenoa_pt",
        source_options=_source_opts(),
    )

    # n_traj split: 10 -> 8 / 1 / 1, each trajectory has Nt=4 one-step pairs.
    assert len(train) == 8 * 4
    assert len(val) == 1 * 4
    assert len(test) == 1 * 4

    assert tuple(train.x_full.shape) == (32, 8, 5)
    assert tuple(train.target_delta_u.shape) == (32, 8, 1)
    assert tuple(train.u_next.shape) == (32, 8, 1)
    assert tuple(train.rollout_states.shape) == (8, 5, 8, 1)

    assert float(train.metadata["dt"]) == pytest.approx(1.5e-3)
    assert float(train.metadata["dx"]) == pytest.approx(1.0 / 8.0)

    u_now = train.x_full[..., 3:4]
    assert torch.allclose(u_now + train.target_delta_u, train.u_next)

    ids_union = (
        set(train.trajectory_ids.detach().cpu().numpy().tolist())
        | set(val.trajectory_ids.detach().cpu().numpy().tolist())
        | set(test.trajectory_ids.detach().cpu().numpy().tolist())
    )
    assert ids_union == set(range(10))


def test_wenoa_rollout_states_align_with_pairs(tmp_path: Path) -> None:
    pt_path = tmp_path / "toy_wenoa.pt"
    _write_wenoa_pt(pt_path)

    dset = load_burgers_dataset(
        pt_path,
        split="train",
        include_rollout_states=True,
        source_format="wenoa_pt",
        source_options=_source_opts(),
    )
    assert dset.rollout_states is not None

    k = 7
    traj_local = int(dset.pair_trajectory_id[k].item())
    t = int(dset.pair_time_index[k].item())

    x_ref = dset.rollout_states[traj_local, t, :, 0]
    u_next_ref = dset.rollout_states[traj_local, t + 1, :, 0]

    assert torch.allclose(dset.x_full[k, :, 3], x_ref)
    assert torch.allclose(dset.u_next[k, :, 0], u_next_ref)


def test_wenoa_auto_source_format_from_pt_path(tmp_path: Path) -> None:
    pt_path = tmp_path / "toy_wenoa.pt"
    _write_wenoa_pt(pt_path)

    dset = load_burgers_dataset(
        pt_path,
        split="val",
        include_rollout_states=False,
        source_options=_source_opts(),
    )
    assert int(dset.metadata["Nt"]) == 4
    assert dset.metadata["source_format"] == "wenoa_pt"
