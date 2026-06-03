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

from burgers_data import (
    build_periodic_ring_graph,
    filter_burgers_dataset_by_regime,
    load_burgers_dataset,
)


DATA_DIR = ROOT / "data" / "burgers_1d_dataset_v1" / "burgers_data"


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_periodic_ring_graph_connectivity() -> None:
    n = 11
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=0.1)

    assert edge_index.shape == (2, 2 * n)
    assert edge_attr.shape[0] == 2 * n

    sources = edge_index[0]
    out_counts = torch.bincount(sources, minlength=n)
    assert torch.all(out_counts == 2)

    targets_from_0 = set(edge_index[1][sources == 0].tolist())
    assert targets_from_0 == {1, n - 1}

    targets_from_last = set(edge_index[1][sources == n - 1].tolist())
    assert targets_from_last == {n - 2, 0}


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_load_split_shapes_and_counts() -> None:
    train = load_burgers_dataset(DATA_DIR, split="train", include_rollout_states=False)
    val = load_burgers_dataset(DATA_DIR, split="val", include_rollout_states=False)
    test = load_burgers_dataset(DATA_DIR, split="test", include_rollout_states=False)

    assert tuple(train.x_full.shape) == (12000, 128, 5)
    assert tuple(val.x_full.shape) == (2400, 128, 5)
    assert tuple(test.x_full.shape) == (4800, 128, 5)

    assert tuple(train.target_delta_u.shape) == (12000, 128, 1)
    assert tuple(val.target_delta_u.shape) == (2400, 128, 1)
    assert tuple(test.target_delta_u.shape) == (4800, 128, 1)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_target_delta_matches_next_minus_current_u() -> None:
    dset = load_burgers_dataset(DATA_DIR, split="train", include_rollout_states=False)
    u_now = dset.x_full[..., 3:4]
    delta = dset.target_delta_u
    u_next = dset.u_next

    assert torch.allclose(u_now + delta, u_next)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_rollout_states_align_with_pair_indices() -> None:
    dset = load_burgers_dataset(DATA_DIR, split="val", include_rollout_states=True)
    assert dset.rollout_states is not None

    k = 10
    traj_local = int(dset.pair_trajectory_id[k].item())
    t = int(dset.pair_time_index[k].item())

    x_ref = dset.rollout_states[traj_local, t, :, 0]
    u_next_ref = dset.rollout_states[traj_local, t + 1, :, 0]

    assert torch.allclose(dset.x_full[k, :, 3], x_ref)
    assert torch.allclose(dset.u_next[k, :, 0], u_next_ref)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_per_nu_counts_in_train_split_are_balanced() -> None:
    dset = load_burgers_dataset(DATA_DIR, split="train", include_rollout_states=False)
    nu = dset.x_full[:, 0, 4].detach().cpu().numpy()
    uniq, cnt = np.unique(nu, return_counts=True)
    assert uniq.shape[0] == 4
    assert np.all(cnt == cnt[0])


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Burgers dataset directory not found.")
def test_regime_filter_inviscid_and_viscous_counts() -> None:
    dset = load_burgers_dataset(DATA_DIR, split="train", include_rollout_states=True)
    d_inviscid = filter_burgers_dataset_by_regime(dset, "inviscid")
    d_viscous = filter_burgers_dataset_by_regime(dset, "viscous")

    # Train split: 15 trajectories per nu, Nt=200 pairs/trajectory.
    assert int(d_inviscid.trajectory_ids.shape[0]) == 15
    assert int(d_viscous.trajectory_ids.shape[0]) == 45
    assert len(d_inviscid) == 3000
    assert len(d_viscous) == 9000

    nu_inv = d_inviscid.x_full[:, 0, 4].detach().cpu().numpy()
    nu_vis = d_viscous.x_full[:, 0, 4].detach().cpu().numpy()
    assert np.all(np.isclose(nu_inv, 0.0))
    assert np.all(nu_vis > 0.0)
