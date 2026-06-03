from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from burgers_data import build_periodic_ring_graph
from physics_inputs import (
    PhysicsInputConfig,
    build_physics_augmented_inputs_1d,
    compute_burgers_advection_term_abs_1d,
)


def test_operator_term_zero_for_constant_state() -> None:
    n = 16
    dx = 1.0 / n
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=dx)

    x = torch.ones(n, 1, dtype=torch.float32) * 2.5
    r_adv = compute_burgers_advection_term_abs_1d(
        x_state=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dx=dx,
        advection_scheme="upwind",
    )
    assert torch.allclose(r_adv, torch.zeros_like(x), atol=1e-7)


def test_upwind_advection_matches_conservative_difference_for_positive_u() -> None:
    n = 12
    dx = 1.0 / n
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=dx)

    # Keep u strictly positive so upwind uses left-state on each +x face.
    u = (torch.arange(n, dtype=torch.float32) + 1.0).view(n, 1)
    r_adv = compute_burgers_advection_term_abs_1d(
        x_state=u,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dx=dx,
        advection_scheme="upwind",
    )

    flux = 0.5 * (u * u)
    flux_prev = torch.roll(flux, shifts=1, dims=0)
    expected = -(flux - flux_prev) / dx
    assert torch.allclose(r_adv, expected, atol=1e-6, rtol=1e-6)


def test_augmented_inputs_keep_layout_when_adv_is_step0_only() -> None:
    n = 10
    dx = 1.0 / n
    dt = 0.25 * dx
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=dx)
    x_state = torch.randn(n, 1, dtype=torch.float32)
    x_base = torch.cat([torch.linspace(0.0, 1.0, n).view(n, 1), x_state], dim=1)

    cfg = PhysicsInputConfig(
        enabled=True,
        include_adv=True,
        input_form="delta",
        advection_scheme="upwind",
        adv_all_steps=False,
        detach_inputs=True,
    )

    x_step0 = build_physics_augmented_inputs_1d(
        x_base=x_base,
        x_state=x_state,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dt=dt,
        dx=dx,
        physics_cfg=cfg,
        step_k=0,
    )
    x_step1 = build_physics_augmented_inputs_1d(
        x_base=x_base,
        x_state=x_state,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dt=dt,
        dx=dx,
        physics_cfg=cfg,
        step_k=1,
    )

    assert x_step0.shape == (n, 3)
    assert x_step1.shape == (n, 3)
    # Channel order is [x_base..., adv], so last channel is advection.
    assert torch.allclose(x_step1[:, -1:], torch.zeros_like(x_step1[:, -1:]), atol=1e-8)


def test_advection_normalization_to_minus1_1() -> None:
    n = 16
    dx = 1.0 / n
    dt = 0.2 * dx
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=dx)
    x_state = torch.linspace(-1.0, 1.0, n, dtype=torch.float32).view(n, 1)
    x_base = torch.zeros(n, 1, dtype=torch.float32)

    # First pass: compute raw advection channel and record min/max.
    cfg_raw = PhysicsInputConfig(
        enabled=True,
        include_adv=True,
        input_form="rate",
        advection_scheme="upwind",
        normalize_adv_to_minus1_1=False,
    )
    x_raw = build_physics_augmented_inputs_1d(
        x_base=x_base,
        x_state=x_state,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dt=dt,
        dx=dx,
        physics_cfg=cfg_raw,
        step_k=0,
    )
    adv_raw = x_raw[:, -1:]
    adv_min = float(torch.min(adv_raw).item())
    adv_max = float(torch.max(adv_raw).item())

    # Second pass: normalize with fitted min/max and verify range.
    cfg_norm = PhysicsInputConfig(
        enabled=True,
        include_adv=True,
        input_form="rate",
        advection_scheme="upwind",
        normalize_adv_to_minus1_1=True,
        adv_min=adv_min,
        adv_max=adv_max,
        normalize_adv_clip=True,
    )
    x_norm = build_physics_augmented_inputs_1d(
        x_base=x_base,
        x_state=x_state,
        edge_index=edge_index,
        edge_attr=edge_attr,
        dt=dt,
        dx=dx,
        physics_cfg=cfg_norm,
        step_k=0,
    )
    adv_norm = x_norm[:, -1:]
    assert float(torch.min(adv_norm).item()) >= -1.0 - 1e-6
    assert float(torch.max(adv_norm).item()) <= 1.0 + 1e-6


def test_advection_normalization_requires_stats() -> None:
    n = 8
    dx = 1.0 / n
    dt = 0.1 * dx
    edge_index, edge_attr = build_periodic_ring_graph(n, dx=dx)
    x_state = torch.randn(n, 1, dtype=torch.float32)
    x_base = torch.zeros(n, 1, dtype=torch.float32)

    cfg_bad = PhysicsInputConfig(
        enabled=True,
        include_adv=True,
        normalize_adv_to_minus1_1=True,
        adv_min=None,
        adv_max=None,
    )
    with pytest.raises(ValueError, match="adv_min/adv_max"):
        _ = build_physics_augmented_inputs_1d(
            x_base=x_base,
            x_state=x_state,
            edge_index=edge_index,
            edge_attr=edge_attr,
            dt=dt,
            dx=dx,
            physics_cfg=cfg_bad,
            step_k=0,
        )
