from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from burgers_data import build_periodic_ring_graph
from gnn_burgers import (
    BurgersFluxGraphNetModel,
    BurgersMeshGraphNetModel,
    BurgersSAGEModel,
    TARGET_MODE_DELTA,
    TARGET_MODE_RATE,
    TARGET_MODE_STATE,
    build_batched_edge_index,
    build_model_from_config,
    make_target,
    predict_type_from_target_mode,
)


def test_batched_edge_index_shape_and_offsets() -> None:
    n = 8
    b = 3
    edge_index, _ = build_periodic_ring_graph(n)
    ei_b = build_batched_edge_index(edge_index, num_nodes=n, batch_size=b)

    assert ei_b.shape == (2, edge_index.shape[1] * b)

    e = edge_index.shape[1]
    assert torch.equal(ei_b[:, :e], edge_index)
    assert torch.equal(ei_b[:, e : 2 * e], edge_index + n)


def test_make_target_state_delta_and_rate() -> None:
    x = torch.tensor([[[1.0], [2.0]]], dtype=torch.float32)
    u_next = torch.tensor([[[1.5], [1.0]]], dtype=torch.float32)
    dt = 0.25

    y_state = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_STATE)
    y_delta = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_DELTA)
    y_rate = make_target(x, u_next, dt=dt, target_mode=TARGET_MODE_RATE)

    assert torch.allclose(y_state, u_next)
    assert torch.allclose(y_delta, (u_next - x))
    assert torch.allclose(y_rate, (u_next - x) / dt)


def test_sage_model_forward_shapes_with_state_channel() -> None:
    n = 32
    edge_index, _ = build_periodic_ring_graph(n)

    # Input channel order follows dataset: [x, sin, cos, u, nu].
    x = torch.randn(n, 5)

    model = BurgersSAGEModel(
        in_channels=5,
        state_channel=3,
        hidden=64,
        layers=2,
        predict_type="state",
    )
    y = model(x, edge_index)
    assert y.shape == (n, 1)

    model_rate = BurgersSAGEModel(
        in_channels=5,
        state_channel=3,
        hidden=64,
        layers=2,
        predict_type="rate",
    )
    y_rate = model_rate(x, edge_index)
    assert y_rate.shape == (n, 1)

    y_state_from_rate = model_rate.predict_state(x, edge_index, dt=0.1)
    assert y_state_from_rate.shape == (n, 1)


def test_predict_type_from_target_mode_mapping() -> None:
    assert predict_type_from_target_mode("state") == "state"
    assert predict_type_from_target_mode("delta") == "delta"
    assert predict_type_from_target_mode("rate") == "rate"


def test_meshgraphnet_model_forward_and_factory_type_selector() -> None:
    n = 32
    edge_index, edge_attr = build_periodic_ring_graph(n)
    x = torch.randn(n, 2)

    model = BurgersMeshGraphNetModel(
        in_channels=2,
        state_channel=1,
        edge_attr_channels=int(edge_attr.shape[1]),
        hidden=32,
        layers=2,
        predict_type="rate",
    )
    y_rate = model(x, edge_index, edge_attr=edge_attr)
    assert y_rate.shape == (n, 1)
    y_state = model.predict_state(x, edge_index, edge_attr=edge_attr, dt=0.1)
    assert y_state.shape == (n, 1)

    cfg = {
        "model": {
            "type": "meshgraphnet",
            "_comment_type": "ignored by factory",
            "state_channel": 1,
            "hidden": 16,
            "layers": 1,
            "dropout": 0.0,
            "predict_type": "state",
        }
    }
    model_from_cfg = build_model_from_config(
        cfg,
        in_channels=2,
        edge_attr_channels=int(edge_attr.shape[1]),
    )
    y_state_cfg = model_from_cfg.predict_state(
        x,
        edge_index,
        edge_attr=edge_attr,
        dt=0.1,
    )
    assert y_state_cfg.shape == (n, 1)


def test_fluxgraphnet_model_forward_and_factory_type_selector() -> None:
    n = 32
    edge_index, edge_attr = build_periodic_ring_graph(n)
    x = torch.randn(n, 2)

    model = BurgersFluxGraphNetModel(
        in_channels=2,
        state_channel=1,
        edge_attr_channels=int(edge_attr.shape[1]),
        hidden=32,
        layers=2,
        predict_type="rate",
    )
    y_rate = model(x, edge_index, edge_attr=edge_attr, dt=0.1)
    assert y_rate.shape == (n, 1)
    y_state = model.predict_state(x, edge_index, edge_attr=edge_attr, dt=0.1)
    assert y_state.shape == (n, 1)

    cfg = {
        "model": {
            "type": "fluxgraphnet",
            "_comment_type": "ignored by factory",
            "state_channel": 1,
            "hidden": 16,
            "layers": 1,
            "dropout": 0.0,
            "predict_type": "state",
        }
    }
    model_from_cfg = build_model_from_config(
        cfg,
        in_channels=2,
        edge_attr_channels=int(edge_attr.shape[1]),
    )
    y_state_cfg = model_from_cfg.predict_state(
        x,
        edge_index,
        edge_attr=edge_attr,
        dt=0.1,
    )
    assert y_state_cfg.shape == (n, 1)


@pytest.mark.parametrize("model_kind", ["sage", "mesh", "flux"])
def test_dropout_train_stochastic_eval_deterministic(model_kind: str) -> None:
    n = 24
    edge_index, edge_attr = build_periodic_ring_graph(n)
    x = torch.randn(n, 2)

    if model_kind == "sage":
        model = BurgersSAGEModel(
            in_channels=2,
            state_channel=1,
            hidden=32,
            layers=2,
            dropout=0.5,
            predict_type="state",
        )

        def _forward() -> torch.Tensor:
            return model(x, edge_index)

    elif model_kind == "mesh":
        model = BurgersMeshGraphNetModel(
            in_channels=2,
            state_channel=1,
            edge_attr_channels=int(edge_attr.shape[1]),
            hidden=32,
            layers=2,
            dropout=0.5,
            predict_type="state",
        )

        def _forward() -> torch.Tensor:
            return model(x, edge_index, edge_attr=edge_attr)

    elif model_kind == "flux":
        model = BurgersFluxGraphNetModel(
            in_channels=2,
            state_channel=1,
            edge_attr_channels=int(edge_attr.shape[1]),
            hidden=32,
            layers=2,
            dropout=0.5,
            predict_type="state",
        )

        def _forward() -> torch.Tensor:
            return model(x, edge_index, edge_attr=edge_attr)

    else:
        raise RuntimeError(f"Unknown model_kind '{model_kind}'.")

    model.eval()
    torch.manual_seed(7)
    y_eval_1 = _forward()
    torch.manual_seed(13)
    y_eval_2 = _forward()
    assert torch.allclose(y_eval_1, y_eval_2, rtol=0.0, atol=0.0)

    model.train()
    torch.manual_seed(7)
    y_train_1 = _forward()
    torch.manual_seed(13)
    y_train_2 = _forward()
    assert not torch.allclose(y_train_1, y_train_2, rtol=0.0, atol=0.0)
