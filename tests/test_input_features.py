from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from input_features import (
    FEATURE_COLUMNS,
    InputFeatureConfig,
    apply_u_minmax_minus1_1,
    count_input_feature_channels,
    fit_u_minmax,
    resolve_input_feature_cfg,
    select_feature_channels,
    u_column_index,
)


def test_count_input_feature_channels_and_u_index() -> None:
    cfg = InputFeatureConfig(feature_columns=("x", "u", "nu"))
    assert count_input_feature_channels(cfg) == 3
    assert u_column_index(cfg) == 1


def test_resolve_input_feature_cfg_accepts_alias_names() -> None:
    cfg = {
        "input_features": {
            "feature_columns": ["sin(2*pi*x)", "u", "nu"],
            "normalize_u_to_minus1_1": True,
            "u_min": 0.7,
            "u_max": 1.3,
        }
    }
    out = resolve_input_feature_cfg(cfg)
    assert out.feature_columns == ("sin", "u", "nu")
    assert out.normalize_u_to_minus1_1
    assert out.u_min == pytest.approx(0.7)
    assert out.u_max == pytest.approx(1.3)


def test_resolve_input_feature_cfg_wenoa_ignores_feature_columns_with_pos() -> None:
    cfg = {
        "input_features": {
            "feature_columns": ["sin", "nu"],
            "use_pos": True,
        }
    }
    out = resolve_input_feature_cfg(cfg, source_format="wenoa_pt")
    assert out.feature_columns == ("x", "u")
    assert out.use_pos is True


def test_resolve_input_feature_cfg_wenoa_ignores_feature_columns_without_pos() -> None:
    cfg = {
        "input_features": {
            "feature_columns": ["x", "sin", "cos", "u", "nu"],
            "use_pos": False,
        }
    }
    out = resolve_input_feature_cfg(cfg, source_format="wenoa_pt")
    assert out.feature_columns == ("u",)
    assert out.use_pos is False


def test_resolve_input_feature_cfg_non_wenoa_use_pos_false_drops_x() -> None:
    cfg = {
        "input_features": {
            "feature_columns": ["x", "u", "nu"],
            "use_pos": False,
        }
    }
    out = resolve_input_feature_cfg(cfg, source_format="npz_bundle")
    assert out.feature_columns == ("u", "nu")
    assert out.use_pos is False


def test_select_feature_channels_reorders_as_configured() -> None:
    # Build one sample with known values in each raw feature column.
    x = torch.zeros((2, 4, len(FEATURE_COLUMNS)), dtype=torch.float32)
    # [x, sin, cos, u, nu] = [0,1,2,3,4]
    for j in range(len(FEATURE_COLUMNS)):
        x[..., j] = float(j)

    cfg = InputFeatureConfig(feature_columns=("u", "x", "nu"))
    out = select_feature_channels(x_full=x, input_cfg=cfg)

    assert out.shape == (2, 4, 3)
    assert torch.allclose(out[..., 0], torch.full((2, 4), 3.0))
    assert torch.allclose(out[..., 1], torch.full((2, 4), 0.0))
    assert torch.allclose(out[..., 2], torch.full((2, 4), 4.0))


def test_fit_u_minmax_and_normalize_u_nonfirst_channel() -> None:
    x_full = torch.zeros((3, 2, len(FEATURE_COLUMNS)), dtype=torch.float32)
    # u channel index is 3.
    x_full[0, :, 3] = torch.tensor([0.0, 0.5])
    x_full[1, :, 3] = torch.tensor([1.0, 0.25])
    x_full[2, :, 3] = torch.tensor([0.75, 0.1])

    u_min, u_max = fit_u_minmax(x_full=x_full)
    assert u_min == pytest.approx(0.0)
    assert u_max == pytest.approx(1.0)

    cfg = InputFeatureConfig(
        feature_columns=("x", "u", "nu"),
        normalize_u_to_minus1_1=True,
        u_min=u_min,
        u_max=u_max,
        normalize_clip=False,
    )

    x_model = torch.tensor(
        [
            [10.0, 0.0, 4.0],
            [11.0, 0.5, 4.0],
            [12.0, 1.0, 4.0],
        ],
        dtype=torch.float32,
    )
    out = apply_u_minmax_minus1_1(x_model=x_model, input_cfg=cfg)

    # Only u-column (index 1 in model-space) should be transformed.
    assert torch.allclose(out[:, 0], x_model[:, 0])
    assert torch.allclose(out[:, 2], x_model[:, 2])
    assert torch.allclose(out[:, 1], torch.tensor([-1.0, 0.0, 1.0]))
