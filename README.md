# 1D Burgers Toy GNN

This project mirrors the `1D_advection/` and `heat_equation/` workflow, adapted
for the provided precomputed 1D Burgers dataset in `data/`.

The dataset already includes split files and trajectory metadata, so this
project focuses on model training/evaluation rather than data generation.

## Project Structure

- `src/burgers_data.py`
  - Loads `train/val/test_samples.npz`
  - Reconstructs periodic ring graph connectivity
  - Loads per-trajectory rollout states for autoregressive training/eval
- `src/gnn_burgers.py`
  - GraphSAGE model and shared training utilities
- `src/input_features.py`
  - Feature-column selection and optional `u` normalization
- `src/physics_inputs.py`
  - Optional advection-derived physics input channel for Burgers
- `scripts/train_gnn_burgers.py`
  - One-step or multi-step rollout training
- `scripts/rollout_gnn_burgers.py`
  - Autoregressive rollout evaluation on test split
- `scripts/compare_gnn_vs_godunov.py`
  - Compare GNN rollout against an inviscid Godunov baseline
- `scripts/plot_training_history.py`
  - Plot training/validation curves from `history.json`
- `scripts/plot_burgers_data.py`
  - Quick dataset preview plots
- `scripts/analyze_rollout_diagnostics.py`
  - Analyze `rollout_eval.npz`

## Workflow

1. Preview dataset samples:

```bash
python scripts/plot_burgers_data.py \
  --data-dir data/burgers_1d_dataset_v1/burgers_data \
  --split train \
  --num-plot 4
```

2. Train model:

```bash
python scripts/train_gnn_burgers.py --config config_gnn_burgers.json
```

To train directly from a WENO-A generated `.pt` trajectory file (in-memory conversion, no rewritten files), set:

```json
"data": {
  "source_format": "wenoa_pt",
  "wenoa_pt_path": "data/weno-a/data/test_lax_hopf_train.pt",
  "wenoa_split_fractions": {"train": 0.8, "val": 0.1, "test": 0.1},
  "wenoa_split_seed": 1234,
  "wenoa_nu": 0.0
},
"input_features": {
  "use_pos": true
}
```

To enable physics-aware inputs, set in `config_gnn_burgers.json`:

```json
"physics_inputs": {
  "enabled": true,
  "include_adv": true,
  "input_form": "rate",
  "advection_scheme": "upwind"
}
```

3. Rollout evaluation:

```bash
python scripts/rollout_gnn_burgers.py \
  --checkpoint runs/vanilla_gnn/burgers/default/checkpoint_best.pt
```

3.5. Compare GNN vs Godunov baseline:

```bash
python scripts/compare_gnn_vs_godunov.py \
  --checkpoint runs/vanilla_gnn/burgers/default/checkpoint_best.pt
```

4. Plot training curves:

```bash
python scripts/plot_training_history.py \
  --run-dir runs/vanilla_gnn/burgers/default \
  --no-show
```

5. Optional rollout diagnostics:

```bash
python scripts/analyze_rollout_diagnostics.py \
  --rollout-npz runs/vanilla_gnn/burgers/default/rollout_eval.npz
```

To force diagnostics plots for a specific rollout sample (pair index), use:

```bash
python scripts/analyze_rollout_diagnostics.py \
  --rollout-npz runs/vanilla_gnn/burgers/default/rollout_eval.npz \
  --sample-id 42
```

## Notes

- The model predicts next-state dynamics for the `u` field while allowing
  static/context feature channels (`x`, `sin`, `cos`, `nu`) as inputs.
- `model.type` selects the GNN family:
  - `"sageconv"` for the existing GraphSAGE-style model
  - `"meshgraphnet"` for a MeshGraphNet-style processor that uses `edge_attr`
- `input_features.feature_columns` controls which node features are fed to the
  model.
- For `data.source_format="wenoa_pt"`, `input_features.feature_columns` is ignored.
  Effective features are:
  - `["u"]` when `input_features.use_pos=false`
  - `["x","u"]` when `input_features.use_pos=true`
- `physics_inputs.enabled=true` appends a Burgers advection channel
  (`-d/dx(0.5*u^2)`, in `rate` or `delta` form) to the model inputs.
- `physics_inputs.advection_scheme` supports `"upwind"` and `"central"` for the
  advection feature calculation.
- Optional advection normalization:
  - `physics_inputs.normalize_adv_to_minus1_1=true` scales advection input to
    `[-1,1]` using `adv_min/adv_max` fitted from the training split.
  - `physics_inputs.normalize_adv_clip=true` additionally clamps normalized
    advection to `[-1,1]`.
- `train.rollout_steps > 1` enables multi-step autoregressive rollout loss.
- `train.val_every` controls validation cadence (validate every N epochs, with
  an additional safety validation at the final epoch).
- `data.regime_filter` can be set to:
  - `"all"` (default)
  - `"inviscid"` (only `nu = 0`)
  - `"viscous"` (only `nu > 0`)
