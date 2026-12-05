# T-ECC-GNN: Temporal Edge-Conditioned GNN for Agricultural Freight Disruption

## Overview
This repository contains the implementation of T-ECC-GNN, a temporal 
heterogeneous graph neural network for predicting agricultural freight 
corridor disruption under hurricane conditions in the southeastern United States.
Developed as a course project for ECE 592.

## Repository Structure

```
ECE592_CourseProject_Clean.ipynb   # Main notebook — all cells in order
outputs/
    fig_tgnn_training_curve.png    # Training convergence figure
    fig_tgnn_hurricane_heatmap.png # Gate weight heatmap (Deliverable 3)
    fig_cell_e_comparison.png      # Ablation comparison figure
    fig_cell_e_hurricane_ablation.png  # Hurricane holdout ablation figure
data/
    raw/
        nass_se_crops.csv          # USDA NASS crop production (auto-generated)
        acis_se_weather.csv        # ACIS county weather (auto-generated)
        usda_freight.csv           # USDA AgTransport placeholder
    processed/
        graph_data.pt              # Serialised PyG HeteroData object
```

## Code Organization

### Notebook Cells

| Cell | Description |
|------|-------------|
| Cell 0 | Imports and dependency installation |
| Cell 1 | USDA NASS, ACIS, and AgTransport API data fetching |
| Cell 2 | Static single-snapshot graph construction |
| Cell 3–4 | File checks and graph loading/rebuilding |
| Cell 5 | Static baseline training: XGBoost, Standard GCN, Env. Edge-Gated GNN |
| Cell 8 | `EdgeConditionedConv` and `CustomEdgeConditionedGNN` definitions |
| Cell A | Temporal snapshot construction (8 annual HeteroData objects) |
| Cell B | `TemporalEdgeConditionedGNN` (T-ECC-GNN) definition |
| Cell C | Training loop, evaluation, training convergence figure |
| Cell D | Hurricane landfall heatmap with real Census county coordinates |
| Cell E | Ablation study, MAPE for static baselines, unified comparison table |

### Key Classes and Functions

**`EdgeConditionedConv`** (Cell 8) — Custom `MessagePassing` layer. 
Generates a per-edge weight matrix from edge attributes via a 2-layer MLP 
and applies a learned scalar gate to modulate corridor signal strength.

**`TemporalEdgeConditionedGNN`** (Cell B) — Full T-ECC-GNN model. 
Wraps `EdgeConditionedConv` with `LayerNorm` and a `GRUCell` for temporal 
hidden state propagation. Includes `forward_step()` for single-snapshot 
inference and `forward()` for full-sequence rollout.

**`ECCOnlyGNN`** (Cell E) — Ablation model. Identical to T-ECC-GNN 
but replaces the GRUCell with a linear projection, processing each 
snapshot independently with no temporal state.

**`build_temporal_snapshots()`** (Cell A) — Constructs 8 annual 
`HeteroData` graph objects from USDA NASS crop production and ACIS 
weather data. Falls back to reproducible synthetic data if APIs are 
unavailable.

**`evaluate_on_snapshots()`** (Cell C) — Evaluates a trained model 
on a list of snapshots, returning RMSE, MAE, and MAPE with optional 
hurricane-subset metrics.

**`train_sequential()`** (Cell E) — General-purpose training loop 
supporting both temporal (GRU) and stateless models on chronological splits.

## What I Developed

The following components were developed from scratch for this project:

- **`EdgeConditionedConv`** — custom PyTorch Geometric `MessagePassing` 
implementation with per-edge weight matrix generation and learned gating
- **`TemporalEdgeConditionedGNN`** — full T-ECC-GNN architecture including 
the LayerNorm stabilisation fix and truncated BPTT training design
- **`ECCOnlyGNN`** — ablation architecture
- **`build_temporal_snapshots()`** — full temporal data pipeline including 
Census gazetteer coordinate lookup and haversine nearest-port assignment
- All training loops, evaluation functions, and visualisation code

The following use standard library implementations:
- `HeteroConv` and `SAGEConv` from PyTorch Geometric (Standard GCN baseline)
- `XGBRegressor` from XGBoost (tabular baseline)

## Requirements

```
torch>=2.0.0
torch-geometric>=2.3.0
xgboost>=1.7.0
scikit-learn>=1.2.0
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
requests>=2.28.0
```

## Running the Experiments

All experiments are run in Google Colab. Open 
`ECE592_CourseProject_Clean.ipynb` and run cells in order.

**To fetch real data and run the full pipeline:**
```
Run Cell 0 → Cell 1 → Cell 2 → Cell 3 → Cell 4 → Cell 5 → 
Cell 8 → Cell A → Cell B → Cell C → Cell D → Cell E
```

**If the USDA NASS API times out (Cell 1):**
Skip Cell 1 and run the synthetic data generator provided in the 
notebook comments, then proceed from Cell 2.

**To reproduce the main result (hurricane ablation):**
Cell E Part 5 runs the hurricane holdout evaluation and prints the 
39% RMSE reduction result.

**To reproduce the heatmap (Deliverable 3):**

## Results

| Model | Split | RMSE | MAE | MAPE (%) |
|-------|-------|------|-----|----------|
| XGBoost | Random | 0.0533 | 0.0443 | 6.68 |
| Standard GCN | Random | 0.1334 | 0.1119 | 16.95 |
| Env. Edge-Gated GNN | Random | 0.0970 | 0.0823 | 12.43 |
| ECC-only | Chrono | 0.1525 | 0.1420 | 15.48 |
| T-ECC-GNN | Chrono | 0.1718 | 0.1603 | 17.51 |

Hurricane-year holdout (2019, Dorian): T-ECC-GNN RMSE 0.071 vs 
ECC-only 0.116 (39% reduction).
