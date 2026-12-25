# Evaluating Gaia DR4 Tables for TESS Transit Vetting

![Cohort](https://img.shields.io/badge/cohort-2%2C186_stars-blue)
![Gaia DR4](https://img.shields.io/badge/Gaia_DR4-2%2C180_matched-indigo)
![Sectors](https://img.shields.io/badge/TESS_Sectors-S1--S109-0b7285)
![License](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/data-CC_BY_4.0-lightgrey)

Code, frozen 2,186-star cohort manifest, benchmark tables, publication figures, and saved model checkpoints for:

> **Evaluating Gaia DR4 Tables for TESS Transit Vetting: Tabular Gains, Radial-Velocity Flag Traps, and Sector-Threshold Shift**  
> **Arghya Mondal** — Department of Information Technology, Kalyani Government Engineering College, West Bengal, India

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `notebooks/01_tess_core_curation.ipynb` | Queries NASA Exoplanet Archive TOI catalog (retrieved Dec 24, 2026) and MAST 2-min SPOC LC/TP products; extracts 128-bin folded, single-epoch, and secondary-eclipse windows, 11×11×4 pixel stamps, and diagnostic scalars for 2,186 unique host stars (S1–S109). |
| `notebooks/02_gaia_dr4_assembly.ipynb` | Cross-matches hosts via MAST TIC v8.2 and Gaia `DR2 -> DR3 -> DR4` neighbourhood bridges, probes and fetches 8 Gaia DR4 ESA TAP tables (2,180 matched within 7.2"), and builds leak-free 5-fold CV and `>= S61` chronological splits. |
| `notebooks/03_benchmark_diagnostics_and_blind_inference.ipynb` | End-to-end modeling, evaluation, diagnostics, saved bundle, and blind inference (all executed outputs preserved). |
| `data/` | Frozen cohort manifest (`tess_gaia_dr4_catalog_v2.csv`), aligned tensors (`tess_gaia_dr4_dataset_v2.npz`, `allow_pickle=False`), and provenance (`tess_gaia_dr4_provenance_v2.json`). |
| `results/` | Main 38-row `cv_metrics_main.csv`, bootstrap CIs, hard-slice/holdout/ablation CSVs, blind predictions, and 300 DPI figures (`fig1`–`fig4`). |
| `checkpoints/final_model_bundle_v2.zip` | Saved 5-fold × 3-seed PyTorch weights, HistGBT/LightGBM models, fold scalers, stackers, and conformal calibrators (14.15 MB). |

### Inside `03_benchmark_diagnostics_and_blind_inference.ipynb`

1. **Main 5-Fold CV Benchmark (Offline GPU):** `M0`–`M7`, `A1`–`A3`, `T1`–`T5`, `H1`, paired bootstrap 95% CIs, hard slices, `>= S61` holdout, single-feature scan, and `fig1`–`fig3`.
2. **Referee Diagnostics & Table-Group Ablation:** `< S61` vs. `>= S61` shift audit, disposition breakdown, `rv_invalid_reason` bitmasks (`n = 64`), `Rec@5%FPR` & confusion matrices, Mondrian 90% conformal check, sequential Gaia DR4 table-group ablation, and `fig4`.
3. **Saved-Bundle Training (Offline GPU):** `final_model_bundle_v2.zip`, confounder-free `L3`/`H2`, and negative ablations (`M5_no_img2d`, `M5_no_avail_flags`).
4. **Blind Out-of-Sample Inference (CPU + Internet):** 50 unconfirmed `PC`/`APC` TOIs + Sector 98 single-transit M-dwarf `TIC 178994149`.
5. **Faint-Star Unflagged RV Audit (CPU + Internet):** Verification of `RV_DR4` and live ESA TAP audit of 5 faint unflagged high-amplitude RV targets.

---

## Headline Five-Fold CV Summary

*`n = 2,186` unique host stars (`2,180` Gaia DR4-matched).*

| Task | Model | Feature Regime | ROC AUC | F1 | Brier | Rec@5%FPR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Stacked | `M1_tess_full` | TESS (no primary LC SNR) | 0.8771 | 0.8126 | 0.1440 | 0.483 |
| Stacked | `M3_gaia_phys_only` | Gaia DR4 physics only | 0.8595 | 0.8141 | 0.1497 | 0.410 |
| Stacked | `M5_gated_masked_nobias` | Confounder-free (gated NN) | 0.9457 | 0.8908 | 0.0916 | 0.739 |
| Stacked | `T3_hgb_tess_gaia_nobias` | Confounder-free (HistGBT) | 0.9279 | 0.8695 | 0.1053 | 0.659 |
| Stacked | **`H1_hybrid_nn_tree_nobias`** | **Confounder-free (`M1+M5+T3`)** | **0.9523** | **0.8970** | **0.0838** | **0.776** |
| Stacked | `T5_lgb_all_no_vpt` | + Confounders + LC SNR (LightGBM) | 0.9527 | 0.8905 | 0.0841 | — |
| Single-epoch | `M1_tess_full` | TESS (no primary LC SNR) | 0.8121 | 0.7697 | 0.1764 | 0.366 |
| Single-epoch | `M5_gated_masked_nobias` | Confounder-free (gated NN) | 0.9223 | 0.8637 | 0.1108 | 0.651 |
| Single-epoch | **`H1_hybrid_nn_tree_nobias`** | **Confounder-free (`M1+M5+T3`)** | **0.9337** | **0.8738** | **0.1006** | **0.677** |
| Single-epoch | `T5_lgb_all_no_vpt` | + Confounders + LC SNR (LightGBM) | 0.9454 | 0.8888 | 0.0901 | — |

*Separate saved-bundle confounder-free run: `L3_lgb` = 0.9288 (Stacked) / 0.9254 (Single-epoch); `H2` = 0.9528 / 0.9350.*

---

## Quick Reproduction

To reproduce all tables and figures offline without re-querying MAST or ESA archives:

```bash
pip install -r requirements.txt
```

Then run Sections 1–3 of `notebooks/03_benchmark_diagnostics_and_blind_inference.ipynb` against `data/tess_gaia_dr4_dataset_v2.npz` and `data/tess_gaia_dr4_catalog_v2.csv`.

*Tested on Python 3.13, PyTorch 2.11.0+cu130, NVIDIA T4 GPU.*

---

## License

- **Code & notebooks:** MIT License (`LICENSE`).
- **Derived benchmark tables, tensors, and figures:** CC BY 4.0 (underlying observations courtesy of NASA TESS/MAST, NASA Exoplanet Archive, and ESA Gaia/DPAC).
