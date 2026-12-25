# \# Evaluating Gaia DR4 Tables for TESS Transit Vetting

# 

# Code, frozen 2,186-star cohort manifest, benchmark tables, figures, and saved model checkpoints for:

# 

# > \*\*Evaluating Gaia DR4 Tables for TESS Transit Vetting: Tabular Gains, Radial-Velocity Flag Traps, and Sector-Threshold Shift\*\*  

# > Arghya Mondal — Department of Information Technology, Kalyani Government Engineering College, West Bengal, India

# 

# \## Repository Contents

# 

# \- `notebooks/01\_tess\_core\_curation.ipynb` — Queries the NASA Exoplanet Archive TOI catalog (retrieved Dec 24, 2026) and MAST 2-minute SPOC LC/TP products; extracts 128-bin folded, known-period single-epoch, and secondary-eclipse windows, 11x11x4 pixel stamps, and diagnostic scalars for 2,186 unique host stars (Sectors 1–109).

# \- `notebooks/02\_gaia\_dr4\_assembly.ipynb` — Cross-matches hosts via MAST TIC v8.2 and Gaia `DR2 -> DR3 -> DR4` neighbourhood bridges, dynamically probes and fetches 8 Gaia DR4 ESA TAP tables (2,180 matched within 7.2"), and builds leak-free 5-fold CV and `>= S61` chronological splits.

# \- `notebooks/03\_benchmark\_diagnostics\_and\_blind\_inference.ipynb` — Contains all modeling and evaluation stages (executed outputs preserved):

# &#x20; - \*\*Cell 1:\*\* Main 5-fold CV benchmark (`M0`–`M7`, `A1`–`A3`, `T1`–`T5`, `H1`), paired bootstrap 95% CIs, hard slices, `>= S61` holdout, single-feature scan, and `fig1`–`fig3` (GPU, offline).

# &#x20; - \*\*Cell 2 (originally Cell 3):\*\* Shift audit (`< S61` vs `>= S61`), disposition breakdown, `rv\_invalid\_reason` bitmasks (`n=64`), `Rec@5%FPR` \& confusion matrices, Mondrian 90% conformal check, sequential Gaia DR4 table-group ablation, and `fig4`.

# &#x20; - \*\*Cell 3 (originally Cell 4):\*\* Saved-bundle trainer (`final\_model\_bundle\_v2.zip`), confounder-free `L3`/`H2`, and negative ablations (`M5\_no\_img2d`, `M5\_no\_avail\_flags`).

# &#x20; - \*\*Cells 4–6 (originally Cells 5–7):\*\* Blind inference on 50 unconfirmed `PC`/`APC` TOIs + Sector 98 single-transit M-dwarf `TIC 178994149`, and live ESA TAP verification of 5 faint unflagged high-amplitude RV targets (CPU, internet on).

# \- `data/` — Frozen cohort manifest (`tess\_gaia\_dr4\_catalog\_v2.csv`), aligned tensors (`tess\_gaia\_dr4\_dataset\_v2.npz`, `allow\_pickle=False`), and provenance metadata.

# \- `results/` — Full 38-row `cv\_metrics\_main.csv`, bootstrap CIs, hard-slice/holdout/ablation CSVs, blind predictions, and 300 DPI publication figures (`fig1`–`fig4`).

# \- `checkpoints/final\_model\_bundle\_v2.zip` — Saved 5-fold x 3-seed PyTorch weights, HistGBT/LightGBM models, scalers, stackers, and conformal calibrators.

# 

# \## Headline Five-Fold CV Summary (`n = 2,186` hosts; `2,180` Gaia DR4-matched)

# 

# | Task | Model | Feature Regime | ROC AUC | F1 | Brier | Rec@5%FPR |

# | :--- | :--- | :--- | :---: | :---: | :---: | :---: |

# | Stacked | `M1\_tess\_full` | TESS (no primary LC SNR) | 0.8771 | 0.8126 | 0.1440 | 0.483 |

# | Stacked | `M3\_gaia\_phys\_only` | Gaia DR4 physics only | 0.8595 | 0.8141 | 0.1497 | 0.410 |

# | Stacked | `M5\_gated\_masked\_nobias` | Confounder-free (gated NN) | 0.9457 | 0.8908 | 0.0916 | 0.739 |

# | Stacked | `T3\_hgb\_tess\_gaia\_nobias` | Confounder-free (HistGBT) | 0.9279 | 0.8695 | 0.1053 | 0.659 |

# | Stacked | \*\*`H1\_hybrid\_nn\_tree\_nobias`\*\* | \*\*Confounder-free (`M1+M5+T3`)\*\* | \*\*0.9523\*\* | \*\*0.8970\*\* | \*\*0.0838\*\* | \*\*0.776\*\* |

# | Stacked | `T5\_lgb\_all\_no\_vpt` | + Confounders + LC SNR (LightGBM) | 0.9527 | 0.8905 | 0.0841 | — |

# | Single-epoch | `M1\_tess\_full` | TESS (no primary LC SNR) | 0.8121 | 0.7697 | 0.1764 | 0.366 |

# | Single-epoch | `M5\_gated\_masked\_nobias` | Confounder-free (gated NN) | 0.9223 | 0.8637 | 0.1108 | 0.651 |

# | Single-epoch | \*\*`H1\_hybrid\_nn\_tree\_nobias`\*\* | \*\*Confounder-free (`M1+M5+T3`)\*\* | \*\*0.9337\*\* | \*\*0.8738\*\* | \*\*0.1006\*\* | \*\*0.677\*\* |

# | Single-epoch | `T5\_lgb\_all\_no\_vpt` | + Confounders + LC SNR (LightGBM) | 0.9454 | 0.8888 | 0.0901 | — |

# 

# \*(Separate saved-bundle confounder-free run: `L3\_lgb` = 0.9288 / 0.9254; `H2` = 0.9528 / 0.9350.)\*

# 

# \## Quick Reproduction

# 

# To reproduce all tables and figures offline without re-querying MAST or ESA archives, install `requirements.txt` and run Cells 1–3 of `notebooks/03\_benchmark\_diagnostics\_and\_blind\_inference.ipynb` against `data/tess\_gaia\_dr4\_dataset\_v2.npz` and `data/tess\_gaia\_dr4\_catalog\_v2.csv` (tested on Python 3.13, PyTorch 2.11.0+cu130, NVIDIA T4 GPU).

# 

# \## License

# 

# \- \*\*Code \& notebooks:\*\* MIT License (`LICENSE`).

# \- \*\*Derived benchmark tables, tensors, and figures:\*\* CC BY 4.0 (underlying observations courtesy of NASA TESS/MAST, NASA Exoplanet Archive, and ESA Gaia/DPAC).



