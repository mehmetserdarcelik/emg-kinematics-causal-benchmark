# Delay-aware fusion of surface EMG and kinematic feedback

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23590654.svg)](https://doi.org/10.5281/zenodo.23590654)

Code and derived results for the article

> M. S. Çelik, *Delay-aware fusion of surface EMG and kinematic feedback for upper-limb velocity prediction*, manuscript in preparation (2026).

Joint velocity is predicted 100 ms ahead from two participant-specific predictors: a ridge regression on delayed kinematics and a causal temporal convolutional network on surface EMG. Their predictions are combined with a weight that depends on the age of the kinematic information. The weight curve is learned from the other participants. The method is evaluated offline on the open dataset of Quesada et al. (17 participants, random single- and multi-joint movements against a viscous exoskeleton field; https://doi.org/10.5281/zenodo.11209324) under simulated delays of 0-160 ms.

The repository also contains the earlier benchmark on which the article builds (*When does surface EMG add value for decoding joint kinematics?*, version 1.1.0: https://doi.org/10.5281/zenodo.23690468): EMG decoding with ridge, LSTM and TCN models, the comparison with joint torque, prediction horizons and window lengths.

## Contents

| Path | Content |
|---|---|
| `src/` | Data loading, causal EMG features, models, all analyses, statistics, tables and figures |
| `tests/test_causality.py` | Tests of the causal feature extraction (all window lengths) and of the network |
| `results/` | Per-participant results of every analysis and the derived summary tables; `results/delay_schedule/` belongs to the article |
| `paper_fusion/` | Generated tables, figures and supplementary material of the article |
| `paper/` | Generated tables, figures and supplementary material of the earlier benchmark |
| `reproduce.py` | Runs the pipeline (summary stage by default, `--all` for everything) |

The raw dataset is **not** included. `src/download.py` downloads it from Zenodo (about 1.4 GB), checks the MD5 checksum and extracts it to `data/`.

## Quick start: tables and figures

```bash
pip install -r requirements.txt
python src/download.py      # needed for Fig. 1b and Supplementary S1-S2
python src/data.py          # builds the data cache (cache/SXX.npz)
python reproduce.py
```

This recomputes the summary tables from the per-participant results in `results/` and writes `paper_fusion/` and `paper/` in a few minutes on a CPU.

## The fusion analysis from the saved predictions

The predictions of the EMG network are included (`results/latefusion/preds*_SXX.npz`), so the complete fusion analysis can be repeated without a GPU once the dataset has been downloaded and the data cache has been built (see above). `tmp/robust` and `tmp/extra` must be empty before each run:

```bash
python src/delay_schedule.py                    # weight curves, variable delay, comparators, statistics
python src/delay_schedule_robust.py tmp/robust  # two-parameter rule, consistent data stream
python src/delay_schedule_extra.py tmp/extra    # group inverse-error weights, wrong delay, share of the remaining error
python src/weight_spread.py                     # optimal weights of the individual participants
python src/packet_loss_check.py                 # samples without undetected packet loss
python src/fusion_tables.py
python src/fusion_figures.py
python src/fusion_supplement.py
```

| Script | Article | Output |
|---|---|---|
| `data.py`, `emgfeat.py`, `featw.py` | 2.1-2.2 | data cache, causal features |
| `run_latefusion.py` and `run_latefusion.py round2` (GPU) | 2.2, 2.7 | `results/latefusion/preds*_SXX.npz` |
| `delay_schedule.py` | 2.3-2.5, 2.7-2.8, 3.2-3.5 | `results/delay_schedule/{per_subject,per_delay,schedule,tests}.csv` |
| `delay_schedule_robust.py`, `delay_schedule_extra.py`, `weight_spread.py` | 2.3-2.4, 2.6-2.7, 3.1-3.5 | `results/delay_schedule/{robust,extra}_*.csv`, `weight_spread.csv` |
| `packet_loss_check.py` | 2.7, 3.5, Supplementary S1.3 and S8 | `results/extra/constant_runs.csv`, `results/delay_schedule/packet_loss.csv` |
| `k_checks.py`, `k_analysis.py` | 2.6, 3.1 (linear test) | `results/k_checks/`; `linear_test.csv` holds the 12 pre-specified comparisons |
| `causal_kin_check.py` | 3.5 (additional causal filter) | `results/latefusion/causal_kin*.csv` |
| `run_extra.py wsweep`, `aggregate.py`, `window_dropout_check.py` | Supplementary S5 | `results/extra/wsweep_*.csv`, `results/latefusion/window_dropout*.csv` |
| `run_kintcn.py`, `run_loso_v2.py`, `time_audit.py`, `dropouts.py`, `filter_evidence.py`, `timing.py` | Supplementary S1-S2, S4, S6-S7 | `results/` |
| `fusion_tables.py`, `fusion_figures.py`, `fusion_supplement.py` | Tables 1-2, Figs. 1-4, Supplementary | `paper_fusion/` |

`python reproduce.py --all` runs everything from the raw data, including the earlier benchmark, in the order listed in `reproduce.py`. The model training takes several days on a single consumer GPU (NVIDIA RTX 2070 SUPER). Per-participant outputs that already exist are skipped; delete the corresponding files in `results/` to recompute them. GPU load and temperature can be limited with `GPU_DUTY` (e.g. `0.5`), `GPU_TEMP_HIGH` and `GPU_TEMP_LOW` (see `src/deep.py`).

## Changes in version 2.0.0

- **Correction.** For window lengths of 25 and 75 ms, the first feature vector of each trial was computed from an incompletely filled window instead of being marked as invalid (`src/emgfeat.py`). All networks and ridge models with these windows were computed again. The other window lengths are not affected. Earlier results for these two windows (version 1.1.0) differ slightly. A test for this error was added.
- **New.** Delay-aware fusion and its robustness analyses, tables, figures and supplementary material.
- Summary tables in `results/` are no longer read together with the per-participant files when the pipeline is repeated.

## Notes on the dataset

The data audit (Supplementary S1-S2) found issues that are handled in the code:

- **MJ angular velocities** are provided in rad per sample (100 Hz). `src/data.py` multiplies them by 100.
- **MVC files** contain processed envelopes, not raw EMG. MVC normalisation is therefore not used.
- **Wireless packet loss** (runs of at least 20 identical raw values, 10 ms) is detected online and handled causally (`src/emgfeat.py`). Runs of 15 identical values, probably single lost packets, are frequent and are **not** detected; `src/packet_loss_check.py` examines their effect on the main result.
- **The provided kinematics are very likely zero-phase filtered.** Delayed kinematic inputs therefore still contain some information from the future, and the delays are nominal.

## Licence

Code: MIT. Derived results (`results/`, `paper/`, `paper_fusion/`): CC BY-SA 4.0, the licence of the underlying dataset. See `LICENSE`.

## Citation

If you use this code, please cite the article (details will be added on publication), this archive and the dataset:

M. S. Çelik, *Code and derived results: Delay-aware fusion of surface EMG and kinematic feedback for upper-limb velocity prediction*, Zenodo, 2026. https://doi.org/10.5281/zenodo.25845239 (version 2.0.0); https://doi.org/10.5281/zenodo.23590654 (all versions)

L. Quesada, D. Verdel, O. Bruneau, B. Berret, M.-A. Amorim, N. Vignais, *A dataset for the investigation of upper limb torque prediction from EMG signals*, Zenodo, 2024. https://doi.org/10.5281/zenodo.11209324
