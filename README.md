# Pulse-Level Calibration and Coherence Characterization of a Remotely Operated Transmon Qubit

Roee Pelech and Ward Kheshan (equal contribution), with Sara P. Gandelman (PI, corresponding author: sarag@mail.tau.ac.il), Tel Aviv University

## Abstract

This repository contains the data and analysis code for our lab paper. The paper reports the remote calibration and characterization of qubit Q1 of the IQCC *qolab* superconducting processor, operated at the pulse level with QUA on a Quantum Machines OPX1000. All measurements were taken in one session on 1 December 2026.
The experiment covers readout-resonator and two-tone qubit spectroscopy, time-Rabi calibration of a π pulse, single-shot IQ state discrimination, a repeated-π-pulse fidelity estimate, and the coherence times T1, T2* (Ramsey) and T2 (Hahn echo). An elective Rabi chevron measures the qubit frequency to 5 kHz.
Every figure in the paper (Figs. 1–10) and every number in the text is produced by the scripts in `analysis/`, working from the raw I/Q records in `data/`.

## How to reproduce the figures

```bash
pip install numpy scipy pandas matplotlib
cd analysis
python fig1_setup.py
python s2_spectroscopy.py
python s3_rabi_readout.py
python s4_lifetimes.py
python s5_chevron.py
```
Each script prints its fit results and writes PDF and PNG figures to `figures/`.

## File descriptions

### `analysis/`
| File | Description | Inputs | Outputs |
|---|---|---|---|
| `common.py` | Shared plotting style, paths, hardware constants (up-converter frequencies from the device configuration) and plotting helpers. | – | – (imported by the other scripts) |
| `fig1_setup.py` | Draws the schematic measurement chain and the pulse sequences. | none | `figures/fig1_setup.pdf` (Fig. 1) |
| `s2_spectroscopy.py` | Resonator: Lorentzian dip fit to the magnitude (primary) and a complex notch-model fit to I and Q in ±1.5 and ±3 MHz windows (line-shape cross-check). Qubit: exact replica of the notebook fit (common Lorentzian in I and Q, robust soft-L1 loss) plus a plain least-squares refit, a pairs bootstrap of the robust fit (300 resamples), and a finite-duration (20 µs) Bloch-equation model of the power-broadened line. Prints f_r, κ/2π, Q_L, f_01 and FWHM, and compares them with the configuration file. | `data/section2/resonator_raw_data.csv`, `qubit_raw_data.csv` | `figures/fig2_resonator.pdf` (Fig. 2), `fig3_qubit_spectroscopy.pdf` (Fig. 3) |
| `s3_rabi_readout.py` | Builds the discrimination axis and threshold from the single shots, then fits a two-Gaussian mixture by maximum likelihood (separation, overlap error, wrong-state fractions, effective temperature). Gives the binomial uncertainty of F_RO and a held-out (50/50 split) check. Fits the Rabi trace on the single-shot population scale with a damped cosine, with a profile-likelihood interval for the decay rate. Fits the π train with P1(N) = C − (A/2)p^N cos(πN) and binomial errors, giving F_pop = (1+p)/2 and the fit p-value, and profiles a coherent error ε for a 95% upper limit. | `data/section3/part1_rabi_raw.npz`, `part2_shots_raw.npz`, `part3_pi_train_raw.npz` | `figures/fig4_rabi.pdf` (Fig. 4), `fig5_readout.pdf` (Fig. 5), `fig6_pitrain.pdf` (Fig. 6) |
| `s4_lifetimes.py` | Converts the raw I/Q to population using the idle and π references of each batch. Fits T1, Ramsey (Gaussian and exponential envelopes) and echo. Fits the Ramsey fringe phase separately for each acquisition batch and a global model with one phase per batch. Determines both Ramsey branches. Computes T_φ with its uncertainty, T2/2T1 and the predicted Rabi envelope, and compares the timescales (programmed 96 ns pulse, Rabi decay included) with the 2048-bit Shor depth (Gidney & Ekerå 2021). | `data/section4/part1_T1_raw.npz`, `part2_ramsey_raw.npz`, `part3_echo_raw.npz` | `figures/fig7_coherence.pdf` (Fig. 7), `fig8_ramsey_phase.pdf` (Fig. 8), `fig9_timescales.pdf` (Fig. 9) |
| `s5_chevron.py` | Checks the pilot references, fits the per-row Rabi frequencies with √(f0² + δ²) and the contrasts with a Lorentzian (with p-values), refits without the three most deviant rows, quantifies the centre bias from a frequency-dependent drive strength, and runs a block bootstrap of the whole pipeline (300 replicates; blocks resampled within each batch, references recomputed), giving the covariance of the two centre estimates, the drive-strength slope and the model-conditional centre. Plots the chevron. | `data/section5/chevron_grid.csv`, `trace_fits.csv`, `pilot_53.566_MHz.npz` | `figures/fig10_chevron.pdf` (Fig. 10) |

### `data/`
| Folder / file | Content |
|---|---|
| `section2/resonator_raw_data.csv`, `qubit_raw_data.csv` | Averaged I, Q (V) versus IF (MHz) for the two spectroscopy sweeps. |
| `section2/*_fit.csv`, `fit_results.json/txt`, `all_results.npz`, `*_graphs.png` | Fits and figures saved by the acquisition notebook. |
| `section3/part1_rabi_raw.*` | Averaged I, Q versus drive duration (16–2000 ns). |
| `section3/part2_shots_raw.*` | 5000 single-shot (I, Q) pairs for each prepared state. |
| `section3/part3_pi_train_raw.*` | Assigned P1 and averaged I, Q versus number of π pulses (0–40). |
| `section3/results.json`, `*_residuals.*`, `*.png` | Results and figures of the acquisition notebook. |
| `section4/part{1,2,3}_*_raw.*` | Averaged I, Q versus delay for T1, Ramsey and echo, with the idle/π reference pair and size of every batch. |
| `section4/results.json`, `*_residuals.*`, `*.png` | Results and figures of the acquisition notebook. |
| `section5/batch_0*.npz` | Raw demodulated I/Q of the chevron (12 blocks × rows × 89 durations) with per-block idle/π references. |
| `section5/chevron_grid.csv` | Reference-normalized population for every (drive IF, duration) point, with standard errors. |
| `section5/trace_fits.csv`, `chevron_fit.json` | Per-row damped-cosine fits and the generalized-Rabi fit of the acquisition code. |
| `section5/pilot_53.566_MHz.npz`, `pilot_reference_check.npz`, `readout_reference_check.csv`, `settings.json`, `replay_settings.json`, `verified_pilot.json` | Pilot scan, reference checks and acquisition settings. |

### `notebooks/` (acquisition code run on the hardware, 1 Dec 2026)
| File | Description | Inputs | Outputs |
|---|---|---|---|
| `section2_spectroscopy.ipynb` | Resonator IF sweep and qubit two-tone sweep (half-amplitude saturation pulse) with fits. | `config_qolab.py`, IQCC token | `data/section2/*` |
| `section3_rabi_discrimination.ipynb` | Time Rabi, π pulse on the 4 ns grid with amplitude correction, interleaved single shots, repeated π pulses. | `config_qolab.py`, IQCC token | `data/section3/*` |
| `section4_lifetimes.ipynb` | T1, Ramsey (virtual detuning via `frame_rotation_2pi`), Hahn echo, each batch with idle/π references; timescale comparison. | `config_qolab.py`, IQCC token | `data/section4/*` |
| `section5_rabi_chevron.ipynb` | Pilot scan, π-reference check and the block-averaged chevron (hardware, simulation or replay mode). | `config_qolab.py`, IQCC token (hardware mode) | `data/section5/*` |

The IQCC API token has been removed from every notebook. Provide yours through the environment variable `IQCC_API_TOKEN` or at the prompt. `config_qolab.py` is the course configuration file and is not included.

## Notes
- Ramsey virtual detuning: the sign convention follows the QUA definition of the frame phase (Quantum Machines documentation, "Phase and Frame in QUA"), in which the frame phase adds to the element's lab phase; `frame_rotation_2pi(+δτ)` before the second π/2 pulse therefore emulates a drive at f_d + δ.
- The finite-pulse spectroscopy linewidths are defined by the outermost crossings of half the global peak population on a 2 kHz detuning grid (see `s2_spectroscopy.py`).
- All frequencies in the data files are intermediate frequencies (IF). The absolute frequency is 5.200 GHz + IF for the qubit drive and 6.150 GHz + IF for the readout.
- The Section 5 settings record the chevron detunings relative to an older qubit IF (71.912 MHz). The absolute drive IFs in `chevron_grid.csv` are correct and are the values used in the analysis.
