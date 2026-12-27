# Leap Frogs: Beam-Driven Si Jumps Reveal the Si–C Force Field in Graphene

[![Beam-driven MD of Si in graphene next to the same region of the real STEM movie](video/beam_md/beam_md_film_edge_s3.gif)](video/beam_md/beam_md_film_edge_s3.gif)

*The measured movie (left) and a simulated one of the same region (middle: as a STEM image, right: ball-and-stick
model), first 25 frames. The simulation starts from the Si atoms and holes of the movie's first frame and is then
molecular dynamics with our fine-tuned MACE model, driven by electron impacts drawn from the 100 kV beam on the C atoms
next to Si and at the hole edges; no rate in it is fitted to the movie. The holes grow at a similar rate (4.6 atoms lost
per frame in the simulation, 3.6 in the movie) and Si at hole edges jump nearly as often (0.16 vs 0.19 per frame). Si embedded
in intact lattice jump about half as often as in the movie, and the movie's Si disappear far more often
([`ff22/RESULTS.md`](ff22/RESULTS.md), last three sections). The full-resolution video is made by
[`beam_md_viz.py`](ff22/6_beam/beam_md_viz.py).*

Entry for the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(Dec 15–17, 2026), challenge **2.2 Graphene Force-Field Discovery**.

From a 50-frame HAADF-STEM movie of Si-doped graphene (100 kV, 33.5 s per frame; Valleti, Ziatdinov and Kalinin,
Sci. Adv. 7, eabd5084, 2021) we measure two things, **how long the Si–C bond is** and **how much energy it takes to
break it**, and then test which atomistic model (MACE, GFN2-xTB, DFT) gets both right on data the fits never saw.

| Deliverable | File |
|---|---|
| Summary (2 pages + references) | [`paper/summary.pdf`](paper/summary.pdf) |
| Supplementary figures | [`paper/supplement.pdf`](paper/supplement.pdf) |
| 2-minute video | uploaded separately with the submission; built by [`video/make_video.py`](video/make_video.py), text in [`video/narration.md`](video/narration.md) |
| All numbers, with the script behind each | [`ff22/RESULTS.md`](ff22/RESULTS.md) |
| Shorter report | [`ff22/WRITEUP.md`](ff22/WRITEUP.md) |
| Interactive notebook (marimo) | [`notebooks/forcefield.py`](notebooks/forcefield.py) |

Code, analyses and texts were produced with AI assistance (Claude, Anthropic) under the team's direction.

## Model versions (active learning)

**The hackathon version is v2.** It is the fine-tuned MACE model behind the submission (tag `submission-deadline`): the rate predictions below, the
simulated movie above, the summary and the video. v1 was the first round, also trained during the hackathon. Everything from
v3 on was made after the deadline and is not part of the submission.

Each round starts from [MACE-MP-0](https://arxiv.org/abs/2401.00096) (medium) and adds DFT frames (PBE, CP2K) from places where the
models so far were untested or wrong.

| Version | When | DFT frames added | Total | What was added, and why | Outcome |
|---|---|---|---|---|---|
| v1 | hackathon, Dec 16 | 262 | 262 | straight kicks on a C next to Si and in pristine graphene, thermal motion | good for the kicks it was trained on, about 2 eV too soft for sideways kicks |
| **v2 (hackathon version)** | hackathon, Dec 16 | +629 | 891 | kicks in many directions, run with v1 just below and above its thresholds | force error in held-out directions 2–3× lower; used for the submission |
| v3 | Dec 22 | +1430 | 2321 | kicks run with v2, now also at 4-fold and edge Si; strained and hot sheets | lower errors on all held-out kicks, but breaks down in long beam simulations |
| v3.1 | Dec 22 | +13, and 100 recalculated | 2334 | no new round: wrong DFT energies corrected, training continued from v3 | agrees with DFT in 14 of 15 kicks from the same start |
| control | Dec 23 | none | 2334 | the v3.1 data, trained from scratch, to test the effect of the wrong energies | far more stable than v3 (and later v4) in long simulations |
| v4 | Dec 24 | +213 | 2547 | hole edges and neighbouring Si, where v2 and v3 disagreed | force error at an unseen hole 3× lower than the control, but less stable than the control in long simulations |
| v5 | Dec 26 | +125 | 2672 | the moments just before breakdowns of v4 and the control; trained twice (seeds 0 and 1) | by far the most stable: 1 of 1110 hits failed up to frame 25 (control: 9 of 864). Agrees with DFT in 12 (seed 0) and 13 (seed 1) of 15 kicks, no better than v4. Loses atoms faster than the movie after frame 25 |

[![Simulation with the control model next to the same region of the real movie, 35 frames](video/beam_md/beam_md_control_edge_s2.gif)](video/beam_md/beam_md_control_edge_s2.gif)

*Made after the hackathon, with the control model: 35 frames instead of 25, same start and same beam as the movie at the top. The damage
grows at a similar pace: 109 atoms lost in the simulation (566 → 457), about 100 in the movie (568 → 468, counted by the atom finder,
which scatters by 10–30 atoms from frame to frame). This is one of four runs, cut at frame 35, because after that it loses atoms faster
than the movie. All four runs end in a breakdown of the model (after frames 12, 29, 35 and 45). Five of the 356 hits shown made the model
fail and were left out of the simulation. The arrows show where a Si atom sits somewhere else than in the last frame; with 33.5 s
between frames this is the net move, not the number of jumps. A short repulsion between very close C atoms was added to the model.*

Counts are training plus validation frames; held-out test frames are extra. Each version except v5 was trained once, so small
differences between them can be chance. The code, data and detailed
results for v3 and later are not in this repository yet; [`ff22/RESULTS.md`](ff22/RESULTS.md) covers the hackathon version.

## Main results

| Quantity | Result | Checked against |
|---|---|---|
| Si–C length of 3-fold Si, seen from above | **1.62 ± 0.05 Å** (image fit of 38 averaged sites) | simulated images with known answer; MACE-MP-0 1.58 Å; fine-tuned MACE 1.61 Å |
| Si–C bond-length parameter of the force field | **1.91 Å** (1.77–2.09) | 4-fold and edge Si structures not used in the fit (bond lengths within 2 %) |
| Jump or loss of a 3-fold Si per frame | **0.19** (0.16–0.22), n = 239 | first half of the movie predicts 10 of 12 event counts in the second half |
| Displacement threshold of a C next to Si | **16.4–17.1 eV** (pristine C: about 21 eV) | DFT (PBE), GFN2-xTB and a DFT-trained MACE model lie inside the movie's band |
| Jump rate from a DFT-trained MACE model, nothing fitted to the movie | **0.18 per frame** (observed 0.19) | DFT kicks in directions held out of the training |
| Ratio of jump rates at 60 and 55 kV, same model | **9.8** | 9.9 ± 1.5 (Tripathi et al., Nano Lett. 18, 5319, 2018) |
| Forecast | about 5× fewer jumps per electron at 80 kV than at 100 kV | not yet measured |

![The fitted force field](ff22/results/final_laws.png)
*Bond-stretch energy and force for C–C and Si–C, and the image fit that fixes the Si–C length.*

![Kick thresholds from four models against experiment](ff22/results/ladder_nice_video.png)

<img src="ff22/results/kv_forecast.png" width="520" alt="Predicted Si jump cross-section against beam voltage">

### How the method works, in short
- **Images, not atom positions.** Each frame averages over 33.5 s, so the spread of bond lengths is localisation noise
  (0.08 Å), not thermal motion, and the beam keeps the sample out of equilibrium. Boltzmann inversion of bond-length
  histograms is therefore invalid. The atom finder is also biased next to the bright Si. We fit simulated HAADF images
  of relaxed structures to averaged image patches instead.
- **Force field.** A Keating-type valence force field in torch (Morse stretch, angle bend, out-of-plane term). C–C
  terms are force-matched to MACE-MP-0, the Si–C length comes from the image fit.
- **Bond breaking.** Si atoms are tracked through the movie. Jump rate ÷ electron dose gives a cross-section, and
  McKinley–Feshbach knock-on theory with thermal vibration turns it into a displacement threshold.
- **Model test.** Kick molecular dynamics (one C gets the energy an electron would transfer) with MACE-MP-0, GFN2-xTB,
  DFT (CP2K) and a MACE model fine-tuned on DFT kicks. The threshold varies with lattice vibration by about 1 eV;
  including this spread is what gives the measured energy dependence at 55–60 kV.

### Limitations
- The absolute jump rate at 60 kV (Susi et al., PRL 113, 115501, 2014) is 7× above the model. A localised electronic
  excitation could supply the missing ≈ 1 eV (TDDFT on a flake: 1.1–1.4 eV), but we have no dynamical model of it.
- Simulated jumps move the Si by one bond (1.4–1.5 Å), as observed (1.35 Å), but the observed jump directions do not
  follow the bond directions. The jump mechanism is an assumption from DFT-MD, not a result of the movie.
- The hackathon version (v2) looked about 1 eV too soft in two kick directions, but that comparison was not fair: model and DFT
  started from different structures. In a later test from the same start, v3.1 agrees with DFT in 14 of 15 kicks and the control
  model in 12 of 15 (does an atom jump or stay?). In every miss the model lets the atom go too easily, close to the threshold.
  v2 was not tested again this way; if it were 1 eV too soft in all directions, its 100 kV rate would drop to 0.12 per frame.
- A top view cannot measure how far the Si sticks out of the sheet. The beam current is nominal (20 pA); ±30 % moves
  the threshold by about 1 eV. Edge and 4-fold Si dynamics are not modelled.

## Running the code

### 1. Install
Python 3.10–3.12. A CPU is enough for everything except the cluster jobs listed below.

```bash
git clone https://github.com/FreeedericSchubert/leap-frogs-beam-driven-si-jumps-reveal-the-si-c-force-field-in-graphene.git
cd leap-frogs-beam-driven-si-jumps-reveal-the-si-c-force-field-in-graphene
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data
Downloads the two public challenge files (55 MB) into `data/`:

```bash
python data/get_data.py
```

The scripts look for the data in `data/`, or in the folder named by the environment variable `MH3_DATA`.

### 3. Run
**Scripts are run from `ff22/`** as `python <stage>/<script>.py`. Each script starts with a docstring that says what
it does and which file it writes. Whatever folder a script lives in, it reads and writes its files in
`ff22/results/` (set up by `ff22/lib/paths.py`), so file arguments such as `models/...` or
`handoff_models/...` are relative to `ff22/results/`. Intermediate results are committed, so each stage can be
run on its own.

```bash
cd ff22
```

| Stage | Commands, in order | Writes | Time (laptop CPU) |
|---|---|---|---|
| Tracking and jump statistics | `python 2_tracking/track.py`, `python 2_tracking/si_refine.py`, `python 2_tracking/dynamics.py`, `python 2_tracking/dynamics_heldout.py`, `python 2_tracking/jump_vectors.py` | `track.npz`, `si_disp.pkl`, `dynamics.json`, `dynamics_heldout.json`, `jump_vectors.json` | minutes |
| Reference structures and force field | `python 1_images/relax_models.py`, `python 1_images/mace_set.py`, `python 1_images/fit_mace.py` | `models/`, `params_mace.json` | tens of minutes |
| Image fit of the Si–C length | `python 1_images/patches.py`, `python 1_images/fit_exp.py`, `python 1_images/fit_si_r0.py`, `python 1_images/plot_final.py` | `exp_patches.npz` (330 MB, not in git), `fit_exp.json`, `fit_si_r0.json`, `final_laws.png` | tens of minutes |
| Kick thresholds (MACE-MP-0) | `python 3_thresholds/md_threshold.py pristine 1`, `python 3_thresholds/md_threshold.py si_nb 1`, `python 3_thresholds/md_threshold.py si_nb -1` | `md_thr_*.json` | about 2 min per run |
| Fine-tuned model: geometry | `python 5_finetune/relax_v2.py` | `relax_v2.json` | 15 min |
| No-fit rate predictions | `python 3_thresholds/kv_nofit.py`, `python 3_thresholds/kv_forecast.py` | `kv_nofit.json`, `kv_forecast.json`, `kv_forecast.png` | 15 min; the forecast reuses `kv_forecast_tab.json` (delete it to recompute, about 1 h) |
| Figures | `python 3_thresholds/ladder_nice.py video`, `python 4_dft/tddft_plot.py` | `ladder_nice_video.png`, `tddft_scan.png` | seconds |

Useful options of `md_threshold.py` (environment variables): `DEVICE=cuda`, `THETA`/`PHI` for tilted kicks,
`QUENCH=1` to relax the end state, `TRAJ=1` to write a trajectory, and for the fine-tuned model
`CALC=mace_ft MACE_MODEL=handoff_models/mh3_ft_v2.model FTTAG=ft2_`. Example:

```bash
OMP_NUM_THREADS=4 CALC=mace_ft MACE_MODEL=handoff_models/mh3_ft_v2.model FTTAG=ft2_ python 3_thresholds/md_threshold.py si_nb 1 13 17
```

Checked after the restructuring of 2026-12-19 from a clean copy with the committed intermediates: the tracking
stages (`track.py` → `jump_vectors.py`, `dynamics_heldout.py`, `si_lag_check.py`), the threshold and voltage
stages that run on a laptop and the figure scripts reproduce the committed outputs (list in the commit message).
The other stages were run during the hackathon and not re-run; the times are rough.

### 4. Cluster results (not reproducible on a laptop)
DFT (CP2K: PBE and PBE0 kicks, excitation scans, TDDFT), the fine-tuning of MACE and the full angle-resolved kick maps
ran on a SLURM cluster. The job scripts are in [`ff22/cluster/`](ff22/cluster), the inputs are written by the `dft_*.py`
and `ft_*.py` scripts (`ff22/4_dft/`, `ff22/5_finetune/`), and the outputs are committed in [`ff22/results/curta_out/`](ff22/results/curta_out) and
[`ff22/results/dft_out/`](ff22/results/dft_out), so everything downstream runs without a cluster. The fine-tuned models are in
[`ff22/results/handoff_models/`](ff22/results/handoff_models) (`mh3_ft_v2.model` is the one used for the predictions).

### 5. Summary, video, notebook
```bash
cd paper && pdflatex summary.tex && pdflatex summary.tex
```
```bash
python video/make_video.py
```
```bash
marimo run notebooks/forcefield.py
```
The video needs `ffmpeg`.

## Layout
| Path | What |
|---|---|
| `data/get_data.py` | downloads the public challenge data |
| `ff22/lib/` | data loading and calibration (`common.py`: 0.1587 Å/px from the graphene FFT spot), McKinley–Feshbach cross-sections (`mf.py`), valence force field (`vff.py`), `paths.py` |
| `ff22/1_images/` | finder bias and noise, HAADF image model, image-space fit of the Si–C length, force-field fit |
| `ff22/2_tracking/` | registration and Si tracking, jump probabilities, held-out test, synthetic movie and tracking checks |
| `ff22/3_thresholds/` | kick-MD thresholds, angle-resolved cross-sections, threshold ladder, 55/60/80 kV tests and forecast |
| `ff22/4_dft/` | CP2K inputs and analysis (PBE kicks, PBE0 shift, spin, excitation, TDDFT), xTB comparison |
| `ff22/5_finetune/` | MACE fine-tuning data, training, held-out evaluation, geometry of v2 |
| `ff22/6_beam/` | beam-driven MD of the movie and its checks |
| `ff22/cluster/` | SLURM job scripts (paths inside them are those of the cluster run) |
| `ff22/results/` | every result file, figure and structure; `curta_out/`, `dft_out/`, `beam_film/`, `kick_end/`: raw cluster and MD outputs; `models/`, `handoff_models/`: structures and fine-tuned MACE models |
| `ff22/RESULTS.md` | full record, in the order things were done (sections marked SUPERSEDED were replaced later) |
| `paper/`, `video/`, `notebooks/` | summary and supplement, video builder, interactive notebook |

## Where each number of the summary comes from
Scripts in `ff22/<stage>/`, result files in `ff22/results/`, sections in [`ff22/RESULTS.md`](ff22/RESULTS.md).

| Summary | Number | Script | Result file | `RESULTS.md` section |
|---|---|---|---|---|
| Pitfalls | localisation noise 0.08 Å | `1_images/jitter.py` | printed | 1 |
| Pitfalls | finder bias, Si–C/C–C 1.11 → 1.02–1.06 | `1_images/bias_sim.py`, `bias_incoh.py` | printed | 4 |
| Force field | projected Si–C 1.62 ± 0.05 Å; recovery 0.004 (0.007) Å; r₀ 1.91 Å (1.77–2.09) | `1_images/fit_exp.py`, `synth_control.py`, `fit_si_r0.py`, `plot_final.py` | `fit_exp.json`, `fit_si_r0.json`, `final_laws.png` | 6 |
| Bond breaking | 0.16 jumps per frame (0.14–0.19), 4 % errors, synthetic 0.137 vs 0.149 | `2_tracking/si_lag_check.py`, `synth_movie.py` | `si_lag_check.json`, `synth_movie_p*.json` | Fix: jump rate from the time lag; Synthetic movie |
| Bond breaking | E_d 16.4–17.1 eV (pristine ≈ 21 eV: literature) | `2_tracking/dynamics.py` | `dynamics.json` | 7 |
| Bond breaking | 10 of 12 event counts predicted | `2_tracking/dynamics_heldout.py` | `dynamics_heldout.json` | Threshold ladder, …, held-out dynamics |
| Model test | thresholds of four models (Fig. 2 left) | `3_thresholds/ladder.py` | `ladder.json`, `ladder_paper.pdf` | Threshold ladder |
| Model test | MACE-MP-0 sideways kick ≈ 11 eV | `3_thresholds/md_threshold.py`, `ed_angle.py` | `curta_out/` | 7a, angle-resolved thresholds |
| Model test | spin part of the DFT stiffness; PBE0 shift | `4_dft/dft_spin_scan.py`, `hybrid_shift.py` | `dft_out/`, `hybrid_shift.json` | DFT check of the MACE thresholds |
| Model test | v2 ≈ 1 eV softer in two directions (different starting structures, see Limitations) | `3_thresholds/md_threshold.py` (`CALC=mace_ft`), `5_finetune/ft_v2_eval.py` | `curta_out/`, `ft_v2_eval.json` | Fine-tune v2 thresholds, spread and no-fit rate |
| Model test | v2 geometry 1.61 Å projected, 1.76 Å 3D | `5_finetune/relax_v2.py` | `relax_v2.json` | One model for both observables |
| Simulating | counting 0.17 (0.18 with spread) | `3_thresholds/kv_nofit.py` | `kv_nofit.json` | No-fit prediction at three voltages |
| Simulating | 19/35/35 % of impacts; 0.08–0.09 vs 0.15 per frame | `6_beam/beam_md.py`, `beam_md_check.py` | `beam_md_check.json` | Beam-driven MD against the analytic prediction |
| Simulating | 4.6 vs 3.6 atoms lost per frame; edge Si 0.16 vs 0.19; vanishing Si 0.15 vs 0.02 (Fig. 2 right) | `6_beam/film_start.py`, `beam_film_check.py`, `beam_film_fig.py`, `2_tracking/si_lost_check.py` | `beam_film/`, `beam_film_check.json`, `si_lost_check.json`, `beam_film_paper.png` | last three sections |
| Other voltages | 60/55 kV ratio 9.8; 60 kV 7× low | `3_thresholds/kv55_ratio.py`, `kv60_spread.py`, `kv60_joint.py` | `kv55_ratio.json`, `kv60_spread.json`, `kv60_joint.json` | 55 vs 60 kV; 60 kV with the measured spread |
| Other voltages | 80 kV 5× and 70 kV 26× fewer jumps | `3_thresholds/kv_forecast.py` | `kv_forecast.json` | Forecast |
| Other voltages | excitation 0.4 eV (sheet), 1.1–1.4 eV (TDDFT flake) | `4_dft/dft_excite_scan.py`, `excite_plot.py`, `dft_tddft_flake.py`, `tddft_plot.py` | `excite_scan.json`, `tddft_scan.json` | Electronic excitation; Localised excitation |

The supplement captions name the script behind each figure; the figures are in `ff22/results/`.

## Data and references
- Data: challenge repository [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy),
  from M. Valleti, M. Ziatdinov, S. V. Kalinin, Sci. Adv. 7, eabd5084 (2021).
- External measurements used for tests: T. Susi et al., PRL 113, 115501 (2014) and Nat. Commun. 7, 13040 (2016);
  M. Tripathi et al., Nano Lett. 18, 5319 (2018).
- Tools: MACE-MP-0 (Batatia et al., arXiv:2401.00096), abTEM (Madsen and Susi, Open Res. Eur. 1, 24, 2021), CP2K,
  GFN2-xTB (tblite), ASE.
