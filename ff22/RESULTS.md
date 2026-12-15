# Challenge 2.2: first results (2026-12-14)
Scripts: common.py, jitter.py, data_strain.py, relax_models.py (MACE-MP-0 medium, float64), model_strain.py. Models: models/*.extxyz.
Scale: 0.1587 Å/px (FFT). The data scale is calibrated on graphene, so we compare ratios to C-C (data 1.437 Å, MACE 1.4265 Å).

## 1. The bond-length histogram holds no thermal information
- Pixel dwell (µs) >> vibration period (ps), so each centroid is a time-averaged position. Thermal motion only broadens the peak.
- Frame-to-frame jitter of matched C atoms, after removing an affine fit and the local smooth distortion:
  sigma_loc ≈ 0.082 Å per coordinate, so noise alone gives a bond sd ≈ 0.117 Å.
- Observed C-C sd is 0.125 Å, which leaves ≈ 0.04 Å of real static disorder or strain.
  Boltzmann inversion of g(r) would therefore fit noise. We fit equilibrium geometry (forward model) instead.

## 2. Substitutional Si: data vs MACE. SUPERSEDED, see section 4 (finder bias)
| quantity | data | MACE Si_sub3 |
|---|---|---|
| projected Si-C / C-C (3-fold Si) | 1.106 (frames 0-39), 1.094 (40-49) | 1.109 |
| 3-fold Si-C mean, GMM main comp. (Å, data scale) | 1.594 ± 0.109 (68 %) | 1.594 |
| C-C strain, bonds 0-2 Å from Si | −2.0 ± 0.7 % | −3.2 % |
| C-C strain, bonds 2-3 Å from Si | +1.6 ± 0.3 % | +1.3 % |
| C-C strain, beyond 4 Å | ~0 (±0.4, frame-dependent up to 1 %) | < 0.15 % |
MACE gives a 3D Si-C of 1.80 Å and a Si height of +0.86 Å. A flat 3-fold Si would project at ≈ 1.80 Å (ratio 1.26), which the data rule out.
So the 2D projection already measures the out-of-plane buckling: h ≈ sqrt(1.80² − 1.59²) ≈ 0.85 Å.
No population at the flat 4-fold divacancy value (MACE 1.90 Å, ratio 1.33).
Error bars are naive SE. Frames are correlated (same atoms repeat), so the real uncertainty is larger; bootstrap over Si identities is to do.

## 3. Edge Si (≤2 C neighbours, 54 % of Si instances)
Main component 1.75 Å vs MACE flat edge Si 1.85 Å, so edge Si is shorter than this one edge model. Edge geometry and
reconstruction are not explored yet (one model only).

## Next
1. Interpretable force field: Keating-type VFF (C-C and Si-C stretch, angle bend, out-of-plane term), C-C from graphene
   literature/MACE, Si-C r0 and stiffness fitted to the data (projected ratio + strain profile). Prediction tests on held-out
   frames and on the DV4 / edge geometries and energies vs MACE (and DFT spot checks) = independent validation.
2. Bootstrap over Si identities for honest error bars; track Si across frames (hops, beam-driven).
3. Cross-check sigma_loc with abTEM images + same peak finder (optional now that jitter gives it from data).

## 4. Atom-finder bias near Si invalidates direct use of the given coordinates (update, same day)
- With topological shells (C1-C2 = bonds of Si's neighbours; data_obs.py, block bootstrap over 5-frame blocks), train frames give:
  ratio 1.106 ± 0.009, C1-C2 strain +2.5 ± 0.4 %. MACE predicts −3.2 % for C1-C2, the opposite sign.
- abTEM HAADF of MACE Si_sub3 (100 kV, 30 mrad, 80-200 mrad, source 0.45 Å, 0.159 Å/px; bias_sim.py) plus centroid finders
  (finders.py) on the noise-free image:

  | finder | ratio Si-C/C-C | C1-C2 strain |
  |---|---|---|
  | truth | 1.110 | −3.2 % |
  | centroid w = 1/2/3 px | 1.063 / 1.050 / 1.022 | −0.1 / +0.2 / +1.6 % |
  | joint multi-Gaussian | 1.077 | +3.4 % |

  The bright Si tail (peak about 4x C) pulls C1 toward Si. That shortens Si-C and stretches C1-C2, the same sign as the data.
- Consequence: the observables near Si depend on the (unknown, DL-based) finder. The data ratio 1.106 does not prove the
  0.86 Å buckling. With a centroid-like bias of about −0.06 the true ratio would be about 1.17 (h ≈ 0.7 Å), but this is finder-dependent.
- Fix: fit in image space. Average aligned experimental patches around 3-fold Si over all frames and compare with simulated
  images (MACE buckled, flat, VFF family). Calibrate probe and source on the pristine lattice. No finder in the loop.
- Far-field strain bins (> 3.5 Å) are hardly affected by the bias (< 0.3 %).

## 5. VFF built (vff.py, torch autograd, forces checked by finite differences)
- Keating form: Morse bonds (CC, SiC), (cos θ − cos θ0)² angles, out-of-plane h² for 3-fold C. Topology fixed.
- C-C terms force-matched to MACE (pristine, rattles ≤ 0.08 Å + ±1.5/3 % strains): force RMSE 0.31 eV/Å of 1.50 RMS,
  energy 12 meV/atom. r0 1.423 Å, Morse D 2.31 eV, a 2.31 1/Å (k = 24.7 eV/Å²), kθ 5.57 eV, k_oop 5.14 eV/Å².
- MACE-VFF Si terms (reference only): r0 1.918 Å, k 10.7 eV/Å², θ0 115°. Relaxed: Si-C 1.85 Å, h 0.89 Å (MACE 1.80, 0.86).
  It misses the MACE C1-C2 strain (−4.1 vs −3.2 %).
- Fitting the Si terms to data waits for the image-space observables.

## 6. Image-space fit of 3-fold Si and the data-informed Si-C law (imgmodel.py, fit_exp.py, synth_control.py, fit_si_r0.py)
- Data: 38 embedded 3-fold Si (24 frames) cut as rotated, Si-centred 12×12 Å patches (patches.py), averaged.
- Model: incoherent HAADF, aberration-free probe (100 kV, 30 mrad) ⊗ Gaussian; free Si and C amplitudes, separate widths
  for Si and C (averaging on Si blurs the neighbours more), background; fit disc r < 4.5 Å (3.0 Å as a check).
  Geometry family = VFF Si_sub3 relaxed with r0_SiC 1.50-2.20 Å (buckled), plus a flat-constrained family.
- Checks: on the noise-free abTEM image of MACE Si_sub3 the fit returns d_proj 1.578 Å (truth 1.582).
  Synthetic data at experimental N and noise: MACE truth 1.582 → 1.589 ± 0.013; flat truth 1.599 → 1.606 ± 0.013.
- Result: projected Si-C = **1.62 ± 0.05 Å** (bootstrap over instances; r_fit 3.0/4.5 Å and a looser Si selection give
  1.616-1.634). Ratio to C-C 1.14. MACE 1.582 is within 1σ. The finder-based value (1.106 × C-C ≈ 1.57 Å) is short, as
  the bias analysis (section 4) predicted.
  Even/odd frames: 1.68 ± 0.08 vs 1.58 ± 0.06 (consistent). Frames 40-49 hold only 2 instances: no usable test split.
- Buckling is NOT determined. The flat family fits slightly better, but synthetic MACE (buckled) data also prefer it in
  71 % of resamples: a single projection cannot separate h. h ≈ 0.9 Å follows only from assuming the VFF/MACE angle terms.
- Experimental contrast: Si/C amplitude about 15-22 with Si width 0.31 Å vs C 0.48 Å (Z^1.7 predicts about 4 at equal width).
  Integrated Si/C about 8. Not understood; it does not move d_proj (widths and amplitudes are free).
- Si-C law: Morse D 4.06 eV, a 1.147 1/Å (k 10.7 eV/Å²), θ0 115°, kθ 2.75 eV from MACE force matching; r0_SiC fitted to the
  image: **r0 = 1.91 (1.77-2.09) Å**. Relaxed Si_sub3: Si-C 3D 1.85 Å, h 0.88 Å (MACE 1.80, 0.86).
  So data and MACE agree within error; the data constrain r0 only to ±0.15 Å.
- Transfer (structures never used in the Si fit), VFF vs MACE:

  | structure | Si-C 3D VFF | Si-C 3D MACE | height VFF | height MACE |
  |---|---|---|---|---|
  | Si_DV4 (4-fold) | 1.94 | 1.90 | −0.45 | 0.00 |
  | Si_edge2 (2-fold) | 1.87 | 1.83 | −0.91 | 0.01 |
  | flat − buckled Si_sub3 energy | 1.67 eV | 1.04 eV | | |

  Bond lengths transfer to 2 %; the out-of-plane behaviour does not: a single θ0 for Si wrongly buckles 4-fold and 2-fold Si.
  A coordination-dependent angle term is needed for those.
- Far-field strain bins do not help: train frames give +0.1 to +0.8 %, test frames −0.3 to −1.1 %, while every VFF/MACE
  model gives |strain| < 0.6 %. Frame-to-frame scale changes (scan distortion) dominate them.
- Figure: final_laws.png (U(r), F(r) for C-C and Si-C with the 68 % band; χ² vs projected Si-C).

## 7. Beam-driven Si dynamics (track.py, si_refine.py, mf.py, dynamics.py; 2026-12-14, in progress)
- Frames registered to frame 0 (composed affine maps), then locally (median shift of C atoms 2.2-8 Å around each Si).
  Si positions refined by a Gaussian fit on the raw image. Global affine alone is not enough (C median displacement 0.33 Å).
- Per-frame Si displacement (si_disp.png): embedded 3-fold Si stay < 0.5 Å in 62 % of frames.

  | Si type | n | jump 1.1-2.9 Å | jump or loss > 1.1 Å | any move > 0.5 Å (upper bound) |
  |---|---|---|---|---|
  | 3-fold embedded | 239 | 0.15 (0.13-0.17) | 0.19 (0.16-0.22) | 0.38 |
  | 4-fold | 57 | 0.19 | 0.26 | 0.53 |
  | edge | 304 | 0.24 | 0.39 | 0.59 |

  (68 % block bootstrap over 5-frame blocks). 0.5-1.1 Å moves are ambiguous (registration tail vs real).
- Dose (Valleti 2021 methods: Nion UltraSTEM 200, 100 kV, 20 pA, 33.5 s/frame, 4.2e9 e/frame) on our 8.13 nm FOV:
  6.3e5 e/Å² per frame.
- Cross-section per 3-fold Si: 26-34 b. McKinley-Feshbach (100 kV, C, thermal 300 K classical) with knock-on of one of the
  3 C neighbours: **E_d(C next to Si) ≈ 16.4-17.1 eV** (13.6 eV if all > 0.5 Å moves are real).
  E_max(C, 100 kV) = 20.06 eV < pristine E_d ≈ 21 eV: pristine lattice stable, Si sites active, as observed.
- Noise reference (c_noise.py, c_noise.npz; 2026-12-15): the same pipeline on pristine-like C (3 C neighbours, > 5 Å from
  any Si; n = 7173 over 48 frame pairs) gives σ = 0.30 Å per coordinate, median displacement 0.33 Å, 23.6 % > 0.5 Å and
  0.33 % > 1.1 Å. So the 0.5-1.1 Å band is mostly registration/localisation noise, and the 1.1 Å jump cut leaks < 1 %.
  C is dimmer than Si, so this is an upper bound for the Si noise. si_refine.py refactor checked: si_disp.pkl identical.

## 7a. MACE-MP-0 displacement thresholds (md_threshold.py, 2026-12-15)
NVE, 160 atoms, 0.25 fs, 120 fs, float32, 0 K start; bisection to 0.44 eV. Kick along the beam axis (θ = 0).

| case | threshold (eV) | outcome above threshold |
|---|---|---|
| pristine C, +z | 18.31-18.75 | C sputtered (laptop CPU) |
| C next to 3-fold Si, +z (toward the Si bulge) | 14.38-14.82 | C sputtered; Si relaxes into the vacancy, 4-fold SiC4 (Curta) |
| C next to 3-fold Si, −z | 16.12-16.56 | rearranged: Si flips to −z, C stays bonded (bond inversion) (Curta) |

- MACE puts pristine graphene at 18.3-18.75 eV, ~2.6 eV below the experimental 21.1 eV (Meyer 2012). Taken at face value,
  MACE would let 100 kV electrons (E_max 20.06 eV, 22.1 eV with +2 v_rms) sputter pristine graphene, which is not seen.
  So MACE-MP-0 thresholds are low by ~2.6 eV here. A constant shift (rough calibration, assumes the same error at
  the Si site; to be checked by DFT) gives +z ≈ 17.2 eV, −z ≈ 18.9 eV.
- Image-derived E_d (16.4-17.1 eV) sits between the raw MACE si_nb values and close to the shifted +z value.
  Angle-resolved E_d(θ, φ) and the resulting jump probability: see below.

### Angle-resolved thresholds (Curta GPU array 27025074, 21 tasks, 0.5–5 min each on one GPU; ed_angle.py)
θ = tilt from the surface normal; φ = 0 toward the Si, 90 sideways, 180 away. Raw MACE values (eV).

| side | θ | toward Si (φ 0) | sideways (φ 90) | away (φ 180) | E_max cos²θ |
|---|---|---|---|---|---|
| +z | 0 | 14.38-14.82 | | | 20.06 |
| +z | 10 | 15.55-15.97 | 11.36-11.78 | 13.46-13.88 | 19.45 |
| +z | 20 | 17.72-18.08 | 11.24-11.60 | 14.12-14.48 | 17.71 |
| +z | 30 | > 16.57 (nothing) | 11.21-11.48 | 14.43-14.70 | 15.04 |
| −z | 0 | 16.12-16.56 | | | 20.06 |
| −z | 10 | 16.39-16.81 | 14.71-15.13 | 16.39-16.81 | 19.45 |
| −z | 20 | 16.28-16.64 | 14.12-14.48 | 16.28-16.64 | 17.71 |
| −z | 30 | 15.77-16.04 | 14.16-14.43 | 16.04-16.30 | 15.04 |

- Sideways kicks (perpendicular to the C–Si line) are the easiest: ~11.2-11.8 eV for +z, ~14.1-15.1 eV for −z.
- Predicted jump-or-loss probability per frame of a 3-fold Si (McKinley–Feshbach, 300 K, 3 C neighbours, +z/−z 50/50,
  dose 6.33e5 e/Å² per frame):

| thresholds | straight kicks only | angle-resolved |
|---|---|---|
| raw MACE | 0.256 (σ_C 15.6 b) | 0.337 (21.6 b) |
| MACE + 2.57 eV (pristine calibration, EOFFSET=2.57) | 0.105 (5.8 b) | **0.165** (9.5 b) |
| observed, jump or loss > 1.1 Å | 0.192 (0.162-0.223) | |
| observed, clear jump 1.1-2.9 Å | 0.151 (0.127-0.174) | |

- Raw MACE over-predicts (too soft). With the shift taken from pristine graphene alone and tilted kicks, the prediction
  (0.165) lies inside the observed 68 % range: an independent check of the calibrated thresholds, not a fit.
- Straight kicks alone under-predict (0.105), so tilted (mainly sideways) kicks carry a large part of the cross-section.
- Caveats: one MD run per direction (no thermal seeds), 10 directions per side, interpolated in θ and φ; the constant shift
  is an assumption that DFT should check.

### Convergence check: 200 fs + relaxed end state (Curta array 27025230, `TFS=200 QUENCH=1`)

Same 21 bisections, MD run for 200 fs instead of 120 fs, and the end state relaxed (FIRE) before it is classified, so a
run caught mid-motion is not counted as an event. Files: `curta_out/md_thr_*_T200_q.json`, `ed_angle_si_nb_T200_q*.json`.

- Pristine unchanged (18.31–18.75 eV), so the +2.57 eV shift stays. 13 of 20 Si directions unchanged.
- One large change: +z, θ = 10°, sideways 11.36–11.78 → 13.88–14.30 eV (+2.5 eV; the 120 fs run was caught mid-motion
  and relaxes back). +z θ = 20° sideways +0.7 eV; θ = 30° sideways unchanged (11.21–11.48 eV).
- Six directions drop by 0.36–0.81 eV (+z straight −0.44, +z θ = 10° toward −0.42, +z away θ = 20°/30° −0.72/−0.81,
  −z θ = 20° toward −0.36).

| thresholds | kicks | p predicted, 120 fs | p predicted, 200 fs + relax |
|---|---|---|---|
| MACE raw | straight only | 0.256 | 0.273 |
| MACE raw | angle-resolved | 0.337 | 0.346 |
| MACE + 2.57 eV | straight only | 0.105 | 0.119 |
| **MACE + 2.57 eV** | **angle-resolved** | **0.165** | **0.170** |

The prediction is converged in MD length: 0.170 vs observed 0.192 (0.162–0.223).

### Inverse step: the movie measures the MACE error at the Si site (bayes_offset.py, 2026-12-15)

Published work goes forward (DFT threshold → predicted rate → compare). Here the threshold correction at the Si site is
the unknown and the movie is the measurement: E_d(θ, φ, side) = MACE + δ_Si, same cross-section model as above,
binomial likelihood of the observed jumps (n deflated by the block-bootstrap design effect), dose uncertain by 20 %
(log-normal, marginalised), flat prior on δ_Si. Reference: δ_C = 21.1 − 18.53 = 2.57 eV (sd 0.25 eV assumed).
Files: `bayes_offset.json`, `bayes_offset.png`. σ(δ) checked against ed_angle.py (9.5 b at +2.57 eV, 21.6 b raw).

| MD set | event definition | δ_Si median [68 %] [95 %] (eV) | Δ = δ_Si − δ_C [95 %] | P(Δ < 0) |
|---|---|---|---|---|
| 120 fs | jump or loss > 1.1 Å | 2.04 [1.27, 2.73] [0.45, 3.33] | −0.52 [−2.17, +0.86] | 0.76 |
| 120 fs | clear jump 1.1–2.9 Å | 2.75 [2.08, 3.35] [1.36, 3.87] | +0.18 [−1.28, +1.42] | 0.40 |
| 200 fs + relax | jump or loss > 1.1 Å | 2.13 [1.37, 2.79] [0.55, 3.34] | −0.44 [−2.08, +0.88] | 0.73 |
| 200 fs + relax | clear jump 1.1–2.9 Å | 2.80 [2.16, 3.35] [1.46, 3.82] | +0.23 [−1.18, +1.37] | 0.36 |

- The movie alone puts the correction at the Si site at 2.0–2.8 eV (±0.7 eV, 68 %), the same as the pristine correction
  (2.57 eV). A constant offset is consistent with the data; δ_C = 2.57 eV lies inside every 68 % interval of δ_Si.
- Error budget: the 20 % dose uncertainty (~0.4 eV) and counting of ~46 events (~0.35 eV) contribute about equally. A
  measured beam current would tighten δ_Si by about a third.
- Link to DFT: the CP2K kicks (dft_threshold.py) give the true MACE error at the Si, δ_DFT. Then ε = δ_DFT − δ_Si is the
  extra lowering of E_d by non-knock-on effects (electronic excitation; Chirita et al. PRB 2022 needed a strong one for
  N dopants). Without DFT, assuming δ_true = δ_C: ε < ~2.1 eV (95 %, jump or loss), i.e. a weak bound.

### External check at 60 kV (kv60_check.py, phonon_vz.py; 2026-12-15)
Susi et al. PRL 113, 115501 (2014) measured Si jumps at 60 kV: σ = 0.389 b per Si (95 %: 0.244–0.629; 38 events,
scanning, Si-centred dose). At 60 kV E_max(C) = 11.6 eV, below every threshold, so the rate is set by the out-of-plane
vibration velocity of the C next to Si and is exponentially sensitive to E_d. Velocity spread: MACE finite-difference
Hessian of the 160-atom cells, quantum statistics (zero-point included): T_eff,z = 410 K for the C next to Si
(392 K pristine C; in-plane 675 K) vs 300 K classical in mf.py and 531 K for a Debye model with θ_D = 1287 K.

| thresholds (angle-resolved MACE map, 120 fs) | 60 kV σ per Si (b), T_eff 410 K | 100 kV σ per C (b) |
|---|---|---|
| MACE, no offset | 0.91 (measured 0.39, 0.24–0.63) | 21.6 (movie needs ~11) |
| MACE + 2.04 eV (δ_Si, jump or loss) | 0.0018 | 11.6 |
| MACE + 2.57 eV (pristine offset) | 0.00012 | 9.5 |
| MACE + 2.75 eV (δ_Si, clear jump) | 0.00004 | 8.8 |
| isotropic 14.5 eV (Susi 2014 DFT jump threshold) | 0.0043 | 20.1 |

- No single threshold set fits both voltages in our MF + Gaussian-velocity model: thresholds that give the 60 kV rate
  predict about twice the 100 kV jump rate of our movie; the offset fitted to the movie underpredicts 60 kV by
  10^2–10^4. The 300 K / 531 K vibration models change the 60 kV numbers by up to 10^2 but not this conclusion.
- In the MACE map the 60 kV rate comes from the sideways-tilted +z kick (φ = 90°, E_d ≈ 11.4 eV).
- Why Susi 2014's own theory gives 0.3–0.6 b for a 14.6 eV threshold: their velocity spread is ~3.5× too wide in
  variance. Our mf.py reproduces each paper's published cross-sections from its own threshold when fed that paper's
  velocity model: Susi 2016 (Nat. Commun. 7, 13040; DFT phonon DOS, <v_z^2> = 3.17e5 m^2/s^2 = T_eff 457 K): 100 kV
  12C 0.315 b vs their 0.340, 13C 0.015 vs 0.018. Meyer 2012 (Debye 1287 K, Eq. 10 is the 3D <v^2>, used in
  exp(-v^2/<v^2>) = T_eff 796 K): 100 kV 0.22 b vs ~0.2. Susi 2014 (60 kV 0.494 / 0.022 b) is only approached with
  Meyer's 3D <v^2> taken as the 1D variance (T_eff 1592 K: 0.33 / 0.007 b). So the 2014 theory numbers are inflated;
  the corrected model (Susi 2016, ≈ our MACE phonons: 392 K pristine, 410 K next to Si) is the one to use.
- With the corrected vibrations the measured 0.39 b at 60 kV needs an isotropic jump threshold ≈ 13.0 eV, i.e. Susi's
  DFT value (14.6 eV) is ~1.5 eV too high as well; with the MACE map it needs δ_Si ≈ +0.3 to +0.7 eV (0.29–0.35 b at
  δ = 0.5). Our 100 kV movie gives δ_Si = 2.0 [95 %: 0.45, 3.3] (jump or loss) or 2.75 [1.4, 3.9] (clear jump).
  The two voltages overlap only in the lower tail: a ~1.5 eV (≈ 2σ) tension, not a clear contradiction.
- Side note: E_d = 21.14 eV (pristine) is Susi 2016's fit with their 457 K velocity model. mf.py uses 300 K classical,
  which gives half their 100 kV pristine cross-section for the same E_d. At the Si site (E_d well below E_max at
  100 kV) the vibration model hardly matters: σ_C changes 11.5 → 11.6 b from 300 K to 410 K at δ = 2.04.
- Candidate explanations for the remaining tension: (1) an extra, voltage-dependent lowering of E_d by electronic excitation (ionisation cross-
  section ∝ 1/β², 1.4× larger at 60 kV than at 100 kV); (2) our 100 kV dose is ~2× too high (outside the 20 % prior);
  (3) different event counting (Susi: Si-centred scan dose; ours: 33.5 s frames).
