# Handoff: 2.2 graphene force field — DFT thresholds, MACE fine-tune, spin test

**Created:** 2026-12-15T23:15+01:00
**Cwd:** /home/freeederico/Documents/Hackathons/Microscopy Hackathon 3/michack3-team/ff22
**Repo:** github.com/FreeedericSchubert/michack3-team @ main (02c1366, new work uncommitted)

## Goal
Hackathon challenge 2.2: Si–C/C–C force field for graphene from a HAADF-STEM movie. Hand-in Fri 2026-12-18 05:59 Berlin
(video ~2 min, 1–2 page summary, public code). Current thread: DFT (CP2K PBE) displacement thresholds to check MACE-MP-0,
fine-tune MACE on DFT, and test whether spin-unrestricted DFT closes the gap to the measured pristine value 21.1 eV.
Suggested cut-off for new runs: Thu 2026-12-17 ~20:00.

## Status
In progress. All compute on Curta (`ssh -o BatchMode=yes curta`, project `~/mh3_ff22`), checked 2026-12-15 23:10.

| Job | What | State |
|---|---|---|
| 27027533_[0-2] | DFT threshold bisection (RKS, OT), 24 h limit, started ~17:20 | running 5.8 h; ~1 more run each, ends ~01:00–03:00 |
| 27028995_[0-7] | CP2K single points for fine-tune (round 1, 152 frames) | 80 done, 0 failed; 6 running, 1 pending |
| 27029212_[0] | static spin scan, UKS only, 48 GB | pending |

DFT brackets (eV), MACE-MP-0 in brackets: si_nb +z (toward Si) 14.5–15.75 rearranged [14.38–14.82];
si_nb −z 18.8–20.05 sputter [16.12–16.56]; pristine +z 22.88–23.5 [18.31–18.75]. DFT pristine ≥1.8 eV above experiment.

## Progress
- Dashboard artifact updated (60 kV card, kv60/drange charts): https://claude.ai/artifact/2RUzU2samS5Jh4nayvxKce — not reopened/verified since
- Commit 02c1366 pushed (all ff22 up to the 60 kV scan)
- Fine-tune pipeline written (uncommitted): `ft_data.py` (select/collect), `dft_singlepoint.py`, `ft_train.py`, `ft_validate.py`, `curta/{dft_sp,ft_prep,ft_train}.sbatch`, `curta/tasks_ft.txt`; `md_threshold.py` CALC=mace_ft; `curta/md_array.sbatch` TASKS=
- Frame select round 1 done (job 27028994): 56 kick + 28 hold-out (si_nb +z) + 40 thermal frames → `ft/frames.extxyz`
- Single-point parser works on real CP2K output (80 frames converged)
- Spin option `SPIN=1` in `dft_threshold.py`; static scan `dft_spin_scan.py`; `curta/spin_test.sbatch` (48 GB, ONLY=/OUT= env)
- Spin-free static scan done (27029106_0): E(d)−E(0) for kicked C pulled out rigidly = 12.2 (1.5 Å), 17.0 (2.5), 18.4 (4), 18.5 (6) eV

## Decisions
- No spin-unrestricted MD bisection — UKS-OT (forced triplet) costs ~71 s/step vs ~12 s RKS (~9.5 h per 120 fs run); UKS-diag with free moment collapsed to zero spin; a forced triplet on the intact lattice at t=0 is also unphysical
- Use the static UKS−RKS scan (27029212) as the spin-correction estimate for the pristine threshold instead
- Spin tasks need 48 GB (16 GB was OOM-killed)
- Fine-tune hold-out = si_nb +z trajectory (toward Si) for an honest test
- No fixed results freeze (user); work to deadline, leave time for video + summary

## Next Steps
1. When 27027533 ends: read last lines of `~/mh3_ff22/logs/mh3_dft_27027533_*.out`, record final brackets in `RESULTS.md`
2. Rerun select on Curta (`MODE=select` via `curta/ft_prep.sbatch`), then `curta/dft_sp.sbatch` (finished frames are reused by name `ft/sp/<src>_<t_fs>.extxyz`)
3. `MODE=collect` → `ft/train.extxyz`, `ft/test.extxyz`, `ft/e0s.txt`; then `curta/ft_train.sbatch` → `ft/models/mh3_ft.model`
4. Validate: md_array with TASKS=tasks_ft.txt, CALC=mace_ft (command in `curta/md_array.sbatch` header), then `ft_validate.py`
5. Read `dft_out/spin_scan_uks.json` (27029212) vs RKS rows in `dft_out/spin_scan.json`; E_UKS−E_RKS at d=4–6 Å ≈ spin correction to the pristine threshold
6. Update dashboard (DFT rows, legend swatch data-sw 5) and the plan doc; then summary + video

## Open / Blockers
- Does the spin correction (~1 eV expected) bring DFT pristine (≥22.9) near 21.1? Remaining gap → 0 K lattice, small basis
- 60 kV check needs δ = 0.38 eV vs 2.04 eV at 100 kV (~2σ tension) — not yet explained in the write-up
- `dashboard` page not re-checked after v19–v21 edits

## Pointers
- Files: `dft_threshold.py:184` (Ck→C relabel, bug fixed 2026-12-15, copied to Curta), `dft_spin_scan.py`, `ft_data.py`, `RESULTS.md`, `WRITEUP.md`, `PLAN.md`
- Curta logs: `~/mh3_ff22/logs/mh3_{dft,sp,spin}_<job>_<task>.out`; outputs `~/mh3_ff22/dft_out/`, `~/mh3_ff22/ft/sp/`
- Spin MD test outputs (timing only): `~/mh3_ff22/dft_out/dft_pristine_p_{ot_uks,uks}_22.{out,ener}`
- Plan doc: https://claude.ai/artifact/ST48oD4q3sQh4BoNwdzHrY
- Commands (from ~/mh3_ff22 on Curta): `sbatch --export=ALL,MODE=select curta/ft_prep.sbatch`; `sbatch curta/dft_sp.sbatch`

## Do NOT
- sbatch/ssh-install on Curta, spend Modal or Console credits without the user's OK (project CLAUDE.md)
- scancel — the user does that
- commit/push without the user's go; uncommitted: list in `git status` (leave `../cafm124/` out)
- run >4 threads locally or without `nice`
- name the teammate; label summary drafts as AI-assisted

## Resume
Read this file and `RESULTS.md`, check Curta (`squeue -u $USER` in `~/mh3_ff22`), then continue at Next Steps 1.

## Update 2026-12-16 06:05
- 27027533 done; final brackets + spin estimate in RESULTS.md (last section). Next Steps 1 and 5 done.
- Chain submitted (afterok): select 27031390 → sp 27031391_[0-7] → collect 27031392 → train 27031393 (first chain 27031373.. failed on empty UKS test file; ft_data.py now skips _uks) (`ft/models/mh3_ft.model`).
- Then Next Step 4 (validate with CALC=mace_ft) and 6.
- Joint movie fit (bayes2d.py, pristine_sputter.py) done → RESULTS.md last sections; idea 2 (orientation HMM) not feasible.
- Idea 3 done: design.py → design.json/png, RESULTS.md last section (80 kV best for δ_Si, 90–100 kV best selectivity, 110–120 kV for δ_C).
- 2026-12-16: Susi 2016 12C 100 kV raw series downloaded (external/susi2016/); vacancies grow into holes within 1-2 frames.
  hole_check.py: none of our 140 rejected lost-atom clusters is a hole → k = 0 robust, healing caveat weakened (RESULTS.md).
  Susi 2014 (60 kV Si) raw movies are not public.
- 2026-12-16 07:10: susi2016_check.py reproduces Susi 2016 (σ within 4 %, E_d 21.16 vs 21.14). With MACE phonons E_d,C = 20.95 eV
  → δ_C = +2.4 eV, consistent with δ_Si = +2.0 (common offset). Our pristine k = 0 vs 44 expected → vacancies refilled;
  bayes2d/design δ_C bound must be replaced by the Susi δ_C (not yet done). Earlier "no healing" claim corrected in RESULTS.md.
- 2026-12-16: bayes2d.py v2 / design.py v2 done (RESULTS.md last section). δ_C from Susi = 2.45 [2.05, 2.86], δ_Si = 1.95
  [0.31, 3.29] → common MACE offset ~+2 eV is consistent; visible fraction of pristine vacancies < 7.7 %; DFT δ_C 1.2–2.4 eV
  too high. design: 80 kV + more frames + measured current still best. Old outputs in the scratchpad (bayes2d_old.json, design_old.json).

