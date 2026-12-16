# Modal run for the teammate: the big beam-driven simulation (Dec 16–17)

Draft written with AI assistance (Claude). All files are in the team repository; run from inside `ff22/`.

## What this is
We simulate the electron beam acting on Si-doped graphene over the movie's full field of view (8 × 8.6 nm, 2560
atoms, 20 Si) and later put it next to the real movie. A beam impact is like a GROMACS run where one atom gets a big
velocity at t = 0: a C atom next to a Si receives the energy an electron would transfer, we run a few hundred
femtoseconds of MD, then let the lattice cool. Repeating that frame by frame (the number of impacts follows from the
real electron dose) gives a "simulated movie". The force field is our fine-tuned MACE model v2 (an ML potential
trained on DFT). The rendering and the side-by-side video are done afterwards on our side.

## Files used (all in `ff22/`, uploaded to Modal automatically)
| file | what |
|---|---|
| `modal_beam_md.py` | the Modal app: builds the image, runs on one A10G GPU, writes the results back |
| `beam_md.py` | the beam-driven MD (impacts, MD, cooling, one snapshot per frame) |
| `mf.py` | electron-scattering (McKinley–Feshbach) cross-sections |
| `models/pristine.extxyz` | the graphene cell the sheet is built from |
| `handoff_models/mh3_ft_v2.model` | fine-tuned MACE v2, the force field |

## Steps
1. Clone or pull the team repository; in a Python 3.10–3.12 environment: `pip install modal`.
2. Log in to Modal with the account that has the credits: `modal token new` (in your own terminal).
3. Smoke test, one frame of the big sheet (≈ $0.2–0.5; the first run also builds the image, a few minutes):
   ```
   modal run modal_beam_md.py --seeds 0 --rep 4 --nsi 20 --nframes 1 --calc mace_ft
   ```
   It should print `frame 1: ... impacts ...` and write `beam_md_v2_rep4_s0.extxyz` and `.json`.
   **Please send us the runtime of this frame first**, so we can check the cost before the long runs.
4. The runs. Every seed is its own GPU, run in parallel; a seed places the 20 (or 5) Si differently and draws
   different beam impacts. A10G ≈ $1.1 per GPU-hour, each seed capped at 7 h by the timeout:

   | run | command | estimate |
   |---|---|---|
   | full field, for the side-by-side video | `modal run modal_beam_md.py --seeds 0 --rep 4 --nsi 20 --nframes 50 --calc mace_ft` | 3–7 h, $4–8 |
   | four small sheets (4 × 4.3 nm, 5 Si each, same Si density), for statistics | `modal run modal_beam_md.py --seeds 1,2,3,4 --rep 2 --nsi 5 --nframes 50 --calc mace_ft` | 1–2 h each, $1–2 each |

   Together ≈ $8–16 of the $25. If the smoke test is slower than about 5 min per frame, run the small sheets first
   and tell us before the full-field run.
   Keep the terminal open while it runs (an attached `modal run` writes the files back when it finishes).

## Send back
All `beam_md_v2_rep*_s*.extxyz` (frames) and `.json` (every impact) files, committed to the repository or put in the
shared folder.
