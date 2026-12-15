# ML for Microscopy Hackathon 3: team repo (challenge 2.2)

Team code for the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(Dec 15–17, 2026), challenge **2.2 Graphene Force-Field Discovery**: a Si–C / C–C force field inferred from a
HAADF-STEM movie of Si-doped graphene, validated against MLIP/DFT, and linked to the beam-driven Si dynamics.
Private while we work; to be made public for the submission.

## Start here
| What | Where |
|---|---|
| Progress report (all numbers) | [`ff22/WRITEUP.md`](ff22/WRITEUP.md), details in [`ff22/RESULTS.md`](ff22/RESULTS.md) |
| Task A: threshold MD on GPU | [`colab/A_threshold_md.ipynb`](colab/A_threshold_md.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FreeedericSchubert/michack3-team/blob/main/colab/A_threshold_md.ipynb) |
| Task B: Si jump statistics | [`colab/B_si_jump_stats.ipynb`](colab/B_si_jump_stats.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FreeedericSchubert/michack3-team/blob/main/colab/B_si_jump_stats.ipynb) |
| Challenge data (public) | `python data/get_data.py` (downloads 55 MB into `data/`) |

Colab and a private repo: when the badge asks, allow Colab to access GitHub with private repos. Inside the
notebook the repo is cloned with a token from Colab Secrets (`GH_TOKEN`), see cell 0.
Edit the notebooks via `colab/build_task_notebooks.py`, or edit in Colab and save back with *File → Save a copy in GitHub*.

## Layout
| Path | What |
|---|---|
| `ff22/common.py` | data loading, calibration (0.1587 Å/px) |
| `ff22/vff.py`, `forward.py`, `imgmodel.py`, `fit_exp.py` | Keating VFF in torch, HAADF forward model, image-space fit |
| `ff22/si_refine.py`, `dynamics.py`, `mf.py` | Si displacements per frame, jump probabilities, McKinley–Feshbach cross-sections → E_d |
| `ff22/md_threshold.py` | MACE MD displacement thresholds (`DEVICE=cuda`, `TRAJ=1`) |
| `ff22/models/` | relaxed structures (pristine, Si_sub3, Si_DV4, Si_edge2) |
| `ff22/lit/lit_search.py` | multi-agent literature search on the Claude API |
| `sim/haadf_sac.py`, `colab/team_starter.ipynb` | earlier abTEM SAC simulation starter (not used for 2.2) |

Large intermediates (`ff22/exp_patches*.npz`, 330 MB) are not in git; `ff22/patches.py` regenerates them.

Parts of the code and text were drafted with AI assistance (Claude) and checked by the team.
