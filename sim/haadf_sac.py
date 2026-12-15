"""HAADF/MAADF-STEM simulation of a DFT-relaxed single-atom catalyst (SAC) in graphene with abTEM.

Usage:
    OMP_NUM_THREADS=4 nice python sim/haadf_sac.py STRUCTURE [--name NAME] [--fp N] [--dose D]

STRUCTURE: any ASE-readable file (QE relax.out -> last frame). Defaults: 60 kV, aberration-corrected
probe (30 mrad), HAADF 80-200 mrad, MAADF 40-80 mrad, frozen phonons, finite source size, Poisson noise.
"""
import argparse
from pathlib import Path

import abtem
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from ase.io import read, write

p = argparse.ArgumentParser()
p.add_argument("structure")
p.add_argument("--name", default=None)
p.add_argument("--kv", type=float, default=60.0)
p.add_argument("--alpha", type=float, default=30.0, help="probe semiangle, mrad")
p.add_argument("--fp", type=int, default=8, help="frozen phonon configs (0 = static)")
p.add_argument("--sigma", type=float, default=0.08, help="FP displacement sigma, Angstrom")
p.add_argument("--window", type=float, default=12.0, help="scan window edge, Angstrom")
p.add_argument("--source", type=float, default=0.4, help="source size (Gaussian sigma), Angstrom")
p.add_argument("--dose", type=float, default=1e6, help="electron dose, e/A^2")
p.add_argument("--pixel", type=float, default=0.1, help="image pixel size, Angstrom (sets counts/pixel)")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--out", default=str(Path(__file__).parent / "out"))
args = p.parse_args()

abtem.config.set({"device": "cpu", "num_workers": args.workers, "scheduler": "threads"})
name = args.name or Path(args.structure).parent.name
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

# --- structure: last frame, orthogonal cell, metal atom in the centre -------------------------
atoms = read(args.structure, index=-1)
atoms = abtem.orthogonalize_cell(atoms)
syms = np.array(atoms.get_chemical_symbols())
metal_idx = [i for i, s in enumerate(syms) if s not in ("C", "N", "O", "S", "H", "B", "P")]
centre = atoms.cell.diagonal()[:2] / 2
if metal_idx:
    atoms.translate([*(centre - atoms.positions[metal_idx[0], :2]), 0])
    atoms.wrap()
atoms.center(axis=2, vacuum=4.0)
write(out / f"{name}_ortho.extxyz", atoms)
print(f"{name}: {atoms.get_chemical_formula()}, cell {atoms.cell.diagonal().round(2)} A")

# --- simulation ---------------------------------------------------------------------------------
model = abtem.FrozenPhonons(atoms, num_configs=args.fp, sigmas=args.sigma, seed=1) if args.fp else atoms
potential = abtem.Potential(model, sampling=0.05, slice_thickness=1.0, projection="infinite")
probe = abtem.Probe(energy=args.kv * 1e3, semiangle_cutoff=args.alpha, Cs=0, defocus=0)
probe.grid.match(potential)
w = args.window / 2
scan = abtem.GridScan(start=centre - w, end=centre + w, sampling=probe.aperture.nyquist_sampling)
detectors = [abtem.AnnularDetector(80, 200), abtem.AnnularDetector(40, 80)]
haadf, maadf = probe.scan(potential, scan=scan, detectors=detectors).compute()


def finish(img, dose=None, seed=0):
    img = img.interpolate(args.pixel).gaussian_filter(args.source)
    return img.poisson_noise(dose_per_area=dose, seed=seed) if dose else img


clean = {"HAADF": finish(haadf), "MAADF": finish(maadf)}
noisy = {k: finish(v, args.dose, seed=i) for i, (k, v) in enumerate({"HAADF": haadf, "MAADF": maadf}.items())}
for k in clean:
    np.save(out / f"{name}_{k}_clean.npy", clean[k].array)
    np.save(out / f"{name}_{k}_dose{args.dose:.0e}.npy", noisy[k].array)

# --- per-species intensity at atom sites (clean HAADF) -----------------------------------------
arr = clean["HAADF"].array
px = clean["HAADF"].sampling
origin = centre - w
stats = {}
for i, (x, y) in enumerate(atoms.positions[:, :2]):
    ix, iy = np.round((np.array([x, y]) - origin) / px).astype(int)
    if 3 <= ix < arr.shape[0] - 3 and 3 <= iy < arr.shape[1] - 3:
        stats.setdefault(syms[i], []).append(arr[ix - 2:ix + 3, iy - 2:iy + 3].max())
c_ref = np.median(stats["C"])
print("HAADF peak intensity relative to C (clean, mean +- sd):")
for s, v in sorted(stats.items()):
    print(f"  {s:3s} n={len(v):3d}  {np.mean(v) / c_ref:6.2f} +- {np.std(v) / c_ref:4.2f}")

# --- figure -------------------------------------------------------------------------------------
colors = {"C": "0.4", "N": "tab:blue", "Co": "tab:red", "Fe": "tab:orange", "Ni": "tab:green"}
fig, ax = plt.subplots(1, 5, figsize=(22, 4.6))
ext = [origin[0], origin[0] + args.window, origin[1], origin[1] + args.window]
inwin = np.all(np.abs(atoms.positions[:, :2] - centre) <= w, axis=1)
for s in np.unique(syms[inwin]):
    m = inwin & (syms == s)
    ax[0].scatter(*atoms.positions[m, :2].T, s=180 if s not in ("C", "N") else 40, c=colors.get(s, "k"), label=s)
ax[0].set(xlim=ext[:2], ylim=ext[2:], aspect="equal", title=f"{name} (DFT relaxed)")
ax[0].legend(loc="upper right")
panels = [(clean["HAADF"], "HAADF 80-200 mrad, clean"), (noisy["HAADF"], f"HAADF, {args.dose:.0e} e/A$^2$"),
          (clean["MAADF"], "MAADF 40-80 mrad, clean"), (noisy["MAADF"], f"MAADF, {args.dose:.0e} e/A$^2$")]
for a, (img, title) in zip(ax[1:], panels):
    v = img.array
    a.imshow(v.T, origin="lower", extent=ext, cmap="gray",
             norm=PowerNorm(0.5, vmin=v.min(), vmax=np.percentile(v, 99.9)))
    a.set_title(title)
for a in ax:
    a.set_xlabel("x / A")
fig.suptitle(f"{args.kv:.0f} kV, {args.alpha:.0f} mrad, Cs=0, {args.fp or 'no'} frozen phonons, "
             f"source sigma {args.source} A, pixel {args.pixel} A, sqrt display", y=1.0)
fig.tight_layout()
fig.savefig(out / f"{name}_stem.png", dpi=130, bbox_inches="tight")
print("wrote", out / f"{name}_stem.png")
