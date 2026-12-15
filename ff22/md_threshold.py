"""Displacement threshold by MACE MD: give one atom a kick along ±z (beam direction) with kinetic energy E, run NVE,
classify the outcome. Bisection in E. Usage: md_threshold.py <case> <dir +1/-1> [Elo Ehi]
cases: pristine (any C), si_nb (C neighbour of 3-fold Si in Si_sub3; the Si bulges to +z).
Angle-resolved kicks: THETA (deg, polar angle from the ±z axis) and PHI (deg, azimuth; 0 = in-plane direction from the
kicked C to the Si for si_nb, to one C neighbour for pristine; 180 = away from it). For THETA > 0 the upper bracket Ehi
is tested first: if nothing happens there the direction is inactive (choose Ehi = E_max cos^2(THETA) + thermal margin)."""
import sys, json, time, numpy as np
from ase.io import read
from ase.md.verlet import VelocityVerlet
from ase import units
import torch
if not hasattr(torch.compiler, "is_compiling"):  # mace-torch 0.3.16 expects torch >= 2.3; Curta CUDA module: 2.1.2
    torch.compiler.is_compiling = torch._dynamo.is_compiling
from mace.calculators import mace_mp
case, sgn = sys.argv[1], int(sys.argv[2]); Elo, Ehi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (10.0, 24.0)
TFS, DT = (float(__import__("os").environ.get("TFS", 120.0)), 0.25)
DEVICE = __import__("os").environ.get("DEVICE", "cpu")  # "cuda" on a GPU (Colab/Modal)
THETA, PHI = (float(__import__("os").environ.get(k, 0.0)) for k in ("THETA", "PHI"))
calc = mace_mp(model="medium", default_dtype="float32", device=DEVICE)
base = read("models/pristine.extxyz" if case == "pristine" else "models/Si_sub3.extxyz")
sym = np.array(base.get_chemical_symbols())
if case == "pristine":
    k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1))); si = None
else:
    si = int(np.where(sym == "Si")[0][0]); d = base.get_distances(si, range(len(base)), mic=True); d[si] = 9
    k = int(np.argmin(d))
ref = base.get_distance(k, si if si is not None else int(np.argsort(base.get_distances(k, range(len(base)), mic=True))[1]),
                        mic=True, vector=True)
e1 = np.r_[ref[:2], 0] / np.hypot(*ref[:2]); e2 = np.cross([0, 0, 1], e1)
th, ph = np.radians(THETA), np.radians(PHI)
NHAT = np.sin(th) * (np.cos(ph) * e1 + np.sin(ph) * e2) + np.r_[0, 0, sgn * np.cos(th)]  # unit kick direction
TAG = f"{case}_{'p' if sgn > 0 else 'm'}" + (f"_t{THETA:g}_f{PHI:g}" if THETA > 0 else "")
def run(E):
    a = base.copy(); a.calc = calc; a.set_velocities(np.zeros((len(a), 3)))
    v = a.get_velocities(); m = a.get_masses()[k]
    v[k] = NHAT * np.sqrt(2 * E / m)  # ASE units: eV, amu, Å -> velocity in Å/(ASE time unit)
    a.set_velocities(v); p0 = a.positions.copy()
    md = VelocityVerlet(a, DT * units.fs)
    if __import__("os").environ.get("TRAJ"):  # TRAJ=1 writes a trajectory for VMD/OVITO (every 1 fs)
        from ase.io import Trajectory
        tr = Trajectory(f"traj_{TAG}_{E:.2f}eV.traj", "w", a); md.attach(tr.write, interval=4)
    md.run(int(TFS / DT))
    zc = np.median(a.positions[:, 2]); dk = a.positions[k] - p0[k]
    out = dict(E=E, dz_k=float(a.positions[k, 2] - zc), dxy_k=float(np.hypot(*dk[:2])))
    nb = a.get_distances(k, [i for i in range(len(a)) if i != k], mic=True); out["k_nbonds"] = int((nb < 2.0).sum())
    if si is not None:
        ds = a.positions[si] - p0[si]; out["dxy_si"] = float(np.hypot(*ds[:2])); out["dz_si"] = float(a.positions[si, 2] - zc)
        nbs = a.get_distances(si, [i for i in range(len(a)) if i != si], mic=True); out["si_nbonds"] = int((nbs < 2.2).sum())
    sput = abs(out["dz_k"]) > 4.0 and out["k_nbonds"] == 0
    moved = out["dxy_k"] > 0.8 or (si is not None and out["dxy_si"] > 0.8) or (si is not None and np.sign(out["dz_si"]) != np.sign(p0[si, 2] - np.median(p0[:, 2])))
    out["event"] = "sputter" if sput else ("rearranged" if moved else "none")
    return out
if __name__ == "__main__":
    if Elo == Ehi:  # single test
        t = time.time(); print(run(Elo), "%.0f s" % (time.time() - t)); sys.exit()
    log = []; lo, hi = Elo, Ehi
    if THETA > 0:  # is the direction active at all below Ehi?
        r = run(hi); log.append(r); print(r, flush=True)
        if r["event"] == "none": lo, hi = hi, None
    while hi is not None and hi - lo > 0.5:
        mid = round((lo + hi) / 2, 2); r = run(mid); log.append(r); print(r, flush=True)
        if r["event"] == "none": lo = mid
        else: hi = mid
    json.dump(dict(case=case, dir=sgn, theta=THETA, phi=PHI, threshold=[lo, hi], runs=log), open(f"md_thr_{TAG}.json", "w"), indent=1)
    print("threshold between", lo, "and", hi, "eV" if hi is not None else "eV (inactive: nothing at Ehi)")
