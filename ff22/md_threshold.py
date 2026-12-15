"""Displacement threshold by MACE MD: give one atom a kick along ±z (beam direction) with kinetic energy E, run NVE,
classify the outcome. Bisection in E. Usage: md_threshold.py <case> <dir +1/-1> [Elo Ehi]
cases: pristine (any C), si_nb (C neighbour of 3-fold Si in Si_sub3)."""
import sys, json, time, numpy as np
from ase.io import read
from ase.md.verlet import VelocityVerlet
from ase import units
from mace.calculators import mace_mp
case, sgn = sys.argv[1], int(sys.argv[2]); Elo, Ehi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (10.0, 24.0)
TFS, DT = (float(__import__("os").environ.get("TFS", 120.0)), 0.25)
DEVICE = __import__("os").environ.get("DEVICE", "cpu")  # "cuda" on a GPU (Colab/Modal)
calc = mace_mp(model="medium", default_dtype="float32", device=DEVICE)
base = read("models/pristine.extxyz" if case == "pristine" else "models/Si_sub3.extxyz")
sym = np.array(base.get_chemical_symbols())
if case == "pristine":
    k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1))); si = None
else:
    si = int(np.where(sym == "Si")[0][0]); d = base.get_distances(si, range(len(base)), mic=True); d[si] = 9
    k = int(np.argmin(d))
def run(E):
    a = base.copy(); a.calc = calc; a.set_velocities(np.zeros((len(a), 3)))
    v = a.get_velocities(); m = a.get_masses()[k]
    v[k, 2] = sgn * np.sqrt(2 * E / m)  # ASE units: eV, amu, Å -> velocity in Å/(ASE time unit)
    a.set_velocities(v); p0 = a.positions.copy()
    md = VelocityVerlet(a, DT * units.fs)
    if __import__("os").environ.get("TRAJ"):  # TRAJ=1 writes a trajectory for VMD/OVITO (every 1 fs)
        from ase.io import Trajectory
        tr = Trajectory(f"traj_{case}_{'p' if sgn > 0 else 'm'}_{E:.2f}eV.traj", "w", a); md.attach(tr.write, interval=4)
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
    while hi - lo > 0.5:
        mid = round((lo + hi) / 2, 2); r = run(mid); log.append(r); print(r, flush=True)
        if r["event"] == "none": lo = mid
        else: hi = mid
    json.dump(dict(case=case, dir=sgn, threshold=[lo, hi], runs=log), open(f"md_thr_{case}_{'p' if sgn > 0 else 'm'}.json", "w"), indent=1)
    print("threshold between", lo, "and", hi, "eV")
