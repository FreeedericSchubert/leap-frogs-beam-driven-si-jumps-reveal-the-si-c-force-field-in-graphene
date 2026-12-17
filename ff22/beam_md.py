"""Beam-driven MD of a Si-doped graphene sheet: a simulated version of the 50-frame movie, nothing fitted to the movie.
Sheet: 2 x 2 copies of the 160-atom pristine cell (≈ 4 x 4 nm, 640 atoms), NSI substitutional 3-fold Si at random sites
≥ 9 Å apart, buckled up or down at random, relaxed, then thermalised at 300 K (Langevin).
Beam: 100 kV electrons along +z. Only impacts that can matter are simulated: on the C neighbours of each Si (first
shell), transfers above TMIN (12 eV; below every Si-site threshold we computed). Their number per frame is Poisson with
mean n_C x σ_MF(T > TMIN) x dose (6.33e5 e/Å^2 per frame, as in the movie). Each impact draws T from the McKinley-Feshbach
distribution, the recoil polar angle from T = T_max cos^2 θ and a uniform azimuth; the kicked atom gets that momentum
on top of its thermal velocity. Impacts in one frame are grouped in rounds with at most one impact per Si (different Si
are far apart, so their kicks are independent): each round = 300 fs NVE (0.25 fs) + 200 fs Langevin at 300 K to remove
the heat. Atoms that leave the sheet (> 6 Å) are deleted (sputtered). A snapshot after each frame.
Usage: beam_md.py [seed]  env CALC (mace|mace_ft), MACE_MODEL, DEVICE, NFRAMES (50), NSI (8), REP (2: 2 x 2 cells), TAG,
       RESUME=1 (continue an interrupted run from its last frame), START (optional start structure instead of the random sheet, e.g. models/film_start.extxyz from film_start.py)
The full field of view of the movie (8 x 8.6 nm, 2560 atoms, ~20 Si): REP=4 NSI=20 (modal_beam_md.py)
-> beam_md_<TAG>_s<seed>.extxyz (frames), beam_md_<TAG>_s<seed>.json (impacts and events)"""
import os, sys, json, time, numpy as np, warnings; warnings.filterwarnings("ignore")
from ase.io import read, write
from ase import units
from ase.md.verlet import VelocityVerlet
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE
from mf import sigma_mf, emax

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CALC, DEVICE = os.environ.get("CALC", "mace"), os.environ.get("DEVICE", "cpu")
NFRAMES, NSI, REP = int(os.environ.get("NFRAMES", 50)), int(os.environ.get("NSI", 8)), int(os.environ.get("REP", 2))
TMIN, E0, DOSE = 12.0, 1e5, 6.33e5 * 1e-8  # eV, eV, e per barn per frame
NVE_FS, COOL_FS = float(os.environ.get("NVE_FS", 300)), float(os.environ.get("COOL_FS", 200))
TAG = os.environ.get("TAG", CALC)
rng = np.random.default_rng(SEED)
import torch
if not hasattr(torch.compiler, "is_compiling"):  # mace-torch 0.3.16 expects torch >= 2.3; Curta CUDA module: 2.1.2
    torch.compiler.is_compiling = torch._dynamo.is_compiling
if CALC == "mace":
    from mace.calculators import mace_mp
    calc = mace_mp(model="medium", default_dtype="float32", device=DEVICE)
else:
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=os.environ["MACE_MODEL"], default_dtype="float32", device=DEVICE)

# MF transfer distribution for C above TMIN: inverse CDF on a grid
TMAX = float(emax(E0, 12.011)); TG = np.linspace(TMIN, TMAX - 1e-6, 400)
SC = np.array([float(sigma_mf(E0, 6, 12.011, t, 0.0)) for t in TG])  # σ(T > t), decreasing
SIG_MIN = SC[0]
def draw_T():
    u = rng.uniform(0, SIG_MIN); return float(np.interp(u, SC[::-1], TG[::-1]))

def build():
    if os.environ.get("START"):  # a prepared start structure (film_start.py: the first frame of the movie), only relaxed here
        a = read(os.environ["START"]); a.calc = calc; FIRE(a, logfile=None).run(fmax=0.05, steps=800); return a
    a = read("models/pristine.extxyz").repeat((REP, REP, 1)); z0 = np.median(a.positions[:, 2]); sites = []
    for i in rng.permutation(len(a)):
        if all(np.linalg.norm(a.get_distance(i, j, mic=True, vector=True)) > 9.0 for j in sites): sites.append(int(i))
        if len(sites) == NSI: break
    sym = a.get_chemical_symbols()
    for i in sites: sym[i] = "Si"; a.positions[i, 2] = z0 + rng.choice([-0.9, 0.9])
    a.set_chemical_symbols(sym); a.calc = calc; FIRE(a, logfile=None).run(fmax=0.05, steps=800); return a

def neighbours_of_si(a):
    sym = np.array(a.get_chemical_symbols()); out = {}
    for s in np.where(sym == "Si")[0]:
        d = a.get_distances(s, range(len(a)), mic=True); out[int(s)] = [int(j) for j in np.where((d < 2.2) & (d > 0.1) & (sym == "C"))[0]]
    return out

def bonds(a, i, rc=2.0):
    d = a.get_distances(i, range(len(a)), mic=True); return int(((d < rc) & (d > 0.1)).sum())

def run_round(a, kicks):
    """kicks: list of (atom, T, theta, phi). NVE then Langevin cooling. Returns per-kick outcome."""
    v = a.get_velocities(); m = a.get_masses(); pre = {k: (bonds(a, k), a.positions[k].copy()) for k, *_ in kicks}
    for k, T, th, ph in kicks:
        n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]); v[k] += n * np.sqrt(2 * T / m[k])
    a.set_velocities(v)
    VelocityVerlet(a, 0.25 * units.fs).run(int(NVE_FS / 0.25))
    Langevin(a, 0.5 * units.fs, temperature_K=300, friction=0.05, rng=rng).run(int(COOL_FS / 0.5))
    z0 = np.median(a.positions[:, 2]); gone = [i for i in range(len(a)) if abs(a.positions[i, 2] - z0) > 6.0]
    out = []
    for k, T, th, ph in kicks:
        moved = float(np.linalg.norm(a.get_distance(k, k, mic=True, vector=True) + (a.positions[k] - pre[k][1])))
        out.append(dict(atom=k, T=round(T, 2), theta=round(float(np.degrees(th)), 1), bonds_before=pre[k][0],
                        bonds_after=bonds(a, k) if k not in gone else 0, sputtered=k in gone, moved=round(moved, 2)))
    if gone: del a[gone]
    return out, gone

if __name__ == "__main__":
    fr_out = f"beam_md_{TAG}_s{SEED}.extxyz"; lg_out = fr_out.replace(".extxyz", ".json"); first = 1
    if os.environ.get("RESUME") and os.path.exists(fr_out) and os.path.exists(lg_out):
        # continue a run that was stopped (preempted job): last complete frame, its velocities, a new random stream
        log = json.load(open(lg_out)); done = len(log["frames"]); old = read(fr_out, ":")[:done + 1]; write(fr_out, old)
        a = old[-1].copy(); a.calc = calc; first = done + 1; rng = np.random.default_rng([SEED, done])
        print(f"resuming after frame {done}", flush=True)
    else:
        a = build(); a.calc = calc
        MaxwellBoltzmannDistribution(a, temperature_K=300, rng=rng); Langevin(a, 1.0 * units.fs, temperature_K=300, friction=0.02, rng=rng).run(1000)
        log = dict(seed=SEED, calc=CALC, tmin=TMIN, sigma_above_tmin_b=SIG_MIN, dose_per_b=DOSE, frames=[])
        b = a.copy(); b.info = dict(frame=0); write(fr_out, b); json.dump(log, open(lg_out, "w"), indent=1)
    for f in range(first, NFRAMES + 1):
        t0 = time.time(); nb = neighbours_of_si(a); cands = [(s, c) for s, cs in nb.items() for c in cs]
        n_imp = rng.poisson(len(cands) * SIG_MIN * DOSE)
        chosen = [cands[i] for i in rng.integers(0, len(cands), n_imp)] if cands else []
        rounds = []
        for s, c in chosen:  # at most one impact per Si per round
            for r in rounds:
                if s not in [x[0] for x in r]: r.append((s, c)); break
            else: rounds.append([(s, c)])
        events = []
        for r in rounds:
            kicks = []
            for s, c in r:
                T = draw_T(); th = float(np.arccos(np.sqrt(T / TMAX))); ph = float(rng.uniform(0, 2 * np.pi)); kicks.append((c, T, th, ph))
            out, gone = run_round(a, kicks); events += [dict(si=s, **o) for (s, _), o in zip(r, out)]
            if gone: break  # indices shifted: remaining impacts of this frame are dropped
        if not rounds: Langevin(a, 0.5 * units.fs, temperature_K=300, friction=0.05, rng=rng).run(200)
        b = a.copy(); b.calc = None; b.info = dict(frame=f); write(fr_out, b, append=True)
        log["frames"].append(dict(frame=f, n_candidates=len(cands), n_impacts=n_imp, events=events, wall_s=round(time.time() - t0)))
        json.dump(log, open(lg_out, "w"), indent=1)
        print(f"frame {f}: {len(cands)} candidate C, {n_imp} impacts in {len(rounds)} rounds, "
              f"{sum(e['bonds_after'] != e['bonds_before'] or e['sputtered'] for e in events)} bond changes, {time.time() - t0:.0f} s", flush=True)
