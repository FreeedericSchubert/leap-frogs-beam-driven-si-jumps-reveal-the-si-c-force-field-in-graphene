"""Export the 2.2 results as small JSON files ({rows, meta}) for the results dashboard (Claude artifact).
Reads only files in ff22/ (and curta_out/ for the GPU threshold runs); writes dashboard/*.json. Run from ff22/."""
import json, pickle, pathlib, numpy as np
from mf import emax

SRC = pathlib.Path(__file__).read_text()
OUT = pathlib.Path("dashboard"); OUT.mkdir(exist_ok=True)


def save(name, rows, inputs):
    meta = [{"label": "dashboard_export.py", "value": SRC, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    json.dump({"rows": rows, "meta": meta}, open(OUT / f"{name}.json", "w"), indent=1)
    print(name, len(rows), "rows")


r3 = lambda x: round(float(x), 3)
dyn = json.load(open("dynamics.json"))["results"]

# 1. displacement thresholds E_d (eV)
def md(path):
    j = json.load(open(path)); return j["threshold"], j
thr = [
    ("video_jump", "Video: C next to 3-fold Si (clear jumps)", "video", *dyn["3f: clear jump 1.1-2.9 Å"]["Ed_68"],
     dyn["3f: clear jump 1.1-2.9 Å"]["Ed_C_neighbour_eV"], "dynamics.json (dynamics.py, McKinley-Feshbach, 300 K)"),
    ("video_jumploss", "Video: C next to 3-fold Si (jump or loss)", "video", *dyn["3f: jump or loss >1.1 Å"]["Ed_68"],
     dyn["3f: jump or loss >1.1 Å"]["Ed_C_neighbour_eV"], "dynamics.json (dynamics.py)"),
]
for key, path, label in [("mace_sinb_p", "curta_out/md_thr_si_nb_p.json", "MACE: C next to Si, kick toward Si side (+z)"),
                         ("mace_sinb_m", "curta_out/md_thr_si_nb_m.json", "MACE: C next to Si, kick away from Si (-z)"),
                         ("mace_pristine", "md_thr_pristine_p.json", "MACE: pristine graphene C (+z)")]:
    (lo, hi), _ = md(path)
    thr.append((key, label, "mace", lo, hi, (lo + hi) / 2, f"{path} (md_threshold.py, MACE-MP-0 medium, 0 K NVE)"))
thr.append(("exp_pristine", "Experiment: pristine graphene C", "literature", 21.1, 21.1, 21.1,
            "Meyer et al., PRL 108, 196102 (2012)"))
save("thresholds", [dict(id=k, label=l, group=g, E_lo=r3(a), E_hi=r3(b), E_mid=r3(m), source=s)
                    for k, l, g, a, b, m, s in thr],
     ["dynamics.json", "curta_out/md_thr_si_nb_p.json", "curta_out/md_thr_si_nb_m.json", "md_thr_pristine_p.json"])

# 2. beam and dose constants
vrms = np.sqrt(8.617e-5 * 300 * 1.602e-19 / (12.011 * 1.6605e-27))
save("beam", [
    dict(name="E_max", label="Max. energy a 100 kV electron gives a C atom at rest", value=r3(emax(1e5, 12.011)), unit="eV", source="mf.py emax"),
    dict(name="E_max_2vrms", label="Same, C moving toward the beam at 2 v_rms (300 K)", value=r3(emax(1e5, 12.011, 2 * vrms)), unit="eV", source="mf.py emax"),
    dict(name="dose", label="Electron dose per frame", value=round(json.load(open("dynamics.json"))["dose_e_per_A2_frame"]), unit="e/Å²", source="dynamics.json (20 pA, 33.5 s/frame)"),
], ["mf.py", "dynamics.json"])

# 3. MD bisection runs
rows = []
for case, path, label in [("si_nb_p", "curta_out/md_thr_si_nb_p.json", "C next to Si, +z"),
                          ("si_nb_m", "curta_out/md_thr_si_nb_m.json", "C next to Si, -z"),
                          ("pristine_p", "md_thr_pristine_p.json", "Pristine C, +z")]:
    (lo, hi), j = md(path)
    for i, r in enumerate(j["runs"]):
        rows.append(dict(case=case, label=label, run=i + 1, E=r3(r["E"]), event=r["event"], thr_lo=lo, thr_hi=hi))
save("md_runs", rows, ["curta_out/md_thr_si_nb_p.json", "curta_out/md_thr_si_nb_m.json", "md_thr_pristine_p.json"])

# 4. jump probability per frame, by Si type and criterion
rows = []
for k, v in dyn.items():
    t, crit = k.split(": ", 1)
    rows.append(dict(key=k, si_type={"3f": "3-fold", "4f+": "4-fold+", "edge": "edge"}[t], criterion=crit, n=v["n"],
                     p=r3(v["p"]), p_lo=r3(v["p68"][0]), p_hi=r3(v["p68"][1]), sigma_b=round(v["sigma_si_b"], 1),
                     sigma_lo=round(v["sigma_si_68"][0], 1), sigma_hi=round(v["sigma_si_68"][1], 1)))
save("jump_p", rows, ["dynamics.json"])

# 5. frame-to-frame displacement: C noise vs Si
cn = np.load("c_noise.npz")["d"]; D = pickle.load(open("si_disp.pkl", "rb"))
pops = {"C_noise": cn, "Si_3f": np.array(D["3f"])[:, 1], "Si_edge": np.array(D["edge"])[:, 1], "Si_4f": np.array(D["4f+"])[:, 1]}
edges = np.r_[np.geomspace(0.02, 1.1, 15)[:-1], np.geomspace(1.1, 4.0, 7)]
rows = []
for i in range(len(edges) - 1):
    row = dict(bin=i, lo=r3(edges[i]), hi=r3(edges[i + 1]), mid=r3(np.sqrt(edges[i] * edges[i + 1])))
    for k, d in pops.items():
        row[k] = round(float(((d >= edges[i]) & (d < edges[i + 1])).mean() / np.log10(edges[i + 1] / edges[i])), 4)
    rows.append(row)
save("disp_hist", rows, ["c_noise.npz", "si_disp.pkl"])
save("disp_summary", [dict(population=k, label=l, n=int(len(pops[k])), median=r3(np.median(pops[k])),
                           frac_gt_0p5=r3((pops[k] > 0.5).mean()), frac_gt_1p1=round(float((pops[k] > 1.1).mean()), 4))
                      for k, l in [("C_noise", "C atoms (noise reference)"), ("Si_3f", "3-fold Si"),
                                   ("Si_4f", "4-fold Si"), ("Si_edge", "Edge Si")]], ["c_noise.npz", "si_disp.pkl"])

# 6. image-space fit of the Si-C length and r0
fe = json.load(open("fit_exp_r4.5.json")); fr = json.load(open("fit_si_r0.json"))
save("sic_fit", [dict(d_proj=r3(fe["d_proj"]), d_sd=r3(fe["d_sd"]), d_lo=r3(fe["d_lo"]), d_hi=r3(fe["d_hi"]), n=fe["n"],
                      r0=r3(fr["d"]["r0_SiC"]), r0_lo=r3(fr["lo"]["r0_SiC"]), r0_hi=r3(fr["hi"]["r0_SiC"]),
                      mace_d_proj=fr["mace"]["Si_sub3"]["SiC_proj"])], ["fit_exp_r4.5.json", "fit_si_r0.json"])
rows = []
for f, label in [("fit_exp_r4.5.json", "Main fit: strict Si set, fit disc 4.5 Å"), ("fit_exp_r3.json", "Fit disc 3.0 Å"),
                 ("fit_exp_loose_r4.5.json", "Looser Si selection, 4.5 Å"), ("fit_exp_loose_r3.json", "Looser Si selection, 3.0 Å"),
                 ("fit_exp_ev_r4.5.json", "Even frames only"), ("fit_exp_od_r4.5.json", "Odd frames only"),
                 ("fit_exp_tr_r4.5.json", "Frames 0-39 only"),
                 ("fit_exp_synth_mace_r4.5.json", "Control: synthetic MACE image (truth 1.582 Å)"),
                 ("fit_exp_synth_flat_r4.5.json", "Control: synthetic flat image (truth 1.599 Å)")]:
    j = json.load(open(f)); rows.append(dict(file=f, variant=label, d_proj=r3(j["d_proj"]), d_sd=r3(j["d_sd"]), n=j["n"]))
save("fit_variants", rows, [r["file"] for r in rows])
c0 = min(fe["chi2"])
save("chi2_profile", [dict(family=f, d_proj=r3(d), rel_chi2_pct=round((c / c0 - 1) * 100, 3))
                      for f, ds, cs in [("buckled", fe["ds"], fe["chi2"]), ("flat", fe["ds_flat"], fe["chi2_flat"])]
                      for d, c in zip(ds, cs)], ["fit_exp_r4.5.json"])
save("geometry", [dict(model=m, SiC_3D=g["Si_sub3"]["SiC_3D"], SiC_proj=g["Si_sub3"]["SiC_proj"], height=g["Si_sub3"]["height"])
                  for m, g in [("Fitted law (r0 low)", fr["lo"]), ("Fitted law (r0 best)", fr["d"]),
                               ("Fitted law (r0 high)", fr["hi"]), ("MACE-MP-0", fr["mace"])]], ["fit_si_r0.json"])

# 7. Morse pair terms
pm = json.load(open("params_mace.json"))["mace_vff"]
save("morse", [dict(pair="C-C", D=r3(pm["D_CC"]), a=r3(pm["a_CC"]), r0=r3(pm["r0_CC"]), r0_lo=r3(pm["r0_CC"]), r0_hi=r3(pm["r0_CC"]),
                    source="params_mace.json (force-matched to MACE)"),
               dict(pair="Si-C", D=r3(pm["D_SiC"]), a=r3(pm["a_SiC"]), r0=r3(fr["d"]["r0_SiC"]), r0_lo=r3(fr["lo"]["r0_SiC"]),
                    r0_hi=r3(fr["hi"]["r0_SiC"]), source="D, a: params_mace.json; r0: fit_si_r0.json (image fit)")],
     ["params_mace.json", "fit_si_r0.json"])

# 12. angle-resolved MD thresholds (Curta array) and the predicted jump probability (ed_angle.py)
ang = []
for f in sorted(pathlib.Path("curta_out").glob("md_thr_si_nb_[pm]*.json")):
    if "_T" in f.name: continue  # 200 fs convergence runs: section 13
    j = json.load(open(f)); lo, hi = j["threshold"]; s = "+z" if j["dir"] > 0 else "-z"
    t, p = j.get("theta", 0.0), j.get("phi", 0.0)
    toward = {0: "toward Si", 90: "sideways", 180: "away from Si"}.get(int(p), f"phi {p:g}") if t > 0 else "straight"
    ang.append(dict(key=f"{s} t{t:g} f{p:g}", side=s, theta=t, phi=p, direction=toward, E_lo=r3(lo),
                    E_hi=None if hi is None else r3(hi), E_mid=r3(lo if hi is None else (lo + hi) / 2), open=hi is None,
                    E_max_cos2=r3(emax(1e5, 12.011) * np.cos(np.radians(t)) ** 2)))
ang.sort(key=lambda r: (r["side"] != "+z", r["theta"], r["phi"]))
save("angles", ang, ["curta_out/md_thr_si_nb_[pm]*.json"])
pred = []
PRED = [("curta_out/ed_angle_si_nb.json", "MACE raw", "120 fs", ""),
        ("curta_out/ed_angle_si_nb_off2.57.json", "MACE + 2.57 eV", "120 fs", ""),
        ("curta_out/ed_angle_si_nb_T200_q.json", "MACE raw", "200 fs + relax", " (200 fs + relax)"),
        ("curta_out/ed_angle_si_nb_T200_q_off2.57.json", "MACE + 2.57 eV", "200 fs + relax", " (200 fs + relax)")]
for fn, model, run, sfx in PRED:
    if not pathlib.Path(fn).exists(): continue
    for kicks, v in json.load(open(fn))["prediction"].items():
        k = "straight kicks only" if kicks.startswith("theta=0") else "angle-resolved"
        pred.append(dict(key=f"{model}: {k}{sfx}", model=model, kicks=k, run=run, sigma_C_b=r3(v["sigma_C_mean_b"]),
                         p_pred=r3(v["p_jump_pred"])))
save("angle_pred", pred, [x[0] for x in PRED])

# 13. convergence: 200 fs MD + FIRE relaxation of the end state vs the 120 fs runs, same directions
conv = []
for f in sorted(pathlib.Path("curta_out").glob("md_thr_*_T200_q.json")):
    j2 = json.load(open(f)); j1 = json.load(open(str(f).replace("_T200_q", "")))
    mid = lambda t: t[0] if t[1] is None else (t[0] + t[1]) / 2
    t, p = j2.get("theta", 0.0), j2.get("phi", 0.0); s = "+z" if j2["dir"] > 0 else "-z"
    d = {0: "toward Si", 90: "sideways", 180: "away from Si"}.get(int(p), f"phi {p:g}") if t > 0 else "straight"
    conv.append(dict(key=f"{j2['case']} {s} t{t:g} f{p:g}", case=j2["case"], side=s, theta=t, direction=d,
                     E_120=r3(mid(j1["threshold"])), E_200q=r3(mid(j2["threshold"])),
                     shift=r3(mid(j2["threshold"]) - mid(j1["threshold"])), open=j2["threshold"][1] is None))
conv.sort(key=lambda r: (r["case"] != "pristine", r["side"] != "+z", r["theta"], r["direction"]))
save("convergence", conv, ["curta_out/md_thr_*_T200_q.json", "curta_out/md_thr_*.json"])
