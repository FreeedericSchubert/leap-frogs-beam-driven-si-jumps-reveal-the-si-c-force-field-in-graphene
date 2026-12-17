"""Build the ~2 min summary video for challenge 2.2 (silent, captioned; narration text in video/narration.md).
Draft produced with AI assistance (Claude). Needs the challenge data (data/get_data.py), the result files in ff22/
and ffmpeg. Run from anywhere:
    python video/make_video.py        -> video/ff22_summary.mp4  (1920 x 1080, 30 fps), video/stills/"""
import os, sys, json, shutil, subprocess, tempfile
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ff22")
sys.path.insert(0, R); os.chdir(R)
from common import load, PX

plt.rcParams.update({"font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20, "legend.fontsize": 15,
                     "legend.frameon": False, "axes.linewidth": 1.2, "lines.linewidth": 2.2})
W, H, DPI, FPS = 16, 9, 120, 30
MOVIE_FPS = 4          # raw frames per second in the movie scene
NAVY, RED, BLUE = "#12355b", "#c0392b", "#257de0"
J = lambda f: json.load(open(os.path.join(R, f)))


def new(title):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.text(0.04, 0.92, title, fontsize=34, fontweight="bold", color=NAVY, va="center")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.865, 0.865], color=NAVY, lw=2))
    fig.text(0.96, 0.012, "ML for Microscopy Hackathon 3 · challenge 2.2 · AI-assisted", fontsize=13, color="0.45", ha="right")
    return fig


def bullets(fig, items, x=0.04, y=0.80, size=23, width=0.40, gap=0.026):
    for it in items:
        big = it.startswith("!")
        t = fig.text(x, y, ("" if big else "•  ") + it.lstrip("!"), fontsize=size + (3 if big else 0), va="top", wrap=True,
                     fontweight="bold" if big else "normal", color=NAVY if big else "k")
        t._get_wrap_line_width = lambda w=width: w * W * DPI
        fig.canvas.draw()
        nl = len(t._get_wrapped_text().split("\n"))
        y -= nl * (size + (3 if big else 0)) * 1.3 / 72 / H + gap
    return y


def picture(fig, rect, name):
    a = fig.add_axes(rect); a.imshow(plt.imread(os.path.join(R, name)), interpolation="lanczos"); a.axis("off"); return a


def save(fig, path):
    fig.savefig(path, dpi=DPI); plt.close(fig)


def still(png, seconds, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-t", str(seconds), "-i", png,
                    "-vf", "scale=1920:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), out], check=True)


def main():
    tmp = tempfile.mkdtemp(prefix="ff22video_"); seg = []
    S, F = load()

    # ---- 1 title
    fig = new("From a STEM movie to a Si–C force field")
    bullets(fig, ["!The task", "50 frames of Si-doped graphene (HAADF-STEM, 100 kV, 33.5 s per frame; Valleti et al. 2021)",
                  "Find the Si–C interaction, validate it, predict the dynamics",
                  "!What we measure", "How long the Si–C bond is: from the images",
                  "How much energy breaks it: from the Si jumps the beam causes",
                  "!What we test", "Which atomistic model (MACE, xTB, DFT) gets both right, on data the fits never saw"],
            width=0.88, size=25)
    p = os.path.join(tmp, "s1.png"); save(fig, p); seg.append((p, 9))

    # ---- 2 movie
    mdir = os.path.join(tmp, "movie"); os.makedirs(mdir); lo, hi = np.percentile(S, [1, 99.7])
    for t in range(len(S)):
        fig = new("The data: only the Si sites move")
        a = fig.add_axes([0.04, 0.07, 0.42, 0.42 * W / H]); a.axis("off")
        a.imshow(np.clip((S[t] - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
        si = F[t][F[t][:, 2] == 1]
        a.scatter(si[:, 1], si[:, 0], s=330, facecolors="none", edgecolors="#f2a600", linewidths=2)
        L = 10 / PX; a.plot([500 - L, 500], [495, 495], color="white", lw=5); a.text(500 - L / 2, 483, "1 nm", color="white", ha="center", fontsize=17)
        a.set_xlim(0, S.shape[2] - 1); a.set_ylim(S.shape[1] - 1, 0)
        fig.text(0.52, 0.80, f"frame {t + 1}/{len(S)} · {t * 33.5 / 60:.1f} min", fontsize=28, fontweight="bold")
        bullets(fig, ["Circles: Si atoms (brighter than C)",
                      "A 3-fold Si jumps or disappears in 19 % of the frames",
                      "The carbon lattice away from Si and holes stays intact",
                      "!Two traps", "Each frame averages 33.5 s: bond-length spread is noise, not temperature. No Boltzmann inversion.",
                      "The atom finder is biased next to the bright Si. We fit images, not detected positions."],
                x=0.52, y=0.72, width=0.44, size=21, gap=0.022)
        save(fig, os.path.join(mdir, f"f{t:04d}.png"))
    mv = os.path.join(tmp, "movie.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(MOVIE_FPS), "-i", os.path.join(mdir, "f%04d.png"),
                    "-vf", "scale=1920:1080", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), mv], check=True)
    seg.append((mv, None))

    # ---- 3 force field
    fig = new("The force field: Si–C length fitted to the images")
    bullets(fig, ["Morse bond stretch + angle bend + out-of-plane term; C–C terms from MACE-MP-0 forces",
                  "38 image patches of 3-fold Si, averaged and compared with simulated images",
                  "On simulated images with a known answer the method is right to 0.004 Å (0.007 Å with noise)",
                  "!Seen from above: Si–C = 1.62 ± 0.05 Å.   Bond-length parameter: 1.91 Å (1.77–2.09)",
                  "Limit: a top view cannot see how far the Si sticks out of the sheet"], width=0.90, size=21, gap=0.016)
    picture(fig, [0.04, 0.025, 0.92, 0.425], "final_laws.png")
    p = os.path.join(tmp, "s3.png"); save(fig, p); seg.append((p, 16))

    # ---- 4 bond breaking
    dy = J("dynamics.json")["results"]["3f: jump or loss >1.1 Å"]; hd = J("dynamics_heldout.json") if os.path.exists(os.path.join(R, "dynamics_heldout.json")) else None
    fig = new("Bond breaking from the Si jumps")
    bullets(fig, ["A beam electron knocks a C next to the Si out of place; the Si moves into the gap",
                  f"We track every Si: a 3-fold Si jumps or is lost in {100 * dy['p']:.0f} % of frames ({100 * dy['p68'][0]:.0f}–{100 * dy['p68'][1]:.0f} %)",
                  "Rate ÷ electron dose = cross-section; knock-on theory (McKinley–Feshbach, with thermal vibration) turns it into a threshold energy",
                  "!C next to Si: 16.4–17.1 eV.   Pristine C: 21 eV",
                  "A 100 kV electron gives a resting C at most 20.1 eV: the pristine lattice survives, Si sites do not",
                  "Check on unseen frames: rates from the first half predict 10 of 12 event counts in the second half"],
            width=0.45, size=20, gap=0.022)
    a = fig.add_axes([0.58, 0.16, 0.37, 0.60]); D = __import__("pickle").load(open(os.path.join(R, "si_disp.pkl"), "rb"))
    v = np.array(D["3f"])[:, 1]; a.hist(v[v <= 2.9], np.arange(0, 3.01, 0.1), color=BLUE); a.set_xlim(0, 3)
    a.axvline(1.1, color="k", ls="--", lw=1.5); a.text(1.16, a.get_ylim()[1] * 0.93, "jump", fontsize=18)
    for x0 in (1.42, 2.46): a.axvline(x0, color="0.6", ls=":", lw=1.5)
    a.set_xlabel("Si displacement to the next frame (Å)"); a.set_ylabel("count"); a.set_title(f"3-fold Si, n = {len(v)} ({(v > 2.9).sum()} lost, not shown)")
    p = os.path.join(tmp, "s4.png"); save(fig, p); seg.append((p, 17))

    # ---- 5 ladder (ready-made 1920 x 1080 slide from ladder_nice.py)
    seg.append((os.path.join(R, "ladder_nice_video.png"), 15))

    # ---- 6 one model, both observables
    g = J("relax_v2.json"); jv = np.array(J("jump_vectors.json")["rows"]); nf = J("kv_nofit.json")["results"]
    pn = [v for k, v in nf.items() if k.startswith("spread")][0]["p100"]
    fig = new("A DFT-trained model, nothing fitted to the movie")
    bullets(fig, ["MACE-MP-0's easiest escape route (sideways kick, 11 eV) does not exist in DFT: right for the wrong reason",
                  "Fine-tune v2: trained on DFT kicks in all directions, tested on kicks it never saw",
                  f"!Predicts {pn:.2f} jumps per Si per frame. Observed: {dy['p']:.2f}",
                  f"!Same model, bond length seen from above: {g['mh3_ft_v2']['Si_sub3']['sic_proj_scaled']:.2f} Å. Images: 1.62 ± 0.05 Å",
                  "Simulated jumps move the Si by one bond (1.4–1.5 Å), as observed (1.35 Å)",
                  "But observed jumps do not follow the bond directions: the mechanism is not confirmed"],
            width=0.45, size=20, gap=0.022)
    a = fig.add_axes([0.58, 0.16, 0.37, 0.60]); m = jv[:, 1] > 0.5
    a.scatter(jv[m, 2], jv[m, 1], s=70, color=BLUE, alpha=0.75, lw=0, label="observed Si moves")
    a.plot([0], [1.45], "*", color=RED, ms=30, mec="k", clip_on=False, zorder=5, label="simulated: Si–C exchange")
    a.axhline(1.1, color="k", ls="--", lw=1.5); a.set_xlim(-2, 62); a.set_ylim(0.4, 3.1)
    a.set_xlabel("angle to the nearest Si–C bond (°)"); a.set_ylabel("Si displacement (Å)"); a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handletextpad=0.3)
    p = os.path.join(tmp, "s6.png"); save(fig, p); seg.append((p, 18))

    # ---- 7 other voltages
    f = J("kv_forecast.json"); k = np.array(f["kV"]); c1 = np.array(f["spread"]); c0 = np.array(f["no_spread"])
    i60, i80, i100 = (list(k).index(x) for x in (60, 80, 100))
    fig = new("Other voltages: a forecast with nothing fitted")
    bullets(fig, ["At 60 kV an electron gives a C at most 11.6 eV, below every threshold: jumps need a C already moving towards the beam",
                  "The threshold is not one number: lattice vibration spreads it by about 1 eV",
                  "!With this spread the model gives the measured 60/55 kV ratio: 9.8 vs 9.9 ± 1.5",
                  f"Absolute 60 kV rate: {f['susi2014_60kV_b'][0] / c1[i60]:.0f}× too low, about 1 eV of threshold. A localised electronic excitation "
                  "(TDDFT: 1.1–1.4 eV) could supply it, if it lives long enough",
                  f"!Testable: at 80 kV about {c1[i100] / c1[i80]:.0f}× fewer jumps per electron than at 100 kV"],
            width=0.45, size=20, gap=0.022)
    a = fig.add_axes([0.59, 0.16, 0.36, 0.60])
    a.fill_between(k, f["spread_lo"], f["spread_hi"], color=BLUE, alpha=0.25, lw=0); a.plot(k, c1, color=BLUE, lw=3.5, label="model + threshold spread")
    a.plot(k, np.where(c0 > 0, c0, np.nan), color="0.45", ls=":", lw=2.5, label="model, fixed thresholds")
    eb = lambda x0, mm, **kw: a.errorbar([x0], [mm[0]], yerr=[[mm[0] - mm[1]], [mm[2] - mm[0]]], capsize=6, ms=13, elinewidth=2.5, zorder=5, ls="none", **kw)
    eb(100, f["movie_100kV_b"], marker="o", color=RED, label="this movie"); eb(60, f["susi2014_60kV_b"], marker="s", color="k", label="Susi 2014")
    a.set_yscale("log"); a.set_ylim(1e-4, 300); a.set_xlim(44, 121); a.set_xlabel("beam voltage (kV)"); a.set_ylabel("Si jump cross-section (barn)")
    a.legend(loc="lower right")
    p = os.path.join(tmp, "s7.png"); save(fig, p); seg.append((p, 20))

    # ---- 8 claims
    fig = new("What we claim, and what we do not")
    bullets(fig, ["!We claim", "A Si–C force field with an image-fitted bond length and its error",
                  "A Si–C bond-breaking energy from the movie that DFT, xTB and a DFT-trained model reproduce",
                  "Jump rates at 100 kV and 55–60 kV predicted with nothing fitted, checked on unseen frames and unseen DFT kicks",
                  "!We do not claim", "The Si height, an exact dose (±30 % current moves the threshold by about 1 eV), or the jump mechanism",
                  "A dynamical model of electronic excitation; the dynamics of edge and 4-fold Si",
                  "!Code, data and every number: public GitHub repository, ff22/RESULTS.md"], width=0.88, size=23)
    p = os.path.join(tmp, "s8.png"); save(fig, p); seg.append((p, 14))

    # ---- assemble
    parts = []
    for j, (src, sec) in enumerate(seg):
        if sec is None: parts.append(src)
        else:
            out = os.path.join(tmp, f"p{j}.mp4"); still(src, sec, out); parts.append(out)
    lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    V = os.path.join(R, "..", "video"); out = os.path.join(V, "ff22_summary.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", out], check=True)
    os.makedirs(os.path.join(V, "stills"), exist_ok=True)
    for j, (src, sec) in enumerate(seg):
        if sec is not None: shutil.copy(src, os.path.join(V, "stills", f"slide{j + 1}.png"))
    shutil.copy(os.path.join(mdir, "f0025.png"), os.path.join(V, "stills", "slide2_movie_frame.png"))
    shutil.rmtree(tmp); print("written", out)


if __name__ == "__main__":
    main()
