"""Multi-agent literature search for challenge 2.2 (Si-doped graphene force field).

Six research agents (one per track) run in parallel on the Claude API with the
server-side web_search / web_fetch tools; a seventh call merges their tables.
Only public literature and our own derived numbers are sent.

Usage (credentials: `ant auth login` or ANTHROPIC_API_KEY in your own shell):
    python lit_search.py --dry            # show prompts, no API call
    CAP_USD=25 python lit_search.py       # run all tracks, stop at the cost cap
    python lit_search.py --tracks 2,3     # run some tracks only
Outputs go to ff22/lit/out/: track_<n>.md / .json, LIT_REVIEW.md, lit_table.csv, cost.json
"""
import argparse, csv, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus

MODEL = "claude-fable-5-2"
PRICE = {"in": 8.0, "out": 40.0, "cache_w": 10.0, "cache_r": 0.20}  # $/MTok (Fable 5.2; cache write = 1.25x input, assumed)
SEARCH_PRICE = 10.0 / 1000                                            # $/search
OUT = Path(__file__).parent / "out"
CAP = float(os.environ.get("CAP_USD", "25"))
MAX_RESUMES = 8

OURS = """Our own results (Valleti et al. 2021 public HAADF video, 100 kV, 50 frames):
- Si-C bond length from image-space fit: r0(Si-C) = 1.913 A (3-fold Si).
- Keating VFF fit: C-C r0 1.4232 A; Si-C Morse D 4.06 eV, a 1.147 1/A, k_theta 2.75 eV/rad^2.
- Beam-driven 3-fold Si 'clear jump' probability 0.15 per frame at 6.33e5 e/A^2 per frame
  -> cross-section 26 b per Si -> displacement threshold of the C neighbour E_d = 17.1 eV
  (16.4-17.1 eV depending on event definition), McKinley-Feshbach with 300 K thermal averaging."""

def arxiv(q, n=40):
    return f"http://export.arxiv.org/api/query?search_query={quote_plus(q)}&max_results={n}&sortBy=relevance"

def openalex(q, n=25):
    return (f"https://api.openalex.org/works?search={quote_plus(q)}&per-page={n}"
            "&select=doi,title,publication_year,cited_by_count,open_access")

TRACKS = {
    1: ("Si-C interatomic potentials and Si dopant geometry in graphene",
        "Parameters of Si-C and C-C potentials usable for Si in graphene (Tersoff, Erhart-Albe, ReaxFF, "
        "Stillinger-Weber, MLIPs); DFT Si-C bond lengths, Si out-of-plane height, C-Si-C angles for 3-fold "
        "(SiC3) and 4-fold (SiC4) Si; Si-C bond energies.",
        ["all:silicon AND all:graphene AND all:dopant AND all:DFT", "all:Tersoff AND all:SiC AND all:potential",
         "all:ReaxFF AND all:silicon AND all:carbon"],
        ["silicon dopant graphene bond length DFT out-of-plane", "Si-C interatomic potential parameters"]),
    2: ("Displacement thresholds and knock-on cross-sections",
        "Displacement threshold energies E_d of C in pristine graphene and of C next to a Si dopant; Si "
        "sputtering thresholds; McKinley-Feshbach cross-sections with phonon/thermal velocity corrections; "
        "measured vs DFT-MD thresholds; acceleration-voltage dependence (60-100 kV).",
        ["all:displacement AND all:threshold AND all:graphene", "all:knock-on AND all:graphene AND all:silicon",
         "all:electron AND all:irradiation AND all:graphene AND all:cross AND all:section"],
        ["graphene displacement threshold energy knock-on", "silicon impurity graphene electron beam cross section"]),
    3: ("Beam-driven Si dopant dynamics in graphene",
        "Si-C bond inversion (Si jumps), Si migration, 3-fold to 4-fold conversion, Si loss under the STEM "
        "beam; measured rates or cross-sections per dose; atom-by-atom manipulation with the beam.",
        ["all:silicon AND all:graphene AND all:STEM AND all:dynamics", "all:atom AND all:manipulation AND all:graphene AND all:beam",
         "all:bond AND all:inversion AND all:graphene"],
        ["silicon dopant graphene electron beam jump bond inversion", "atom-by-atom manipulation graphene STEM silicon"]),
    4: ("Learning interatomic interactions from microscopy images or videos",
        "Methods that infer potentials, forces or energy landscapes from STEM/TEM/AFM image series "
        "(Bayesian inference, Boltzmann inversion, generative models, physics-informed ML); what they "
        "validated against; known pitfalls (non-equilibrium beam effects, finder bias).",
        ["all:STEM AND all:machine AND all:learning AND all:interactions", "all:inverse AND all:microscopy AND all:potential AND all:atomic",
         "all:Bayesian AND all:STEM AND all:graphene"],
        ["learning interatomic potential from electron microscopy images", "inferring interactions from STEM video"]),
    5: ("Atom-position precision and finder bias in HAADF-STEM",
        "Precision of atomic column/atom positions in HAADF-STEM (pm-level), effect of probe tails, "
        "scan distortion and drift; bias of atom finders/CNNs near heavy atoms; Z-contrast exponent for C vs Si.",
        ["all:STEM AND all:precision AND all:atomic AND all:positions", "all:HAADF AND all:Z-contrast AND all:graphene",
         "all:scan AND all:distortion AND all:STEM AND all:correction"],
        ["HAADF STEM atom position precision picometre", "Z-contrast exponent single atoms graphene"]),
    6: ("Machine-learned potentials for graphene defects and dopants",
        "Benchmarks of universal MLIPs (MACE-MP-0, CHGNet, M3GNet, SevenNet, etc.) and system-specific "
        "GAPs/NequIP for graphene vacancies, dopants, Si in graphene, displacement thresholds via MD.",
        ["all:MACE AND all:graphene", "all:machine AND all:learning AND all:potential AND all:graphene AND all:defects",
         "all:displacement AND all:threshold AND all:machine AND all:learning AND all:potential"],
        ["machine learning potential graphene defect benchmark", "universal interatomic potential graphene vacancy"]),
}

SYSTEM = """You are a careful research assistant for a materials-science team (STEM of Si-doped graphene).
Find primary literature, read it, and extract quantitative values with exact sources.
Rules:
- Prefer the paper itself (arxiv.org/abs/..., arxiv.org/html/..., publisher open-access pages) over search snippets.
  A value taken only from a snippet gets "verified": false.
- Never invent a DOI, arXiv id, number or page. If unsure, leave the field empty.
- Quotes: at most 15 words, only to anchor a number.
- Stop searching when new searches stop giving new papers; 10-25 good papers per track is enough."""

FORMAT = """Finish with:
1. A short narrative (<= 300 words): consensus, spread, open disagreements, and how our numbers compare.
2. One fenced ```json block holding a list of records with keys:
   quantity, value, unit, system (e.g. 'SiC3 in graphene', 'pristine graphene'), method
   ('experiment'|'DFT'|'DFT-MD'|'classical potential'|'MLIP'|'review'|'other'), voltage_kV,
   reference (first author year), title, doi, arxiv, location (section/table/figure/page), quote,
   verified (true/false), relevance (1-3), note."""

def prompt(n):
    title, scope, aq, oq = TRACKS[n]
    urls = "\n".join([f"- {arxiv(q)}" for q in aq] + [f"- {openalex(q)}" for q in oq])
    return (f"Track {n}: {title}\n\nScope: {scope}\n\n{OURS}\n\n"
            f"Starting points (you may fetch these API listings, then fetch the most relevant papers):\n{urls}\n\n"
            f"Also use web search freely.\n\n{FORMAT}")

TOOLS = [{"type": "web_search_20260318", "name": "web_search", "max_uses": 15},
         {"type": "web_fetch_20260318", "name": "web_fetch", "max_uses": 25, "max_content_tokens": 30000}]

lock = threading.Lock()
spent = {"usd": 0.0, "calls": 0, "searches": 0, "by_track": {}}

def cost_of(u):
    st = getattr(u, "server_tool_use", None)
    ns = (getattr(st, "web_search_requests", 0) or 0) if st else 0
    usd = ((u.input_tokens or 0) * PRICE["in"] + (u.output_tokens or 0) * PRICE["out"]
           + (getattr(u, "cache_creation_input_tokens", 0) or 0) * PRICE["cache_w"]
           + (getattr(u, "cache_read_input_tokens", 0) or 0) * PRICE["cache_r"]) / 1e6 + ns * SEARCH_PRICE
    return usd, ns

def book(track, u):
    usd, ns = cost_of(u)
    with lock:
        spent["usd"] += usd; spent["calls"] += 1; spent["searches"] += ns
        spent["by_track"][track] = spent["by_track"].get(track, 0) + usd
        json.dump(spent, open(OUT / "cost.json", "w"), indent=1)
        return spent["usd"]

def call(client, track, messages, tools, container=None, effort="high"):
    kw = dict(model=MODEL, max_tokens=64000, system=SYSTEM, messages=messages,
              thinking={"type": "adaptive"}, output_config={"effort": effort},
              cache_control={"type": "ephemeral"},
              betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    if tools: kw["tools"] = tools
    if container: kw["container"] = container
    with client.beta.messages.stream(**kw) as s:
        r = s.get_final_message()
    total = book(track, r.usage)
    print(f"[track {track}] stop={r.stop_reason} in={r.usage.input_tokens} out={r.usage.output_tokens} "
          f"total=${total:.2f}", flush=True)
    return r

def run_track(client, n):
    messages = [{"role": "user", "content": prompt(n)}]
    container = None
    r = None
    for i in range(MAX_RESUMES + 1):
        if spent["usd"] >= CAP:
            print(f"[track {n}] cost cap ${CAP} reached, stopping", flush=True); break
        r = call(client, n, messages, TOOLS, container)
        c = getattr(r, "container", None)
        if c is not None: container = c.id
        if r.stop_reason != "pause_turn": break
        messages.append({"role": "assistant", "content": r.content})
    if r is None: return None
    if r.stop_reason == "refusal":
        print(f"[track {n}] refused: {r.stop_details}", flush=True)
    text = "\n".join(b.text for b in r.content if b.type == "text")
    (OUT / f"track_{n}.md").write_text(f"# Track {n}: {TRACKS[n][0]}\n\n{text}\n")
    recs = parse_json(text)
    json.dump(recs, open(OUT / f"track_{n}.json", "w"), indent=1)
    print(f"[track {n}] done: {len(recs)} records", flush=True)
    return recs

def parse_json(text):
    m = re.findall(r"```json\s*(.*?)```", text, re.S)
    for blk in reversed(m):
        try:
            v = json.loads(blk)
            return v if isinstance(v, list) else v.get("records", [])
        except Exception:
            continue
    return []

def synthesize(client, all_recs):
    notes = "\n\n".join((OUT / f"track_{n}.md").read_text()[:12000]
                        for n in TRACKS if (OUT / f"track_{n}.md").exists())
    msg = (f"{OURS}\n\nBelow are reports from {len(TRACKS)} literature agents. Write LIT_REVIEW.md for the "
           "team (<= 1200 words, markdown): one section per quantity group (Si-C geometry, potentials, E_d and "
           "cross-sections, Si dynamics rates, image-based inference methods, STEM precision, MLIP benchmarks). "
           "For each: the literature range, the best 2-4 references, and whether our value agrees. Then a "
           "'Conflicts and gaps' list and a 'Must-cite' list (max 12, with DOI/arXiv). Use only facts from the "
           f"reports; mark unverified values.\n\n{notes}")
    r = call(client, 0, [{"role": "user", "content": msg}], None, effort="high")
    (OUT / "LIT_REVIEW.md").write_text("\n".join(b.text for b in r.content if b.type == "text") + "\n")

def write_csv(all_recs):
    keys = ["track", "quantity", "value", "unit", "system", "method", "voltage_kV", "reference", "title",
            "doi", "arxiv", "location", "quote", "verified", "relevance", "note"]
    with open(OUT / "lit_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader()
        for r in all_recs: w.writerow(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--tracks", default=",".join(map(str, TRACKS)))
    ap.add_argument("--no-synth", action="store_true")
    a = ap.parse_args()
    tracks = [int(t) for t in a.tracks.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dry:
        for n in tracks: print(f"===== track {n} =====\n{prompt(n)}\n")
        print(f"model {MODEL}, cap ${CAP}, tools {[t['name'] for t in TOOLS]}"); return
    import anthropic
    client = anthropic.Anthropic(max_retries=4)
    t0 = time.time()
    with ThreadPoolExecutor(len(tracks)) as ex:
        res = dict(zip(tracks, ex.map(lambda n: run_track(client, n), tracks)))
    all_recs = [dict(r, track=n) for n, rs in res.items() if rs for r in rs if isinstance(r, dict)]
    write_csv(all_recs)
    if not a.no_synth and spent["usd"] < CAP:
        synthesize(client, all_recs)
    print(f"done in {(time.time()-t0)/60:.1f} min, {len(all_recs)} records, ${spent['usd']:.2f}, "
          f"{spent['searches']} searches -> {OUT}")

if __name__ == "__main__":
    main()
