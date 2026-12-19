"""Paths for the ff22 scripts. Importing this module puts lib/ and the stage folders on sys.path and changes the working
directory to ff22/results/, where every script reads and writes its files (as all of them did in ff22/ before the
restructuring of 2026-12-19). FF22_RESULTS overrides the results folder (used by synth_movie.py and on Modal)."""
import os, sys

FF22 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(FF22)
RESULTS = os.environ.get("FF22_RESULTS") or os.path.join(FF22, "results")
STAGES = ("lib", "1_images", "2_tracking", "3_thresholds", "4_dft", "5_finetune", "6_beam")
for d in reversed(STAGES):
    p = os.path.join(FF22, d)
    if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
os.makedirs(RESULTS, exist_ok=True)
os.chdir(RESULTS)
