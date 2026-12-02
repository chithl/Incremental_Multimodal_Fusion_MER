#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00 - Run FIRST on the machine used for the real runs: checks the data against the manifest and reads the machine configuration.

Manifest (number of files of the MIREX-like dataset per cluster C1..C5):
    Audio  : 170 / 164 / 215 / 191 / 163  = 903 file
    Lyrics : 135 / 138 / 192 / 173 / 126  = 764 file .txt
    MIDIs  :  45 /  45 /  48 /  33 /  25  = 196 file
The data are the MIREX-like dataset (Panda & Paiva 2012), placed by the user in `mer/data/` (see README).
If files are missing or extra, prints EXACTLY which cluster differs and by how much, then stops (exit 1).

Writes <out>/resource_plan.json: CPU, RAM, GPU (name, VRAM), library versions.

Run:  python 00_check_data.py [--data mer/data] [--out <results directory>]
"""
import argparse
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Supports both the tree with a mer/ subdirectory and the flat layout (mer/ unpacked next to this script)
MER = os.path.join(HERE, "mer") if os.path.isdir(os.path.join(HERE, "mer")) else HERE
MANIFEST = {"Audio": [170, 164, 215, 191, 163], "Lyrics": [135, 138, 192, 173, 126],
            "MIDIs": [45, 45, 48, 33, 25]}
EXT = {"Audio": (".mp3", ".wav", ".au", ".flac"), "Lyrics": (".txt",), "MIDIs": (".mid", ".midi")}


def count(root, sub, k):
    n = 0
    for r, _, fs in os.walk(os.path.join(root, sub, "Cluster %d" % k)):
        n += sum(1 for f in fs if not f.startswith(".") and f.lower().endswith(EXT[sub]))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("MER_DATA_DIR", os.path.join(MER, "data")))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "runs"))
    a = ap.parse_args()
    ok = True
    print("Data: %s" % a.data)
    for sub, want in MANIFEST.items():
        got = [count(a.data, sub, k) for k in range(1, 6)]
        good = got == want
        ok &= good
        print("  %-6s %s  %s / expected %s" % (sub, "✓" if good else "✗", got, want))
        if not good:
            for k, (g, w) in enumerate(zip(got, want), 1):
                if g != w:
                    print("         Cluster %d: found %d, expected %d (%+d)" % (k, g, w, g - w))
    if not ok:
        print("\n⛔ The data do not match the manifest. Place the complete data/Audio|Lyrics|MIDIs/Cluster 1..5/<mood>/... "
              "of the MIREX-like dataset in %s and run again." % a.data)
        return 1

    plan = {"python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        import psutil
        plan["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        plan["ram_gb"] = None
    try:
        import torch
        plan["cuda"] = torch.cuda.is_available()
        plan["gpus"] = [{"name": torch.cuda.get_device_name(i),
                         "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 2 ** 30, 1)}
                        for i in range(torch.cuda.device_count())]
    except ImportError:
        plan["cuda"], plan["gpus"] = None, []
    sys.path.insert(0, MER)
    from utils.repro import library_versions
    plan["library_versions"] = library_versions()
    # Hint: with a GPU below 14 GB, only groups G1, G2 and G7 should be run on this machine (see README).
    vram = max([g["vram_gb"] for g in plan["gpus"]] or [0])
    plan["suggested_groups"] = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"] if vram >= 14 else ["G1", "G2", "G7"]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "resource_plan.json"), "w") as fh:
        json.dump(plan, fh, indent=1)
    print("\n✓ Data complete. Machine: %d CPU, RAM %s GB, GPU %s" % (
        plan["cpu_count"], plan["ram_gb"], plan["gpus"] or "none"))
    print("  Groups suggested for this machine: %s → %s/resource_plan.json" % (plan["suggested_groups"], a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
