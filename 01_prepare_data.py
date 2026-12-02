#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01 - Arrange the MIREX-like dataset downloaded from Kaggle into the layout the code reads.

Source: https://www.kaggle.com/datasets/imsparsh/multimodal-mirex-emotion-dataset (CC BY-NC-SA 4.0)
    kaggle datasets download imsparsh/multimodal-mirex-emotion-dataset -p <download_dir> --unzip

The download keeps every file flat (dataset/Audio/001.mp3, dataset/Lyrics/001.txt, dataset/MIDIs/001.mid) and
ships Windows batch scripts that move them into cluster / mood folders. This script does the same on any OS,
using dataset/clusters.txt and dataset/categories.txt (line i = clip i, e.g. line 4 = 004.*):

    <out>/Audio/Cluster 1/Boisterous/001.mp3
    <out>/Lyrics/Cluster 1/Boisterous/001.txt
    <out>/MIDIs/Cluster 1/Boisterous/001.mid

Run:
    python 01_prepare_data.py --src <download_dir> [--out mer/data] [--link]
--link creates hard links instead of copies (same disk only). Existing files are left untouched.
Then check the result with 00_check_data.py.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODALITIES = {"Audio": ".mp3", "Lyrics": ".txt", "MIDIs": ".mid"}


def find_root(src):
    """Directory that holds clusters.txt, categories.txt and the Audio / Lyrics / MIDIs folders."""
    for d, dirs, files in os.walk(src):
        if "clusters.txt" in files and "categories.txt" in files and "Audio" in dirs:
            return d
    return None


def read_lines(path):
    with open(path, encoding="latin-1") as fh:
        return [line.rstrip("\r\n") for line in fh if line.strip()]


def main():
    ap = argparse.ArgumentParser(description="Arrange the Kaggle MIREX-like download into Cluster/mood folders")
    ap.add_argument("--src", required=True, help="directory of the unzipped Kaggle download")
    ap.add_argument("--out", default=os.environ.get("MER_DATA_DIR", os.path.join(HERE, "mer", "data")))
    ap.add_argument("--link", action="store_true", help="hard links instead of copies")
    a = ap.parse_args()

    root = find_root(a.src)
    if root is None:
        print("clusters.txt, categories.txt and Audio/ not found under %s" % a.src)
        return 1
    clusters = read_lines(os.path.join(root, "clusters.txt"))
    categories = read_lines(os.path.join(root, "categories.txt"))
    if len(clusters) != len(categories):
        print("clusters.txt (%d lines) and categories.txt (%d lines) differ in length" % (len(clusters), len(categories)))
        return 1

    for mod, ext in MODALITIES.items():
        src_dir = os.path.join(root, mod)
        if not os.path.isdir(src_dir):
            print("%-6s missing: %s" % (mod, src_dir))
            return 1
        files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(ext))
        done = skipped = 0
        for f in files:
            stem = os.path.splitext(f)[0]
            if not stem.isdigit() or not 1 <= int(stem) <= len(clusters):
                print("  %s: no cluster for %s, skipped" % (mod, f))
                continue
            i = int(stem) - 1
            dst_dir = os.path.join(a.out, mod, clusters[i], categories[i])
            dst = os.path.join(dst_dir, f)
            if os.path.exists(dst):
                skipped += 1
                continue
            os.makedirs(dst_dir, exist_ok=True)
            if a.link:
                os.link(os.path.join(src_dir, f), dst)
            else:
                shutil.copy2(os.path.join(src_dir, f), dst)
            done += 1
        print("%-6s %4d files arranged, %d already present" % (mod, done, skipped))
    print("Done: %s. Next: python 00_check_data.py --data %s" % (a.out, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
