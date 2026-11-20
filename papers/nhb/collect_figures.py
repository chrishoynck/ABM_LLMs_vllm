"""Copy every code-generated NHB figure into papers/nhb/figures/ under its manuscript file name.

The manuscript renames the repo's outputs (see figures.tsv), and five of the sources sit in
gitignored folders, so this folder is the one place on GitHub that holds exactly what the
paper shows. `--check` compares the copies pixel by pixel with the manuscript's own Fig/
folder; byte equality is not expected, because Overleaf and the JPEG export re-encode files.
"""
import argparse
import csv
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MANIFEST = os.path.join(HERE, "figures.tsv")
OUT_DIR = os.path.join(HERE, "figures")
# A pixel counts as different when any channel differs by more than this (0-255 scale);
# the margin absorbs JPEG re-encoding noise.
PIXEL_TOL = 8


def read_manifest(path=MANIFEST):
    """Read figures.tsv.

    Args:
        path (str): the manifest file.

    Returns:
        list[dict]: one row per figure, keys `paper_name`, `paper_item`, `source_path`.
    """
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def copy_figure(src, dst):
    """Copy one figure; a .jpg target is re-saved as JPEG from the PNG source.

    Args:
        src (str): source file in the repo.
        dst (str): target file in papers/nhb/figures/.
    """
    if dst.lower().endswith((".jpg", ".jpeg")) and not src.lower().endswith((".jpg", ".jpeg")):
        Image.open(src).convert("RGB").save(dst, "JPEG", quality=95)
    else:
        shutil.copyfile(src, dst)


def pixel_diff(a, b):
    """Share of pixels that differ between two images.

    Args:
        a (str): first image.
        b (str): second image.

    Returns:
        float | None: fraction of differing pixels, or None if the sizes differ.
    """
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    if x.shape != y.shape:
        return None
    return float((np.abs(x - y).max(axis=2) > PIXEL_TOL).mean())


def main():
    """Copy the figures, then optionally check them against a manuscript Fig/ folder."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", metavar="FIG_DIR",
                    help="manuscript Fig/ folder to compare the copies with")
    ap.add_argument("--no-copy", action="store_true",
                    help="only check the copies already in papers/nhb/figures/")
    args = ap.parse_args()

    rows = read_manifest()
    os.makedirs(OUT_DIR, exist_ok=True)
    missing = [r["source_path"] for r in rows if not os.path.exists(os.path.join(REPO, r["source_path"]))]
    if missing and not args.no_copy:
        sys.exit("missing source files:\n  " + "\n  ".join(missing))

    if not args.no_copy:
        for r in rows:
            copy_figure(os.path.join(REPO, r["source_path"]), os.path.join(OUT_DIR, r["paper_name"]))
        print(f"copied {len(rows)} figures -> {os.path.relpath(OUT_DIR, REPO)}/")

    if args.check:
        bad = 0
        for r in rows:
            ours = os.path.join(OUT_DIR, r["paper_name"])
            theirs = os.path.join(args.check, r["paper_name"])
            if not os.path.exists(theirs):
                print(f"  NOT IN PAPER  {r['paper_name']}")
                bad += 1
                continue
            d = pixel_diff(ours, theirs)
            # JPEG targets are re-encoded twice (ours and the manuscript's), PNGs not at all.
            limit = 0.05 if r["paper_name"].lower().endswith((".jpg", ".jpeg")) else 0.005
            ok = d is not None and d < limit
            bad += not ok
            status = "size differs" if d is None else f"{100 * d:5.2f}% px differ"
            print(f"  {'ok  ' if ok else 'DIFF'}  {status}  {r['paper_item']:<22} {r['paper_name']}")
        print(f"{len(rows) - bad}/{len(rows)} match the manuscript")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
