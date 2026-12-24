# Packs the large outputs of the full run (not in results_for_manuscript.zip) into three zip files and checks the counts.
#
# On Kaggle (recommended): in a new notebook, add the output of the notebook that ran the study as an input
#   (Add Input -> Your Work -> Notebooks), paste this file into a cell and run it. The source folder is found
#   automatically and the zips are written to /kaggle/working/zenodo.
# On your computer (Python 3, nothing to install):  python pack_for_zenodo.py path/to/blight_audit
import sys, zipfile
from pathlib import Path


def is_run_folder(p):
    return (p / "runs").is_dir() and (p / "gans").is_dir() and (p / "syn").is_dir()


def find_source():
    args = [a for a in sys.argv[1:] if not a.startswith("-") and not a.endswith(".json")]   # ignore Jupyter's own arguments
    if args:
        return Path(args[0])
    for base in (Path("/kaggle/input"), Path("/kaggle/working")):
        if base.is_dir():
            for runs in sorted(base.rglob("runs")):
                if runs.is_dir() and is_run_folder(runs.parent):
                    return runs.parent
    return Path("blight_audit")


W = find_source()
if not is_run_folder(W):
    sys.exit(f"Not the blight_audit output folder (it must contain runs, gans and syn): {W.resolve()}")
on_kaggle = str(W.resolve()).startswith("/kaggle/")
out = Path("/kaggle/working/zenodo") if on_kaggle else W.parent / "zenodo"
out.mkdir(parents=True, exist_ok=True)
print("source:", W.resolve(), "\noutput:", out.resolve())


def pack(name, pattern, expected):
    files = sorted(W.glob(pattern))
    status = "OK" if len(files) == expected else f"MISSING: expected {expected}"
    with zipfile.ZipFile(out / name, "w", zipfile.ZIP_STORED) as z:   # weights and PNGs are already compressed
        for f in files:
            z.write(f, f.relative_to(W))
    print(f"{name}: {len(files)} files, {(out / name).stat().st_size / 2**20:,.0f} MB  [{status}]")


pack("classifier_weights.zip", "runs/*/fold*/model.pt", 42)       # 8 configurations x 5 folds + 2 image-level-split runs
pack("gan_generators.zip", "gans/fold*/*/G.pt", 15)               # cDCGAN, CycleGAN and SAGAN generators x 5 folds
pack("synthetic_images.zip", "syn/fold*/*/*/*.png", 19529)        # every synthetic image used in training
