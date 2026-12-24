"""bp_external: external (out-of-distribution) test sets, cached as 224x224 uint8 arrays.

Sets (never used for training, model selection or threshold tuning):
  plantdoc  - PlantDoc classification images (Singh et al., CoDS-COMAD 2020; CC BY 4.0), 5 of the 6 classes
  zenodo    - Irish Potato Imagery Dataset (Laizer et al., 2023, Zenodo 10.5281/zenodo.8286529; CC BY 4.0),
              smartphone field photographs from Tanzania; a stratified random sample per potato class
  field     - the authors' own field photographs (optional; sub-folders named after the classes)
"""
import os, io, re, json, random, hashlib, zipfile, subprocess, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
from bp_core import CLASSES, CLASS_TO_IDX, IMG_EXT, W, canonical_class, md5_file

PLANTDOC_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset"
PLANTDOC_MAP = {"Potato leaf early blight": "Potato_Early_blight", "Potato leaf late blight": "Potato_Late_blight",
                "Tomato Early blight leaf": "Tomato_Early_blight", "Tomato leaf late blight": "Tomato_Late_blight",
                "Tomato leaf": "Tomato_healthy"}
ZENODO_RECORD = "https://zenodo.org/records/8286529/files"
ZENODO_ZIPS = {"earlyblt.zip": "Potato_Early_blight", "lateblt.zip": "Potato_Late_blight", "healthy.zip": "Potato_healthy"}


def _load224(src):
    from PIL import Image, ImageOps
    im = Image.open(src)
    im = ImageOps.exif_transpose(im).convert("RGB")
    return np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.uint8)


def get_plantdoc(cfg, dst):
    """Sparse clone of the five relevant PlantDoc folders (train + test folders are pooled)."""
    dst = Path(dst)
    if cfg.get("PLANTDOC_DIR"):
        return Path(cfg["PLANTDOC_DIR"])
    if not (dst / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", PLANTDOC_REPO, str(dst)], check=True)
        pats = [f"/{s}/{k}/" for s in ("train", "test") for k in PLANTDOC_MAP]
        subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", "--no-cone"] + pats, check=True)
    return dst


def collect_plantdoc(root):
    rows = []
    for split in ("train", "test"):
        for folder, cls in PLANTDOC_MAP.items():
            d = Path(root) / split / folder
            if d.exists():
                for f in sorted(d.iterdir()):
                    if f.suffix.lower() in IMG_EXT:
                        rows.append(dict(path=str(f), cls=cls, source_split=split))
    return pd.DataFrame(rows)


ZENODO_API = "https://zenodo.org/api/records/8286529/files"
HF_MIRROR_ZIP = "https://huggingface.co/datasets/Project-AgML/potato_leaf_blight_classification/resolve/main/potato_leaf_blight.zip"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
                    "blight-audit/1.0 (research; dataset sampling)", "Accept": "*/*"}


def _session():
    import requests
    s = requests.Session(); s.headers.update(UA); return s


def _open_remote(url, tmp_name, cfg, allow_full=True):
    """Open a remote zip: HTTP range requests first (only sampled files are transferred), then a full download."""
    errs = []
    try:
        from remotezip import RemoteZip
        for suffix in (True, False):
            try:
                return RemoteZip(url, session=_session(), support_suffix_range=suffix), "range-requests", errs
            except Exception as e:
                errs.append(f"range(suffix={suffix}): {e!r}"[:200])
    except ImportError as e:
        errs.append(repr(e))
    if allow_full:
        try:
            tmp = Path(cfg.get("TMP", "/tmp")) / tmp_name
            with _session().get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(1 << 22):
                        f.write(ch)
            return zipfile.ZipFile(tmp), "full-download", errs
        except Exception as e:
            errs.append(f"full: {e!r}"[:200])
    return None, None, errs


def _cls_from_path(name):
    """Class from a member path of the mirror zip (folders earlyblt / lateblt / healthy)."""
    for comp in [c.lower() for c in Path(name).parts[:-1]][::-1]:
        if "early" in comp:
            return "Potato_Early_blight"
        if "late" in comp:
            return "Potato_Late_blight"
        if "healthy" in comp:
            return "Potato_healthy"
    return None


def sample_zenodo(cfg, dst, n_per_class, seed=42):
    """Sample n images per class from the Irish Potato Imagery Dataset. Sources tried in order:
    1. ZENODO_LOCAL_DIR with earlyblt.zip / lateblt.zip / healthy.zip (e.g. an attached Kaggle dataset);
    2. Zenodo record files and the Zenodo API (range requests, then full download);
    3. the AgML redistribution of the same dataset on Hugging Face (one 7.2 GB zip; range requests, then full download).
    Only the sampled images are transferred when range requests work."""
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    rows = []; info = {}; pending = {}
    for zname, cls in ZENODO_ZIPS.items():
        out = dst / cls; out.mkdir(exist_ok=True)
        have = sorted(out.glob("zen_*"))
        if len(have) >= n_per_class:
            rows += [dict(path=str(p), cls=cls) for p in have[:n_per_class]]
            info[cls] = dict(zip=zname, n_sampled=n_per_class, access="cached"); continue
        pending[zname] = cls

    def take(zf, names, cls, how, src):
        out = dst / cls
        names = sorted(n for n in names if os.path.splitext(n)[1].lower() in IMG_EXT and not n.endswith("/"))
        pick = random.Random(seed).sample(names, min(n_per_class, len(names)))
        for i, n in enumerate(pick):
            p = out / f"zen_{i:05d}{os.path.splitext(n)[1].lower()}"
            with zf.open(n) as fsrc, open(p, "wb") as f:
                f.write(fsrc.read())
            rows.append(dict(path=str(p), cls=cls, zip_member=n))
        info[cls] = dict(n_in_source=len(names), n_sampled=len(pick), access=how, source=src)

    tried = {}
    for zname, cls in list(pending.items()):
        local = Path(cfg.get("ZENODO_LOCAL_DIR") or "/nonexistent")
        cands = [p for p in (local / zname, *local.rglob(zname)) if p.exists()] if local.exists() else []
        zf = None; errs = []
        try:
            if cands:
                zf = zipfile.ZipFile(cands[0]); how, src = "local", str(cands[0])
            else:
                for url in (f"{ZENODO_RECORD}/{zname}?download=1", f"{ZENODO_API}/{zname}/content"):
                    zf, how, e = _open_remote(url, zname, cfg, allow_full=url.endswith("content"))
                    errs += e
                    if zf is not None:
                        src = url; break
            if zf is not None:
                take(zf, zf.namelist(), cls, how, "zenodo" if src.startswith("http") else src)
                pending.pop(zname)
        except Exception as e:
            errs.append(repr(e)[:200])
        finally:
            try:
                zf and zf.close()
            except Exception:
                pass
        tried[cls] = errs
        if pending.get(zname):
            print(f"Zenodo {zname} not reachable: {errs[-1] if errs else 'unknown error'}")
    if pending:
        print("Trying the AgML mirror of the same dataset on Hugging Face ...")
        zf, how, errs = _open_remote(HF_MIRROR_ZIP, "potato_leaf_blight.zip", cfg, allow_full=True)
        if zf is not None:
            try:
                by = {}
                for n in zf.namelist():
                    c = _cls_from_path(n)
                    if c:
                        by.setdefault(c, []).append(n)
                for zname, cls in list(pending.items()):
                    if by.get(cls):
                        take(zf, by[cls], cls, how, "huggingface:Project-AgML/potato_leaf_blight_classification")
                        pending.pop(zname)
            finally:
                zf.close()
        for zname, cls in pending.items():
            info[cls] = dict(zip=zname, error="; ".join((tried.get(cls) or []) + errs)[-600:])
    for cls, v in info.items():
        print(f"  {cls}: {v.get('n_sampled', 0)} images via {v.get('access', 'FAILED')} ({v.get('source', v.get('error', ''))[:120]})")
    json.dump(info, open(dst / "zenodo_sampling.json", "w"), indent=1)
    return pd.DataFrame(rows), info


def collect_field(field_dir):
    """Own field photographs: <FIELD_DIR>/<class-like folder>/<image>. Loose images get label -1 (unknown)."""
    rows = []
    for p in sorted(Path(field_dir).rglob("*")):
        if p.suffix.lower() in IMG_EXT:
            cls = canonical_class(p.parent.name)
            rows.append(dict(path=str(p), cls=cls if cls else None))
    return pd.DataFrame(rows)


def build_external_cache(cfg):
    """Build external_cache.npz (images uint8 N x 224 x 224 x 3, labels, set names) and external_index.csv."""
    out = W(cfg, "external"); out.mkdir(parents=True, exist_ok=True)
    frames = []; report = {}
    train_md5 = set(pd.read_csv(W(cfg, "meta", "manifest.csv")).md5)
    if cfg.get("RUN_PLANTDOC", True):
        try:
            root = get_plantdoc(cfg, Path(cfg.get("TMP", "/tmp")) / "plantdoc")
            d = collect_plantdoc(root); d["set"] = "plantdoc"; frames.append(d)
        except Exception as e:
            report["plantdoc_error"] = repr(e)[:300]; print("PlantDoc skipped:", e)
    if cfg.get("RUN_ZENODO", True):
        d, info = sample_zenodo(cfg, Path(cfg.get("TMP", "/tmp")) / "zenodo", int(cfg.get("ZENODO_N_PER_CLASS", 500)))
        report["zenodo_sampling"] = info
        if len(d):
            d["set"] = "zenodo"; frames.append(d)
    if cfg.get("FIELD_DIR") and Path(cfg["FIELD_DIR"]).exists():
        d = collect_field(cfg["FIELD_DIR"]); d["set"] = "field"; frames.append(d)
    if not frames:
        print("No external sets available."); return None
    df = pd.concat(frames, ignore_index=True)
    df["md5"] = [md5_file(p) for p in df.path]
    n0 = len(df); df = df.drop_duplicates(["set", "md5"]).reset_index(drop=True)
    report["external_duplicates_removed"] = int(n0 - len(df))
    report["external_overlap_with_plantvillage"] = int(df.md5.isin(train_md5).sum())
    df = df[~df.md5.isin(train_md5)].reset_index(drop=True)
    imgs, keep = [], []
    for i, p in enumerate(df.path):
        try:
            imgs.append(_load224(p)); keep.append(i)
        except Exception as e:
            print("unreadable external image skipped:", p, e)
    df = df.iloc[keep].reset_index(drop=True)
    df["label"] = [CLASS_TO_IDX.get(c, -1) if isinstance(c, str) else -1 for c in df.cls]
    np.savez_compressed(out / "external_cache.npz", images=np.stack(imgs), labels=df.label.values, sets=df.set.values)
    df.to_csv(out / "external_index.csv", index=False)
    report["counts"] = {s: d.cls.fillna("unknown").value_counts().to_dict() for s, d in df.groupby("set")}
    json.dump(report, open(out / "external_report.json", "w"), indent=1, default=str)
    return df, report