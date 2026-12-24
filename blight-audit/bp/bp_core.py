"""bp_core: data audit, leaf-grouped folds, classifiers, GANs and the multi-GPU task queue.

Every number reported in the manuscript is produced by this package and its companions
(bp_external, bp_analysis, bp_gan_metrics, bp_xai, bp_advisory). Nothing is typed by hand.
"""
import os, sys, re, json, time, math, glob, random, shutil, hashlib, traceback, copy, socket
from pathlib import Path
import numpy as np
import pandas as pd

CLASSES = ["Potato_Early_blight", "Potato_Late_blight", "Potato_healthy",
           "Tomato_Early_blight", "Tomato_Late_blight", "Tomato_healthy"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SHORT = {"Potato_Early_blight": "P-EB", "Potato_Late_blight": "P-LB", "Potato_healthy": "P-H",
         "Tomato_Early_blight": "T-EB", "Tomato_Late_blight": "T-LB", "Tomato_healthy": "T-H"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIRS = {"segmented", "grayscale", "gray", "augmented"}

# Expected content of the six-class subset of the official PlantVillage colour images
# (github.com/spMohanty/PlantVillage-Dataset, raw/color): number of unique files and a
# fingerprint of their sorted MD5 hashes. Used to verify any mirror (e.g. Kaggle emmarex/plantdisease).
EXPECTED_DIGESTS = {
    "Potato_Early_blight": [1000, "d3d88e6f5e311282"], "Potato_Late_blight": [1000, "55ef540a049b65f1"],
    "Potato_healthy": [152, "ce6ec3e2c6e45f25"], "Tomato_Early_blight": [1000, "0d07e1bb1c0118e0"],
    "Tomato_Late_blight": [1901, "408c339a369d1205"], "Tomato_healthy": [1585, "71f57542e3339727"]}
LEAF_MAP_URL = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf-map.json"
LEAF_MAP_SHA256 = "3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b"

# ---------------------------------------------------------------- experimental design
CONFIGS = {
    "R18-real":     dict(arch="resnet18",        syn=[],                            weighted=False),
    "R18-allGAN":   dict(arch="resnet18",        syn=["cgan", "cyclegan", "sagan"], weighted=False),
    "EB0-real":     dict(arch="efficientnet_b0", syn=[],                            weighted=False),
    "EB0-weighted": dict(arch="efficientnet_b0", syn=[],                            weighted=True),
    "EB0-cGAN":     dict(arch="efficientnet_b0", syn=["cgan"],                      weighted=False),
    "EB0-CycleGAN": dict(arch="efficientnet_b0", syn=["cyclegan"],                  weighted=False),
    "EB0-SAGAN":    dict(arch="efficientnet_b0", syn=["sagan"],                     weighted=False),
    "EB0-allGAN":   dict(arch="efficientnet_b0", syn=["cgan", "cyclegan", "sagan"], weighted=False),
}
RECIPES = {  # as described in the original manuscript (Sections IV-C and IV-F)
    "resnet18":        dict(epochs=20, opt="adam",  lr=1e-4, wd=0.0,  sched="plateau", label_smoothing=0.0),
    "efficientnet_b0": dict(epochs=30, opt="adamw", lr=5e-5, wd=1e-4, sched="cosine",  label_smoothing=0.1),
}
GANS = ["cgan", "cyclegan", "sagan"]
GAN_EPOCHS = {"cgan": 100, "cyclegan": 50, "sagan": 60}


# ---------------------------------------------------------------- config / utils
def load_cfg(path=None):
    path = path or os.environ.get("BP_CONFIG", "bp_config.json")
    with open(path) as f:
        cfg = json.load(f)
    cfg["_path"] = str(path)
    return cfg

def W(cfg, *parts):
    p = Path(cfg["WORK"]).joinpath(*parts)
    return p

def seed_everything(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def task_seed(cfg, name):
    return (int(cfg.get("SEED", 42)) + int(hashlib.md5(name.encode()).hexdigest()[:6], 16)) % (2 ** 31)

def md5_file(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def log(msg, file=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if file:
        with open(file, "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- dataset discovery
def canonical_class(folder_name):
    s = folder_name.lower().replace("_", " ").replace("-", " ")
    crop = "Potato" if "potato" in s else ("Tomato" if "tomato" in s else None)
    if crop is None:
        return None
    if "early" in s and "blight" in s:
        return f"{crop}_Early_blight"
    if "late" in s and "blight" in s:
        return f"{crop}_Late_blight"
    if "healthy" in s:
        return f"{crop}_healthy"
    return None

def discover_images(roots):
    """Walk the given roots; keep images whose parent folder maps to one of the six classes."""
    rows = []
    for root in roots:
        root = Path(root)
        for dirpath, _, files in os.walk(root):
            rel = Path(dirpath).relative_to(root).parts
            if any(p.lower() in SKIP_DIRS for p in rel):
                continue
            cls = canonical_class(os.path.basename(dirpath))
            if cls is None:
                continue
            for f in files:
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    rows.append(dict(path=os.path.join(dirpath, f), cls=cls, file=f, folder=str(Path(dirpath))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- leaf grouping
def _identifier(file_name):
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    ident = re.sub(r"\.(jpg|jpeg|png)$", "", ident, flags=re.I)
    return ident.strip()

def official_leaf_id(class_name_pv, file_name, leaf_map):
    sug = leaf_map.get(_identifier(file_name).lower().strip())
    if not sug:
        return None
    if len(sug) == 1:
        return sug[0]
    for s in sug:
        if class_name_pv in s:
            return s
    return None

_LEAF = re.compile(r"^(?P<prefix>.*?)\s*leaf\s*(?P<num>\d+)(?P<dec>\.\d+)?(?:\s*day\s*\d+)?\s*$", re.I)
PV_NAME = {"Potato_Early_blight": "Potato___Early_blight", "Potato_Late_blight": "Potato___Late_blight",
           "Potato_healthy": "Potato___healthy", "Tomato_Early_blight": "Tomato___Early_blight",
           "Tomato_Late_blight": "Tomato___Late_blight", "Tomato_healthy": "Tomato___healthy"}

def leaf_group(cls, file_name, leaf_map, window=48):
    """(group_id, source). Sources: official leaf map; leaf number written in the file name;
    48-wide window over 4-digit photo counters (conservative); unique."""
    lid = official_leaf_id(PV_NAME[cls], file_name, leaf_map)
    if lid is not None:
        return f"{cls}|official|{lid}", "official"
    ident = _identifier(file_name)
    m = _LEAF.match(ident)
    if m:
        prefix = re.sub(r"\W+", "", m.group("prefix")).upper()
        n = int(m.group("num"))
        if m.group("dec") or n < 1000 or "DAY" in ident.upper():
            return f"{cls}|leafno|{prefix}|{n}", "filename_leaf_number"
        return f"{cls}|window{window}|{prefix}|{n // window}", "filename_counter_window"
    return f"{cls}|unique|{ident}", "unique"

def get_leaf_map(cfg):
    dst = W(cfg, "meta", "leaf-map.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        src = cfg.get("LEAF_MAP_PATH")
        if src and Path(src).exists():
            shutil.copy(src, dst)
        else:
            import urllib.request
            urllib.request.urlretrieve(LEAF_MAP_URL, dst)
    sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    if sha != LEAF_MAP_SHA256:
        print(f"WARNING: leaf-map.json sha256 {sha} differs from the expected {LEAF_MAP_SHA256}")
    return json.load(open(dst)), sha


# ---------------------------------------------------------------- manifest + audit + folds
def build_manifest(cfg):
    """Discover -> hash -> de-duplicate -> leaf groups -> leaf-grouped stratified folds."""
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    out = W(cfg, "meta"); out.mkdir(parents=True, exist_ok=True)
    raw = discover_images(cfg["DATA_ROOTS"])
    if raw.empty:
        raise RuntimeError(f"No potato/tomato images found under {cfg['DATA_ROOTS']}")
    raw = raw.sort_values(["cls", "path"]).reset_index(drop=True)
    raw["md5"] = [md5_file(p) for p in raw.path]
    audit = {"n_files_found": int(len(raw)),
             "n_files_found_per_class": raw.cls.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict(),
             "n_source_folders": int(raw.folder.nunique()),
             "source_folders": sorted(raw.folder.unique().tolist())}
    # exact duplicates: same bytes, possibly different names/folders
    first = raw.drop_duplicates("md5", keep="first").copy()
    audit["n_unique_images"] = int(len(first))
    audit["n_removed_exact_duplicates"] = int(len(raw) - len(first))
    cross = raw.groupby("md5").cls.nunique()
    audit["n_md5_in_more_than_one_class"] = int((cross > 1).sum())
    # duplicates that are NOT just second copies of a whole folder tree: same bytes, different UUID name
    def _suffix(f): return _identifier(f).lower()
    within = first.assign(sfx=first.file.map(_suffix))
    raw_sfx = raw.assign(sfx=raw.file.map(_suffix), uuid=raw.file.str.split("___").str[0])
    dd = raw_sfx.groupby("md5").agg(n=("path", "size"), names=("uuid", "nunique"))
    audit["n_md5_groups_with_distinct_names"] = int(((dd.n > 1) & (dd.names > 1)).sum())
    if (cross > 1).any():
        bad = cross[cross > 1].index
        first = first[~first.md5.isin(bad)]
        audit["note_conflicting_labels_removed"] = int(len(bad))
    df = first.reset_index(drop=True)
    # identity check against the official PlantVillage files
    ident = {}
    for c in CLASSES:
        s = "\n".join(sorted(set(df[df.cls == c].md5)))
        ident[c] = dict(n=int((df.cls == c).sum()), digest=hashlib.sha256(s.encode()).hexdigest()[:16],
                        expected_n=EXPECTED_DIGESTS[c][0], expected_digest=EXPECTED_DIGESTS[c][1])
        ident[c]["identical_to_official"] = (ident[c]["digest"] == ident[c]["expected_digest"])
    audit["identity_vs_official_plantvillage"] = ident
    audit["all_identical_to_official"] = bool(all(v["identical_to_official"] for v in ident.values()))
    # leaf groups
    leaf_map, sha = get_leaf_map(cfg)
    audit["leaf_map_sha256"] = sha
    gs = [leaf_group(r.cls, r.file, leaf_map) for r in df.itertuples()]
    df["group"] = [g for g, _ in gs]; df["group_src"] = [s for _, s in gs]
    df["label"] = df.cls.map(CLASS_TO_IDX).astype(int)
    audit["group_source_counts"] = df.group_src.value_counts().to_dict()
    audit["n_groups_per_class"] = df.groupby("cls").group.nunique().reindex(CLASSES).to_dict()
    audit["images_per_group_mean_per_class"] = df.groupby(["cls", "group"]).size().groupby(level=0).mean().reindex(CLASSES).round(2).to_dict()
    audit["n_images_in_multi_image_groups"] = int(df.groupby("group").path.transform("size").gt(1).sum())
    # leakage of the original image-level random split (70/15/15, random_state=42, per class)
    leak = {}
    for name, col in (("official_only", "g_off"), ("official_plus_leafno", "g_ln"), ("all_rules", "group")):
        d0 = df.copy()
        d0["g_off"] = [g if s == "official" else f"u{i}" for i, (g, s) in enumerate(zip(d0.group, d0.group_src))]
        d0["g_ln"] = [g if s in ("official", "filename_leaf_number") else f"u{i}" for i, (g, s) in enumerate(zip(d0.group, d0.group_src))]
        tot = lk = 0; per = {}
        for c, d in d0.groupby("cls"):
            d = d.sort_values("file")
            if len(d) < 8:
                continue
            tr, tmp = train_test_split(d, test_size=0.30, random_state=42)
            va, te = train_test_split(tmp, test_size=0.50, random_state=42)
            k = int(te[col].isin(set(tr[col])).sum()); per[c] = [k, int(len(te))]; lk += k; tot += len(te)
        leak[name] = dict(n_leaky=lk, n_test=tot, frac=(lk / tot if tot else float("nan")), per_class=per)
    audit["random_split_leakage"] = leak
    if cfg.get("QUICK") and cfg.get("QUICK_MAX_PER_CLASS"):   # dry run only: subsample AFTER the full-data audit
        rng = np.random.RandomState(0)
        keep = []
        for c, d in df.groupby("cls"):
            keep += list(rng.choice(d.index, size=min(len(d), cfg["QUICK_MAX_PER_CLASS"]), replace=False))
        df = df.loc[sorted(keep)].reset_index(drop=True)
        audit["quick_subsample_per_class"] = int(cfg["QUICK_MAX_PER_CLASS"])
    # leaf-grouped stratified K folds; validation = leaf-grouped 1/VAL_SPLITS of the training part
    K, V, seed = int(cfg.get("N_FOLDS", 5)), int(cfg.get("VAL_SPLITS", 8)), int(cfg.get("SEED", 42))
    sgkf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=seed)
    df["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(df, df.label, df.group)):
        df.loc[te, "fold"] = k
    for k in range(K):
        role = np.where(df.fold == k, "test", "train").astype(object)
        tr_idx = np.where(df.fold != k)[0]
        vk = StratifiedGroupKFold(n_splits=V, shuffle=True, random_state=seed + k)
        _, va_rel = next(vk.split(df.iloc[tr_idx], df.label.iloc[tr_idx], df.group.iloc[tr_idx]))
        role[tr_idx[va_rel]] = "val"
        df[f"role_f{k}"] = role
        for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
            assert not (set(df.group[role == a]) & set(df.group[role == b])), f"leaf overlap {a}/{b} in fold {k}"
    # original protocol (audit only): per-class image-level 70/15/15 split, random_state=42, ignores leaves
    roleR = np.array(["train"] * len(df), dtype=object)
    for c, d in df.groupby("cls"):
        d = d.sort_values("file")
        if len(d) < 8:
            continue
        tr, tmp = train_test_split(d, test_size=0.30, random_state=42)
        va, te = train_test_split(tmp, test_size=0.50, random_state=42)
        roleR[va.index.values] = "val"; roleR[te.index.values] = "test"
    df["role_fR"] = roleR
    teR = df[df.role_fR == "test"]; trR = set(df[df.role_fR == "train"].group)
    audit["random_split_used_test_sharing_leaf"] = dict(n=int(teR.group.isin(trR).sum()), n_test=int(len(teR)))
    split_tbl = {}
    for k in range(K):
        split_tbl[k] = {r: df[df[f"role_f{k}"] == r].cls.value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()
                        for r in ("train", "val", "test")}
    audit["split_counts"] = split_tbl
    audit["n_images_final"] = int(len(df))
    df.to_csv(out / "manifest.csv", index=False)
    json.dump({c: i for i, c in enumerate(CLASSES)}, open(out / "class_to_idx.json", "w"), indent=1)
    json.dump(audit, open(out / "data_audit.json", "w"), indent=1, default=str)
    return df, audit

def load_manifest(cfg):
    df = pd.read_csv(W(cfg, "meta", "manifest.csv"))
    check_label_integrity(df, json.load(open(W(cfg, "meta", "class_to_idx.json"))))
    return df

def check_label_integrity(df, saved=None):
    """Labels are derived ONLY from the canonical class list. Any disagreement between the folder-derived
    class name and the integer label aborts the run (guards against the original class-index fault)."""
    saved = CLASS_TO_IDX if saved is None else saved
    if saved != CLASS_TO_IDX:
        raise AssertionError(f"class_to_idx changed: {saved} vs {CLASS_TO_IDX}")
    bad = df[df.label != df.cls.map(CLASS_TO_IDX)]
    if len(bad):
        raise AssertionError(f"{len(bad)} rows have a label that does not match their class name")
    return True


# ---------------------------------------------------------------- torch helpers
def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMN_MEAN, IMN_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def transforms_cls():
    from torchvision import transforms as T
    train = T.Compose([T.Resize((256, 256)), T.RandomCrop(224), T.RandomHorizontalFlip(), T.RandomRotation(20),
                       T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(IMN_MEAN, IMN_STD)])
    evalt = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMN_MEAN, IMN_STD)])
    return train, evalt

class ImageList:
    """Minimal dataset over (path, label) pairs; labels are canonical indices, never folder order."""
    def __init__(self, items, tf):
        self.items, self.tf = list(items), tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        from PIL import Image
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), int(y)

class ArrayImages:
    """uint8 HxWx3 arrays (external sets cache)."""
    def __init__(self, arr, tf_tensor):
        self.arr, self.tf = arr, tf_tensor
    def __len__(self):
        return len(self.arr)
    def __getitem__(self, i):
        return self.tf(self.arr[i]), 0

def array_tf():
    from torchvision import transforms as T
    return T.Compose([T.ToTensor(), T.Normalize(IMN_MEAN, IMN_STD)])

def loader(ds, batch, shuffle, cfg):
    import torch
    nw = int(cfg.get("NUM_WORKERS", 2))
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=nw,
                                       pin_memory=torch.cuda.is_available(), drop_last=False,
                                       persistent_workers=False)


# ---------------------------------------------------------------- classifiers
def build_classifier(arch, pretrained=True):
    import torch.nn as nn
    from torchvision import models
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        for p in m.parameters():
            p.requires_grad = False
        for p in m.layer4.parameters():
            p.requires_grad = True
        m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, len(CLASSES)))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        for p in m.parameters():
            p.requires_grad = False
        for blk in m.features[-3:]:
            for p in blk.parameters():
                p.requires_grad = True
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, len(CLASSES)))
    else:
        raise ValueError(arch)
    return m

def gradcam_layer(model, arch):
    return model.layer4 if arch == "resnet18" else model.features[-1]

def set_train_mode(model):
    import torch.nn as nn
    model.train()
    for m in model.modules():  # frozen BatchNorm layers keep ImageNet statistics
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()

def predict_logits(model, dl, dev):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                o = model(x)
            out.append(o.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, len(CLASSES)), np.float32)

def synthetic_items(cfg, fold, gans):
    items, counts = [], {}
    for g in gans:
        for c in CLASSES:
            files = sorted(glob.glob(str(W(cfg, "syn", f"fold{fold}", g, c, "*.png"))))
            items += [(f, CLASS_TO_IDX[c]) for f in files]
            counts[f"{g}:{c}"] = len(files)
    return items, counts

def run_classifier_task(cfg, fold, config_name, logf):
    import torch, torch.nn as nn, torch.optim as optim
    spec = CONFIGS[config_name]; arch = spec["arch"]; rec = dict(RECIPES[arch])
    if cfg.get("EPOCHS_OVERRIDE", {}).get(arch):
        rec["epochs"] = int(cfg["EPOCHS_OVERRIDE"][arch])
    dev = device(); seed = task_seed(cfg, f"cls{fold}{config_name}"); seed_everything(seed)
    df = load_manifest(cfg); role = df[f"role_f{fold}"]
    tr = df[role == "train"]; va = df[role == "val"]; te = df[role == "test"]
    items = list(zip(tr.path, tr.label))
    syn_items, syn_counts = synthetic_items(cfg, fold, spec["syn"])
    items += syn_items
    train_tf, eval_tf = transforms_cls()
    bs = int(cfg.get("BATCH", 32))
    dl_tr = loader(ImageList(items, train_tf), bs, True, cfg)
    dl_va = loader(ImageList(zip(va.path, va.label), eval_tf), 64, False, cfg)
    dl_te = loader(ImageList(zip(te.path, te.label), eval_tf), 64, False, cfg)
    model = build_classifier(arch, cfg.get("PRETRAINED", True)).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if rec["opt"] == "adam":
        opt = optim.Adam(params, lr=rec["lr"])
    else:
        opt = optim.AdamW(params, lr=rec["lr"], weight_decay=rec["wd"])
    sched = (optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=3) if rec["sched"] == "plateau"
             else optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rec["epochs"]))
    weight = None
    if spec["weighted"]:
        n = np.bincount([y for _, y in items], minlength=len(CLASSES)).astype(float)
        w = n.sum() / (len(CLASSES) * np.maximum(n, 1))          # w_i = N / (C * N_i)
        weight = torch.tensor(w, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=rec["label_smoothing"])
    crit_eval = nn.CrossEntropyLoss(label_smoothing=rec["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best = (-1.0, float("inf")); best_state = None; hist = []; t0 = time.time()
    yv = torch.tensor(va.label.values)
    for ep in range(1, rec["epochs"] + 1):
        set_train_mode(model); tl = tc = tn = 0; te0 = time.time()
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                out = model(x)
            loss = crit(out.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
        lv = torch.tensor(predict_logits(model, dl_va, dev))
        vloss = crit_eval(lv, yv).item(); vacc = (lv.argmax(1) == yv).float().mean().item()
        if rec["sched"] == "plateau":
            sched.step(vloss)
        else:
            sched.step()
        hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=tc / tn, val_loss=vloss, val_acc=vacc,
                         lr=opt.param_groups[0]["lr"], seconds=time.time() - te0))
        if (vacc > best[0]) or (vacc == best[0] and vloss < best[1]):   # max val accuracy, ties -> lower val loss
            best = (vacc, vloss); best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            hist[-1]["best"] = True
        log(f"[{config_name} f{fold}] ep {ep}/{rec['epochs']} train {tl/tn:.4f}/{tc/tn:.4f} val {vloss:.4f}/{vacc:.4f}", logf)
    model.load_state_dict(best_state)
    out = W(cfg, "runs", config_name, f"fold{fold}"); out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    preds = dict(val_logits=predict_logits(model, dl_va, dev), val_idx=va.index.values, val_labels=va.label.values,
                 test_logits=predict_logits(model, dl_te, dev), test_idx=te.index.values, test_labels=te.label.values)
    ext = W(cfg, "external", "external_cache.npz")
    if ext.exists():
        z = np.load(ext, allow_pickle=True)
        preds["ext_logits"] = predict_logits(model, loader(ArrayImages(z["images"], array_tf()), 64, False, cfg), dev)
    np.savez_compressed(out / "preds.npz", **preds)
    meta = dict(config=config_name, fold=fold, arch=arch, recipe=rec, seed=seed, n_train_real=int(len(tr)),
                n_train_synthetic=len(syn_items), synthetic_counts=syn_counts, n_val=int(len(va)), n_test=int(len(te)),
                best_epoch=int(max((h["epoch"] for h in hist if h.get("best")), default=0)),
                best_val_acc=best[0], train_seconds=time.time() - t0,
                peak_gpu_mem_mb=(torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None),
                device=str(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"),
                trainable_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                total_params=int(sum(p.numel() for p in model.parameters())))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- GANs (architectures as in the manuscript)
def gan_modules():
    import torch, torch.nn as nn, torch.nn.functional as F
    NZ, NEMB, S = 100, 100, 64

    def up(i, o, k=4, s=2, p=1):
        return [nn.ConvTranspose2d(i, o, k, s, p, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]

    class CondGenerator(nn.Module):  # noise(100)+embedding(100) -> 5 transposed-conv blocks -> 64x64x3 (4,396,504 params)
        def __init__(self, ngf=64, n_classes=6):
            super().__init__()
            self.emb = nn.Embedding(n_classes, NEMB)
            self.net = nn.Sequential(*up(NZ + NEMB, ngf * 8, 4, 1, 0), *up(ngf * 8, ngf * 4), *up(ngf * 4, ngf * 2),
                                     *up(ngf * 2, ngf), nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False), nn.Tanh())
        def forward(self, z, y):
            return self.net(torch.cat([z, self.emb(y)], 1)[..., None, None])

    class CondDiscriminator(nn.Module):  # image + broadcast class map -> 5 strided convs
        def __init__(self, ndf=64, n_classes=6):
            super().__init__()
            self.emb = nn.Embedding(n_classes, S * S)
            def blk(i, o, bn=True):
                return [nn.Conv2d(i, o, 4, 2, 1, bias=False)] + ([nn.BatchNorm2d(o)] if bn else []) + [nn.LeakyReLU(0.2, True)]
            self.net = nn.Sequential(*blk(4, ndf, False), *blk(ndf, ndf * 2), *blk(ndf * 2, ndf * 4), *blk(ndf * 4, ndf * 8),
                                     nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False))
        def forward(self, x, y):
            return self.net(torch.cat([x, self.emb(y).view(-1, 1, S, S)], 1)).view(-1)

    class SelfAttention(nn.Module):  # SAGAN attention with learnable residual gate gamma
        def __init__(self, c):
            super().__init__()
            self.q, self.k, self.v = nn.Conv2d(c, c // 8, 1), nn.Conv2d(c, c // 8, 1), nn.Conv2d(c, c, 1)
            self.gamma = nn.Parameter(torch.zeros(1))
        def forward(self, x):
            B, C, H, Wd = x.shape; N = H * Wd
            q = self.q(x).view(B, -1, N).permute(0, 2, 1); k = self.k(x).view(B, -1, N)
            a = F.softmax(torch.bmm(q, k), dim=-1)
            o = torch.bmm(self.v(x).view(B, C, N), a.permute(0, 2, 1)).view(B, C, H, Wd)
            return x + self.gamma * o, a

    class SAGenerator(nn.Module):  # cGAN generator + self-attention at 8x8
        def __init__(self, ngf=64, n_classes=6):
            super().__init__()
            self.emb = nn.Embedding(n_classes, NEMB)
            self.b1 = nn.Sequential(*up(NZ + NEMB, ngf * 8, 4, 1, 0)); self.b2 = nn.Sequential(*up(ngf * 8, ngf * 4))
            self.attn = SelfAttention(ngf * 4)
            self.rest = nn.Sequential(*up(ngf * 4, ngf * 2), *up(ngf * 2, ngf), nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False), nn.Tanh())
        def forward(self, z, y, return_attn=False):
            x = self.b2(self.b1(torch.cat([z, self.emb(y)], 1)[..., None, None])); x, a = self.attn(x); img = self.rest(x)
            return (img, a) if return_attn else img

    class ResBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, bias=False), nn.InstanceNorm2d(c), nn.ReLU(True),
                                   nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3, bias=False), nn.InstanceNorm2d(c))
        def forward(self, x):
            return x + self.b(x)

    class CycleGenerator(nn.Module):  # ResNet generator, 6 residual blocks (7,833,987 params)
        def __init__(self, ngf=64, n_blocks=6):
            super().__init__()
            L = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7, bias=False), nn.InstanceNorm2d(ngf), nn.ReLU(True),
                 nn.Conv2d(ngf, ngf * 2, 3, 2, 1, bias=False), nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
                 nn.Conv2d(ngf * 2, ngf * 4, 3, 2, 1, bias=False), nn.InstanceNorm2d(ngf * 4), nn.ReLU(True)]
            L += [ResBlock(ngf * 4) for _ in range(n_blocks)]
            L += [nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, 2, 1, output_padding=1, bias=False), nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
                  nn.ConvTranspose2d(ngf * 2, ngf, 3, 2, 1, output_padding=1, bias=False), nn.InstanceNorm2d(ngf), nn.ReLU(True),
                  nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
            self.net = nn.Sequential(*L)
        def forward(self, x):
            return self.net(x)

    class PatchDiscriminator(nn.Module):
        def __init__(self, ndf=64):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(3, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
                                     nn.Conv2d(ndf, ndf * 2, 4, 2, 1), nn.InstanceNorm2d(ndf * 2), nn.LeakyReLU(0.2, True),
                                     nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1), nn.InstanceNorm2d(ndf * 4), nn.LeakyReLU(0.2, True),
                                     nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1), nn.InstanceNorm2d(ndf * 8), nn.LeakyReLU(0.2, True),
                                     nn.Conv2d(ndf * 8, 1, 4, 1, 1))
        def forward(self, x):
            return self.net(x)

    return dict(NZ=NZ, S=S, CondGenerator=CondGenerator, CondDiscriminator=CondDiscriminator, SAGenerator=SAGenerator,
                CycleGenerator=CycleGenerator, PatchDiscriminator=PatchDiscriminator)

def gan_tf():
    from torchvision import transforms as T
    return T.Compose([T.Resize((64, 64)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

def weights_init(m):
    import torch.nn as nn
    n = m.__class__.__name__
    if "Conv" in n and hasattr(m, "weight") and m.weight is not None:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in n:
        nn.init.normal_(m.weight.data, 1.0, 0.02); nn.init.constant_(m.bias.data, 0)

def denorm(x):
    return (x * 0.5 + 0.5).clamp(0, 1)

def save_images(t, folder, prefix):
    from torchvision.utils import save_image
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(t):
        save_image(im, folder / f"{prefix}_{i:05d}.png")

def gan_epochs(cfg, name):
    return int(cfg.get("GAN_EPOCHS_OVERRIDE", {}).get(name, GAN_EPOCHS[name]))

def run_gan_task(cfg, fold, name, logf):
    import torch, torch.nn as nn, torch.optim as optim
    dev = device(); seed = task_seed(cfg, f"gan{fold}{name}"); seed_everything(seed)
    M = gan_modules(); NZ = M["NZ"]
    df = load_manifest(cfg); tr = df[df[f"role_f{fold}"] == "train"]   # GANs see the training part only
    out = W(cfg, "gans", f"fold{fold}", name); out.mkdir(parents=True, exist_ok=True)
    syn_root = W(cfg, "syn", f"fold{fold}", name)
    if syn_root.exists():
        shutil.rmtree(syn_root)
    t0 = time.time(); rows = []; meta = dict(gan=name, fold=fold, seed=seed, n_train_images=int(len(tr)),
                                         train_set_digest=hashlib.sha1("".join(sorted(tr.md5)).encode()).hexdigest())
    if name in ("cgan", "sagan"):
        ds = ImageList(zip(tr.path, tr.label), gan_tf())
        dl = torch.utils.data.DataLoader(ds, batch_size=min(int(cfg.get("BATCH_GAN", 64)), len(ds)), shuffle=True,
                                         num_workers=int(cfg.get("NUM_WORKERS", 2)), drop_last=True)
        G = (M["CondGenerator"]() if name == "cgan" else M["SAGenerator"]()).to(dev); D = M["CondDiscriminator"]().to(dev)
        G.apply(weights_init); D.apply(weights_init)
        bce = nn.BCEWithLogitsLoss()
        oG = optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999)); oD = optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
        E = gan_epochs(cfg, name)
        for ep in range(1, E + 1):
            gl = dl_ = n = 0
            for x, y in dl:
                x, y = x.to(dev), y.to(dev); b = x.size(0); z = torch.randn(b, NZ, device=dev); fake = G(z, y)
                oD.zero_grad()
                lD = bce(D(x, y), torch.full((b,), 0.9, device=dev)) + bce(D(fake.detach(), y), torch.zeros(b, device=dev))
                lD.backward(); oD.step()
                oG.zero_grad(); lG = bce(D(fake, y), torch.ones(b, device=dev)); lG.backward(); oG.step()
                gl += lG.item(); dl_ += lD.item(); n += 1
            rows.append(dict(epoch=ep, G_loss=gl / max(n, 1), D_loss=dl_ / max(n, 1)))
            if ep == 1 or ep % 10 == 0 or ep == E:
                log(f"[{name} f{fold}] ep {ep}/{E} G {rows[-1]['G_loss']:.3f} D {rows[-1]['D_loss']:.3f}", logf)
        G.eval()
        n_tr = tr.cls.value_counts().reindex(CLASSES).fillna(0).astype(int)
        if name == "cgan":
            target = int(cfg.get("TARGET_PER_CLASS", 1200))
            need = {c: max(0, target - int(n_tr[c])) for c in CLASSES}
        else:
            need = {c: int(cfg.get("N_SAGAN_PER_CLASS", 120)) for c in CLASSES}
        with torch.no_grad():
            for c in CLASSES:
                k = need[c]; done_ = 0
                while done_ < k:
                    b = min(256, k - done_)
                    img = denorm(G(torch.randn(b, NZ, device=dev), torch.full((b,), CLASS_TO_IDX[c], device=dev, dtype=torch.long))).cpu()
                    save_images(img, syn_root / c, f"{name}_{done_:05d}")
                    done_ += b
        meta["generated_per_class"] = need
        torch.save(G.state_dict(), out / "G.pt")
        meta["generator_params"] = int(sum(p.numel() for p in G.parameters()))
    else:  # CycleGAN, corrected to a class-specific mapping: Tomato_healthy (A) <-> Tomato_Early_blight (B)
        A = tr[tr.cls == "Tomato_healthy"].path.tolist(); B = tr[tr.cls == "Tomato_Early_blight"].path.tolist()
        tf = gan_tf()
        class Unpaired:
            def __len__(self): return len(A)
            def __getitem__(self, i):
                from PIL import Image
                return tf(Image.open(A[i]).convert("RGB")), tf(Image.open(random.choice(B)).convert("RGB"))
        dl = torch.utils.data.DataLoader(Unpaired(), batch_size=min(16, len(A)), shuffle=True,
                                         num_workers=int(cfg.get("NUM_WORKERS", 2)), drop_last=True)
        G_AB, G_BA = M["CycleGenerator"]().to(dev), M["CycleGenerator"]().to(dev)
        D_A, D_B = M["PatchDiscriminator"]().to(dev), M["PatchDiscriminator"]().to(dev)
        for m in (G_AB, G_BA, D_A, D_B):
            m.apply(weights_init)
        mse, l1 = nn.MSELoss(), nn.L1Loss()
        oG = optim.Adam(list(G_AB.parameters()) + list(G_BA.parameters()), 2e-4, betas=(0.5, 0.999))
        oD = optim.Adam(list(D_A.parameters()) + list(D_B.parameters()), 2e-4, betas=(0.5, 0.999))
        pools = ([], [])
        def query(pool, imgs, n=50):
            out_ = []
            for im in imgs.detach():
                im = im.unsqueeze(0)
                if len(pool) < n: pool.append(im); out_.append(im)
                elif random.random() > 0.5:
                    k = random.randrange(n); out_.append(pool[k].clone()); pool[k] = im
                else: out_.append(im)
            return torch.cat(out_)
        E = gan_epochs(cfg, name)
        for ep in range(1, E + 1):
            gl = dl_ = n = 0
            for a, b in dl:
                a, b = a.to(dev), b.to(dev)
                oG.zero_grad(); fb, fa = G_AB(a), G_BA(b); pb, pa = D_B(fb), D_A(fa)
                l_adv = mse(pb, torch.ones_like(pb)) + mse(pa, torch.ones_like(pa))
                l_cyc = l1(G_BA(fb), a) + l1(G_AB(fa), b)
                l_idt = l1(G_AB(b), b) + l1(G_BA(a), a)
                lG = l_adv + 10.0 * l_cyc + 5.0 * l_idt; lG.backward(); oG.step()
                oD.zero_grad(); fb_, fa_ = query(pools[1], fb), query(pools[0], fa)
                rB, fB, rA, fA = D_B(b), D_B(fb_), D_A(a), D_A(fa_)
                lD = 0.5 * (mse(rB, torch.ones_like(rB)) + mse(fB, torch.zeros_like(fB))) + \
                     0.5 * (mse(rA, torch.ones_like(rA)) + mse(fA, torch.zeros_like(fA)))
                lD.backward(); oD.step(); gl += lG.item(); dl_ += lD.item(); n += 1
            rows.append(dict(epoch=ep, G_loss=gl / max(n, 1), D_loss=dl_ / max(n, 1)))
            if ep == 1 or ep % 5 == 0 or ep == E:
                log(f"[cyclegan f{fold}] ep {ep}/{E} G {rows[-1]['G_loss']:.3f} D {rows[-1]['D_loss']:.3f}", logf)
        G_AB.eval(); rng = random.Random(seed)
        src = rng.sample(A, min(int(cfg.get("N_CYCLEGAN", 500)), len(A)))
        from PIL import Image
        from torchvision import transforms as T
        t = T.Compose([T.Resize((64, 64)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        with torch.no_grad():
            for i in range(0, len(src), 64):
                x = torch.stack([t(Image.open(p).convert("RGB")) for p in src[i:i + 64]]).to(dev)
                save_images(denorm(G_AB(x)).cpu(), syn_root / "Tomato_Early_blight", f"cyclegan_{i:05d}")
        # rename sequentially to avoid prefix collisions
        files = sorted((syn_root / "Tomato_Early_blight").glob("*.png"))
        for j, f in enumerate(files):
            f.rename(f.with_name(f"cyc_{j:05d}.png"))
        meta["generated_per_class"] = {"Tomato_Early_blight": len(files)}
        meta["source_images"] = [os.path.basename(p) for p in src]
        meta["domains"] = dict(A_Tomato_healthy=len(A), B_Tomato_Early_blight=len(B))
        torch.save(G_AB.state_dict(), out / "G.pt")
        meta["generator_params"] = int(sum(p.numel() for p in G_AB.parameters()))
    pd.DataFrame(rows).to_csv(out / "losses.csv", index=False)
    meta["train_seconds"] = time.time() - t0
    meta["epochs"] = gan_epochs(cfg, name)
    json.dump(meta, open(out / "meta.json", "w"), indent=1, default=str)


# ---------------------------------------------------------------- task queue (one worker per GPU, resumable)
def all_tasks(cfg):
    K = int(cfg.get("N_FOLDS", 5)); folds = cfg.get("FOLDS_TO_RUN") or list(range(K))
    configs = cfg.get("CONFIGS_TO_RUN") or list(CONFIGS)
    tasks = []
    for k in folds:
        for g in GANS:
            if any(g in CONFIGS[c]["syn"] for c in configs):
                tasks.append(dict(id=f"gan__f{k}__{g}", kind="gan", fold=k, name=g, deps=[]))
    for c in configs:  # real-only first (no dependencies), GAN configs later
        for k in folds:
            tasks.append(dict(id=f"cls__f{k}__{c}", kind="cls", fold=k, name=c,
                              deps=[f"gan__f{k}__{g}" for g in CONFIGS[c]["syn"]]))
    if cfg.get("RUN_RANDOM_SPLIT_AUDIT", True):   # original image-level split, real data only, one run per backbone
        for c in ("R18-real", "EB0-real"):
            if c in configs:
                tasks.append(dict(id=f"cls__fR__{c}", kind="cls", fold="R", name=c, deps=[]))
    tasks.sort(key=lambda t: (t["kind"] != "gan", len(t["deps"]) > 0, str(t["fold"])))
    return tasks

def _qpath(cfg, tid, ext):
    return W(cfg, "queue", f"{tid}.{ext}")

def task_state(cfg, tid):
    for s in ("done", "failed", "lock"):
        if _qpath(cfg, tid, s).exists():
            return s
    return "todo"

def clear_stale_locks(cfg):
    q = W(cfg, "queue"); q.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in q.glob("*.lock"):
        f.unlink(); n += 1
    if cfg.get("RETRY_FAILED", True):
        for f in q.glob("*.failed"):
            f.unlink()
    return n

def worker(cfg_path, worker_id=0):
    cfg = load_cfg(cfg_path)
    logf = W(cfg, "logs", f"worker{worker_id}.log"); logf.parent.mkdir(parents=True, exist_ok=True)
    import torch
    log(f"worker {worker_id} on {socket.gethostname()} device={device()} "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", logf)
    while True:
        tasks = all_tasks(cfg); states = {t["id"]: task_state(cfg, t["id"]) for t in tasks}
        todo = [t for t in tasks if states[t["id"]] == "todo"]
        if not todo:
            break
        runnable = [t for t in todo if all(states.get(d) == "done" for d in t["deps"])]
        blocked_forever = [t for t in todo if any(states.get(d) == "failed" for d in t["deps"])]
        for t in blocked_forever:
            _qpath(cfg, t["id"], "failed").write_text("dependency failed")
        claimed = None
        for t in runnable:
            try:
                fd = os.open(_qpath(cfg, t["id"], "lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"worker {worker_id} {time.time()}".encode()); os.close(fd); claimed = t; break
            except FileExistsError:
                continue
        if claimed is None:
            if all(states[t["id"]] != "todo" or t in blocked_forever for t in tasks):
                break
            time.sleep(15); continue
        log(f"worker {worker_id} START {claimed['id']}", logf); t0 = time.time()
        try:
            if claimed["kind"] == "gan":
                run_gan_task(cfg, claimed["fold"], claimed["name"], logf)
            else:
                run_classifier_task(cfg, claimed["fold"], claimed["name"], logf)
            _qpath(cfg, claimed["id"], "done").write_text(f"{time.time() - t0:.1f}")
            log(f"worker {worker_id} DONE {claimed['id']} in {(time.time() - t0) / 60:.1f} min", logf)
        except Exception:
            tb = traceback.format_exc()
            _qpath(cfg, claimed["id"], "failed").write_text(tb)
            log(f"worker {worker_id} FAILED {claimed['id']}\n{tb}", logf)
        finally:
            lk = _qpath(cfg, claimed["id"], "lock")
            if lk.exists():
                lk.unlink()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log(f"worker {worker_id} finished", logf)

def queue_summary(cfg):
    tasks = all_tasks(cfg); st = [task_state(cfg, t["id"]) for t in tasks]
    return {s: st.count(s) for s in ("done", "lock", "todo", "failed")}, len(tasks)

def launch_workers(cfg_path, n_workers=None, poll=60):
    """Start one worker process per GPU (CUDA_VISIBLE_DEVICES pinned) and wait, printing progress."""
    import subprocess, torch
    cfg = load_cfg(cfg_path)
    n_gpu = torch.cuda.device_count()
    n = n_workers or max(1, n_gpu)
    clear_stale_locks(cfg)
    procs = []
    here = os.path.dirname(os.path.abspath(__file__))
    for i in range(n):
        env = dict(os.environ); env["BP_CONFIG"] = str(cfg_path); env["PYTHONPATH"] = here + os.pathsep + env.get("PYTHONPATH", "")
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
        W(cfg, "logs").mkdir(parents=True, exist_ok=True)
        lf = open(W(cfg, "logs", f"worker{i}.stdout"), "w")
        procs.append(subprocess.Popen([sys.executable, "-u", "-c", f"import bp_core; bp_core.worker({str(cfg_path)!r}, {i})"],
                                      env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=here))
        time.sleep(3)
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        s, tot = queue_summary(cfg)
        print(f"[{(time.time() - t0) / 60:6.1f} min] tasks: {s['done']}/{tot} done, {s['lock']} running, "
              f"{s['failed']} failed", flush=True)
    s, tot = queue_summary(cfg)
    print(f"all workers finished: {s}")
    failed = [t["id"] for t in all_tasks(cfg) if task_state(cfg, t["id"]) == "failed"]
    for t in failed:
        print("FAILED:", t, "\n", _qpath(cfg, t, "failed").read_text()[-1500:])
    return s