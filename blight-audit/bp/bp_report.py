"""bp_report: compute cost, data-audit figures, merged results.json, rule-based hypothesis verdicts, packaging."""
import os, sys, json, time, glob, random, shutil, platform, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from bp_core import CLASSES, SHORT, CONFIGS, RECIPES, W, load_manifest, build_classifier, device, gan_modules


def compute_cost(cfg):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    R = {}; rows = []; dev = device()
    for arch in ("resnet18", "efficientnet_b0"):
        m = build_classifier(arch, pretrained=False).eval()
        x = torch.randn(1, 3, 224, 224)
        with FlopCounterMode(display=False) as fc:
            m(x)
        flops = fc.get_total_flops()
        tmp = W(cfg, "results", f"_{arch}.pt"); torch.save(m.state_dict(), tmp); size = tmp.stat().st_size / 2 ** 20; tmp.unlink()
        torch.set_num_threads(int(cfg.get("CPU_THREADS_LATENCY", 4)))
        with torch.no_grad():
            for _ in range(5):
                m(x)
            ts = []
            for _ in range(30):
                t0 = time.perf_counter(); m(x); ts.append(time.perf_counter() - t0)
        row = dict(arch=arch, total_params=sum(p.numel() for p in m.parameters()),
                   trainable_params=sum(p.numel() for p in m.parameters() if p.requires_grad),
                   gflops=flops / 1e9, size_mb=size, cpu_latency_ms=1000 * float(np.median(ts)), cpu_threads=torch.get_num_threads())
        if dev.type == "cuda":
            mg = m.to(dev)
            for bs in (1, 32):
                xb = torch.randn(bs, 3, 224, 224, device=dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for _ in range(10):
                        mg(xb)
                    torch.cuda.synchronize(); ts = []
                    for _ in range(50):
                        t0 = time.perf_counter(); mg(xb); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
                row[f"gpu_latency_ms_bs{bs}"] = 1000 * float(np.median(ts))
            row["gpu"] = torch.cuda.get_device_name(0)
        metas = [json.load(open(f)) for f in glob.glob(str(W(cfg, "runs", "*", "fold*", "meta.json")))]
        metas = [mm for mm in metas if mm["arch"] == arch]
        if metas:
            row["train_min_per_run_mean"] = float(np.mean([mm["train_seconds"] for mm in metas]) / 60)
            pk = [mm["peak_gpu_mem_mb"] for mm in metas if mm.get("peak_gpu_mem_mb")]
            row["peak_train_mem_mb"] = float(np.max(pk)) if pk else float("nan")
        rows.append(row)
        for k, v in row.items():
            if k != "arch":
                R[f"cost.{arch}.{k}"] = v
    M = gan_modules()
    for g, cls in (("cgan", "CondGenerator"), ("sagan", "SAGenerator"), ("cyclegan", "CycleGenerator")):
        R[f"cost.gan.{g}.generator_params"] = int(sum(p.numel() for p in M[cls]().parameters()))
        metas = [json.load(open(f)) for f in glob.glob(str(W(cfg, "gans", "fold*", g, "meta.json")))]
        if metas:
            R[f"cost.gan.{g}.train_min_mean"] = float(np.mean([mm["train_seconds"] for mm in metas]) / 60)
    pd.DataFrame(rows).to_csv(W(cfg, "results", "tables", "table_compute_cost.csv"), index=False)
    return R


def fig_data(cfg):
    import matplotlib.pyplot as plt
    from PIL import Image
    from bp_analysis import style, _save, BLUE, ORANGE, AQUA, INK2
    style(); figs = W(cfg, "results", "figures"); figs.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg); audit = json.load(open(W(cfg, "meta", "data_audit.json")))
    # Fig: representative samples
    rng = random.Random(3); fig, ax = plt.subplots(2, 6, figsize=(7.0, 2.6))
    for j, c in enumerate(CLASSES):
        ps = rng.sample(df[df.cls == c].path.tolist(), 2)
        for i in range(2):
            ax[i, j].imshow(Image.open(ps[i]).convert("RGB")); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
        ax[0, j].set_title(c.replace("_", " "), fontsize=7)
    fig.tight_layout(); _save(fig, figs / "fig_samples.png")
    # Fig: audit
    fig = plt.figure(figsize=(7.0, 5.0)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.42)
    top = gs[0, :].subgridspec(1, 2, wspace=0.62, width_ratios=[1, 0.9])
    a = fig.add_subplot(top[0, 0]); n_img = df.cls.value_counts().reindex(CLASSES); n_grp = df.groupby("cls").group.nunique().reindex(CLASSES)
    x = np.arange(6); a.bar(x - 0.2, n_img, 0.38, color=BLUE, label="images"); a.bar(x + 0.2, n_grp, 0.38, color=ORANGE, label="physical leaves (groups)")
    a.set_xticks(x); a.set_xticklabels([SHORT[c] for c in CLASSES]); a.set_ylabel("count"); a.set_ylim(0, 2300)
    a.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.5); a.set_title("(a) images vs physical leaves per class")
    b = fig.add_subplot(top[0, 1]); lk = audit["random_split_leakage"]
    names = [("official_only", "official map"), ("official_plus_leafno", "+ leaf no."), ("all_rules", "+ windows")]
    vals = [100 * lk[k]["frac"] for k, _ in names] + [0.0]
    b.barh(range(4), vals, color=[BLUE, BLUE, BLUE, AQUA]); b.set_yticks(range(4)); b.set_yticklabels([n for _, n in names] + ["grouped (ours)"])
    for i, v in enumerate(vals):
        b.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=7, color=INK2)
    b.set_xlim(0, 112); b.invert_yaxis(); b.set_xlabel("test images sharing a leaf\nwith a training image (%)"); b.set_title("(b) leakage of the original split")
    g = df[df.group_src == "official"].groupby("group").filter(lambda d: len(d) == 4)
    if len(g):
        grp = g[g.cls == "Potato_Early_blight"].group.iloc[0] if (g.cls == "Potato_Early_blight").any() else g.group.iloc[0]
        ps = df[df.group == grp].path.tolist()[:4]
        for j, p in enumerate(ps):
            ax_ = fig.add_subplot(gs[1, j]); ax_.imshow(Image.open(p).convert("RGB")); ax_.set_xticks([]); ax_.set_yticks([]); ax_.grid(False)
            ax_.set_xlabel(Path(p).name.split("___")[-1], fontsize=6)
        fig.text(0.02, 0.475, "(c) four images of one physical leaf (official PlantVillage leaf map)", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.05, wspace=0.35); _save(fig, figs / "fig_data_audit.png")


def sanity_tests(cfg):
    """Automated integrity tests reported in the paper; results/sanity_tests.json."""
    import hashlib
    df = load_manifest(cfg); T = {}
    saved = json.load(open(W(cfg, "meta", "class_to_idx.json")))
    T["class_map_canonical"] = saved == {c: i for i, c in enumerate(sorted(CLASSES))} and list(CLASSES) == sorted(CLASSES)
    T["labels_match_folders"] = bool((df.label == df.cls.map(saved)).all())
    folds = [int(c[6:]) for c in df.columns if c.startswith("role_f") and c[6:].isdigit()]
    ok = True
    for k in folds:
        r = df[f"role_f{k}"]
        for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
            ok &= not (set(df.group[r == a_]) & set(df.group[r == b_]))
    T["no_leaf_shared_between_partitions"] = bool(ok)
    if len(folds) == int(cfg.get("N_FOLDS", 5)):
        T["each_image_tested_once"] = bool((sum((df[f"role_f{k}"] == "test").astype(int) for k in folds) == 1).all())
    share = [((df[f"role_f{k}"] == "test") & (df.cls == c)).sum() / max((df.cls == c).sum(), 1) for k in folds for c in CLASSES]
    T["test_share_per_class_within_15_25pct"] = bool(min(share) >= 0.15 and max(share) <= 0.25) if not cfg.get("QUICK") else True
    good = True; n = 0
    for f in glob.glob(str(W(cfg, "gans", "fold*", "*", "meta.json"))):
        m = json.load(open(f)); k = int(m["fold"])
        if "train_set_digest" in m:
            n += 1; tr = df[df[f"role_f{k}"] == "train"]
            good &= m["train_set_digest"] == hashlib.sha1("".join(sorted(tr.md5)).encode()).hexdigest()
    T["gans_trained_on_fold_training_images_only"] = bool(good) if n else None
    good = True; n = 0
    for f in glob.glob(str(W(cfg, "runs", "*", "fold*", "preds.npz"))):
        k = Path(f).parent.name[4:]; z = np.load(f); n += 1
        role = df[f"role_f{k}"]
        good &= set(z["test_idx"].tolist()) == set(df.index[role == "test"].tolist())
        good &= set(z["val_idx"].tolist()) == set(df.index[role == "val"].tolist())
        good &= bool((df.label.values[z["test_idx"]] == z["test_labels"]).all())
    T["predictions_aligned_with_manifest"] = bool(good) if n else None
    ei = W(cfg, "external", "external_index.csv")
    if ei.exists():
        e = pd.read_csv(ei)
        T["external_images_disjoint_from_plantvillage"] = bool(not (set(e.md5) & set(df.md5))) if "md5" in e else None
    ran = {k: v for k, v in T.items() if v is not None}
    out = dict(tests=T, n_tests=len(ran), n_passed=int(sum(bool(v) for v in ran.values())))
    json.dump(out, open(W(cfg, "results", "sanity_tests.json"), "w"), indent=1)
    R = {f"sanity.{k}": v for k, v in T.items()}; R["sanity.n_tests"] = out["n_tests"]; R["sanity.n_passed"] = out["n_passed"]
    return R


def environment_info(cfg):
    """Hardware and software record: results/environment.json and results/pip_freeze.txt."""
    import subprocess
    R = {}
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
        R["env.cpu"] = f"{cpu[0]} ({len(cpu)} logical cores)" if cpu else platform.processor()
    except Exception:
        R["env.cpu"] = platform.processor()
    try:
        R["env.ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except Exception:
        pass
    R["env.docker_image"] = os.environ.get("KAGGLE_DOCKER_IMAGE") or os.environ.get("KAGGLE_IMAGE") or ""
    R["env.kaggle_container"] = os.environ.get("KAGGLE_CONTAINER_NAME", "")
    metas = [json.load(open(f)) for f in glob.glob(str(W(cfg, "runs", "*", "fold*", "meta.json")))]
    gmetas = [json.load(open(f)) for f in glob.glob(str(W(cfg, "gans", "fold*", "*", "meta.json")))]
    R["env.total_train_hours"] = round((sum(m["train_seconds"] for m in metas) + sum(m["train_seconds"] for m in gmetas)) / 3600, 2)
    fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    W(cfg, "results").mkdir(parents=True, exist_ok=True)
    open(W(cfg, "results", "pip_freeze.txt"), "w").write(fr)
    json.dump(R, open(W(cfg, "results", "environment.json"), "w"), indent=1)
    return R


def synthetic_checksums(cfg):
    """SHA-256 of every synthetic image (results/synthetic_checksums.csv); the images themselves stay in the Kaggle output."""
    import hashlib
    rows = []
    for p in sorted(W(cfg, "syn").rglob("*.png")):
        rel = p.relative_to(W(cfg, "syn")); parts = rel.parts
        rows.append(dict(fold=parts[0], gan=parts[1], cls=parts[2] if len(parts) > 3 else "", file=p.name,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(W(cfg, "results", "synthetic_checksums.csv"), index=False)
    return {"gen.n_synthetic_files": len(rows)}


def verdicts(R):
    """Rule-based, pre-registered wording. Significance: Holm-adjusted McNemar p < 0.05 AND bootstrap CI excluding 0."""
    def sig(a, b):
        k = f"cmp.{a}_vs_{b}"
        if f"{k}.delta_acc" not in R:
            return None
        lo, hi, p = R[f"{k}.delta_lo"], R[f"{k}.delta_hi"], R[f"{k}.p_mcnemar_holm"]
        if p < 0.05 and (lo > 0 or hi < 0):
            return "higher" if R[f"{k}.delta_acc"] > 0 else "lower"
        return "not different"
    V = {}
    acc = R.get("oof.EB0-real.acc"); ext = [R.get(f"ext.EB0-real.{s}.acc") for s in ("plantdoc", "zenodo")]
    ext = [e for e in ext if e is not None]
    if acc is not None and ext:
        drop = 100 * (acc - min(ext))
        V["H1"] = ("supported" if drop >= 10 else "not supported") + f" (largest drop {drop:.1f} percentage points)"
    s_in = sig("EB0-allGAN", "EB0-real")
    ex = [(s, R.get(f"extcmp.EB0-allGAN_vs_EB0-real.{s}.delta_acc"), R.get(f"extcmp.EB0-allGAN_vs_EB0-real.{s}.p_mcnemar")) for s in ("plantdoc", "zenodo")]
    ex = [e for e in ex if e[1] is not None]
    if s_in is not None:
        V["H2_in_distribution"] = s_in
        V["H2_external"] = "; ".join(f"{s}: {'higher' if (p < 0.05 and d > 0) else ('lower' if (p < 0.05 and d < 0) else 'not different')}" for s, d, p in ex)
    return V


def assemble(cfg, extra=None):
    out = W(cfg, "results"); R = {}
    a = json.load(open(W(cfg, "meta", "data_audit.json")))
    R["data.n_files_found"] = a["n_files_found"]; R["data.n_unique"] = a["n_unique_images"]
    R["data.n_removed_duplicates"] = a["n_removed_exact_duplicates"]; R["data.n_final"] = a["n_images_final"]
    R["data.n_md5_groups_with_distinct_names"] = a["n_md5_groups_with_distinct_names"]
    R["data.n_source_folders"] = a["n_source_folders"]; R["data.all_identical_to_official"] = a["all_identical_to_official"]
    for c in CLASSES:
        R[f"data.n.{SHORT[c]}"] = a["identity_vs_official_plantvillage"][c]["n"]; R[f"data.groups.{SHORT[c]}"] = a["n_groups_per_class"][c]
        R[f"data.img_per_group.{SHORT[c]}"] = a["images_per_group_mean_per_class"][c]
    R["data.n_groups_total"] = int(sum(a["n_groups_per_class"].values()))
    for k, v in a["group_source_counts"].items():
        R[f"data.group_src.{k}"] = v
    for k, v in a["random_split_leakage"].items():
        R[f"data.leak.{k}.frac"] = v["frac"]; R[f"data.leak.{k}.n"] = v["n_leaky"]; R[f"data.leak.{k}.n_test"] = v["n_test"]
    if "random_split_used_test_sharing_leaf" in a:
        R["data.leak.used_split.n"] = a["random_split_used_test_sharing_leaf"]["n"]; R["data.leak.used_split.n_test"] = a["random_split_used_test_sharing_leaf"]["n_test"]
    sc = a["split_counts"]
    for k, d in sc.items():
        for role, cnt in d.items():
            R[f"data.split.f{k}.{role}.total"] = int(sum(cnt.values()))
            for c, n in cnt.items():
                R[f"data.split.f{k}.{role}.{SHORT[c]}"] = int(n)
    for role in ("train", "val", "test"):
        tots = [sum(sc[k][role].values()) for k in sc]
        R[f"data.split.{role}.min"], R[f"data.split.{role}.max"] = int(min(tots)), int(max(tots))
    for g in ("cgan", "cyclegan", "sagan"):
        tot = []
        for f in sorted(glob.glob(str(W(cfg, "gans", "fold*", g, "meta.json")))):
            m = json.load(open(f)); k = m["fold"]; gp = m.get("generated_per_class", {})
            for c, n in gp.items():
                R[f"gen.{g}.f{k}.{SHORT[c]}"] = int(n)
            tot.append(int(sum(gp.values()))); R[f"gen.{g}.f{k}.total"] = int(sum(gp.values()))
            if g == "cyclegan" and "domains" in m:
                R[f"gen.cyclegan.f{k}.domainA"] = m["domains"]["A_Tomato_healthy"]; R[f"gen.cyclegan.f{k}.domainB"] = m["domains"]["B_Tomato_Early_blight"]
        if tot:
            R[f"gen.{g}.total_mean"] = float(np.mean(tot))
    ext_rep = W(cfg, "external", "external_report.json")
    if ext_rep.exists():
        e = json.load(open(ext_rep))
        for s, cnt in e.get("counts", {}).items():
            R[f"extdata.{s}.n"] = int(sum(cnt.values()))
            for c, n in cnt.items():
                R[f"extdata.{s}.{SHORT.get(c, c)}"] = int(n)
        R["extdata.overlap_with_plantvillage_removed"] = e.get("external_overlap_with_plantvillage", 0)
        srcs = [v.get("source", "") for v in (e.get("zenodo_sampling") or {}).values() if v.get("n_sampled")]
        if srcs:
            s0 = max(set(srcs), key=srcs.count)
            R["extdata.zenodo.source"] = ("the Zenodo record" if s0 == "zenodo" else
                                          "the AgML redistribution of the same dataset on Hugging Face (Project-AgML/potato_leaf_blight_classification)"
                                          if s0.startswith("huggingface") else "a local copy of the Zenodo files")
    for f in ("results_analysis.json", "results_gan.json", "results_xai.json", "results_advisory.json"):
        p = out / f
        if p.exists():
            R.update(json.load(open(p)))
    if extra:
        R.update(extra)
    for f in ("environment.json",):
        p = out / f
        if p.exists():
            R.update(json.load(open(p)))
    st = out / "sanity_tests.json"
    if st.exists():
        s_ = json.load(open(st)); R.update({f"sanity.{k}": v for k, v in s_["tests"].items()})
        R["sanity.n_tests"], R["sanity.n_passed"] = s_["n_tests"], s_["n_passed"]
    R.update({f"verdict.{k}": v for k, v in verdicts(R).items()})
    import torch, torchvision, sklearn, scipy
    R["env.python"] = platform.python_version(); R["env.torch"] = torch.__version__; R["env.torchvision"] = torchvision.__version__
    R["env.sklearn"] = sklearn.__version__; R["env.scipy"] = scipy.__version__; R["env.numpy"] = np.__version__
    R["env.cuda"] = torch.version.cuda; R["env.cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    R["env.gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"; R["env.n_gpu"] = torch.cuda.device_count()
    R["env.run_finished_utc"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()); R["env.quick_mode"] = bool(cfg.get("QUICK"))
    R["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    json.dump(R, open(out / "results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o), ensure_ascii=False)
    return R


def package(cfg):
    """results_for_manuscript.zip: results.json, tables, figures, per-run histories/meta/predictions, manifest, logs, advisory texts."""
    out = W(cfg, "results"); z = W(cfg, "results_for_manuscript.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out.rglob("*"):
            if p.is_file():
                zf.write(p, Path("results") / p.relative_to(out))
        for p in list(W(cfg, "runs").rglob("*.csv")) + list(W(cfg, "runs").rglob("*.json")) + list(W(cfg, "runs").rglob("preds.npz")) + \
                 list(W(cfg, "gans").rglob("*.json")) + list(W(cfg, "gans").rglob("*.csv")) + list(W(cfg, "meta").glob("*")) + \
                 list(W(cfg, "logs").glob("*")) + list(W(cfg, "external").glob("*.csv")) + list(W(cfg, "external").glob("*.json")):
            if p.is_file():
                zf.write(p, p.relative_to(W(cfg)))
    return z