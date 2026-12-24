"""bp_analysis: metrics, statistics, calibration, external evaluation, figures, tables and results.json."""
import os, re, json, math, glob, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from bp_core import CLASSES, SHORT, CONFIGS, W, load_manifest

warnings.filterwarnings("ignore")
C = len(CLASSES)
# reference palette (validated, light surface)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARCH_COLOR = {"resnet18": ORANGE, "efficientnet_b0": BLUE}
SET_COLOR = {"in-distribution": BLUE, "plantdoc": ORANGE, "zenodo": AQUA, "field": VIOLET}
SEQ_BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CROP = np.array([0, 0, 0, 1, 1, 1])


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seqblue", SEQ_BLUES)


# ============================================================== metric helpers
def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def onehot(y, k=C):
    o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1; return o

def per_class_auc(y, P):
    from sklearn.metrics import roc_auc_score, average_precision_score
    out = {}
    for k in range(C):
        pos = (y == k)
        if pos.sum() and (~pos).sum():
            out[k] = (roc_auc_score(pos, P[:, k]), average_precision_score(pos, P[:, k]))
    return out

def ece_mce(P, y, n_bins=15):
    conf = P.max(1); pred = P.argmax(1); acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0; mce = 0.0; rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            gap = abs(acc[m].mean() - conf[m].mean()); ece += m.mean() * gap; mce = max(mce, gap)
            rows.append((lo, hi, int(m.sum()), acc[m].mean(), conf[m].mean()))
    return ece, mce, rows

def metrics(y, logits=None, P=None, present_only=False):
    """Full metric set. y: int labels; logits or probabilities."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score
    if P is None:
        P = softmax(logits)
    pred = P.argmax(1)
    labels = sorted(set(y.tolist())) if present_only else list(range(C))
    m = dict(n=int(len(y)), acc=accuracy_score(y, pred))
    m["bal_acc"] = balanced_accuracy_score(y, pred) if len(set(y)) > 1 else float("nan")
    m["macro_f1"] = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
    m["mcc"] = matthews_corrcoef(y, pred) if len(set(y)) > 1 else float("nan")
    pc = per_class_auc(y, P)
    m["macro_auc"] = float(np.mean([v[0] for v in pc.values()])) if pc else float("nan")
    m["macro_pr_auc"] = float(np.mean([v[1] for v in pc.values()])) if pc else float("nan")
    try:
        m["micro_auc"] = roc_auc_score(onehot(y).ravel(), P.ravel())
        m["micro_pr_auc"] = average_precision_score(onehot(y).ravel(), P.ravel())
    except Exception:
        m["micro_auc"] = m["micro_pr_auc"] = float("nan")
    e, mc, _ = ece_mce(P, y); m["ece"], m["mce"] = e, mc
    m["brier"] = float(np.mean(((P - onehot(y)) ** 2).sum(1)))
    m["nll"] = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))
    m["crop_acc"] = float(np.mean(CROP[pred] == CROP[y]))
    return m

def per_class_table(y, P):
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    pred = P.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=range(C), zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(C)); pc = per_class_auc(y, P); rows = []
    for k, c in enumerate(CLASSES):
        tn = cm.sum() - cm[k, :].sum() - cm[:, k].sum() + cm[k, k]; fp = cm[:, k].sum() - cm[k, k]
        rows.append(dict(cls=c, precision=pr[k], recall=rc[k], specificity=tn / (tn + fp) if (tn + fp) else float("nan"),
                         f1=f1[k], auc=pc.get(k, (np.nan, np.nan))[0], pr_auc=pc.get(k, (np.nan, np.nan))[1], support=int(sup[k])))
    return pd.DataFrame(rows)


# ============================================================== statistics
def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)

def t_ci(x, alpha=0.05):
    from scipy.stats import t
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    h = t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)

def cluster_bootstrap(fn, groups, B=1000, seed=0):
    """Percentile CI of fn(index_array) resampling whole clusters (leaf groups)."""
    rng = np.random.RandomState(seed)
    g = pd.Series(groups); codes, uniq = pd.factorize(g)
    members = [np.where(codes == i)[0] for i in range(len(uniq))]
    vals = []
    for _ in range(B):
        pick = rng.randint(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        try:
            vals.append(fn(idx))
        except Exception:
            pass
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (float("nan"),) * 2

def mcnemar_exact(correct_a, correct_b):
    from scipy.stats import binomtest
    b = int(np.sum(correct_a & ~correct_b)); c = int(np.sum(~correct_a & correct_b))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) else 1.0
    return b, c, float(p)

def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0) or len(d) < 2:
        return 1.0
    try:
        return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="exact").pvalue)
    except TypeError:
        return float(wilcoxon(a, b).pvalue)

def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj

def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out

def delong_paired(y_bin, s1, s2):
    """Fast DeLong test (Sun & Xu, 2014) for two correlated ROC AUCs. Returns auc1, auc2, p."""
    from scipy.stats import norm
    y_bin = np.asarray(y_bin).astype(bool); pos, neg = np.where(y_bin)[0], np.where(~y_bin)[0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    aucs, V10, V01 = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        aucs.append(auc); V10.append((tz[:m] - tx) / n); V01.append(1.0 - (tz[m:] - ty) / m)
    S10, S01 = np.cov(np.vstack(V10)), np.cov(np.vstack(V01)); S = S10 / m + S01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 1.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * norm.sf(abs(z)))

def friedman_nemenyi(score_table):
    """score_table: rows = folds (blocks), columns = configs. Returns chi2, p, mean ranks, Nemenyi CD (alpha=.05)."""
    from scipy.stats import friedmanchisquare, rankdata, studentized_range
    X = score_table.values; n, k = X.shape
    if n < 2 or k < 3:
        return dict(chi2=float("nan"), p=float("nan"), ranks={}, cd=float("nan"), n=n, k=k)
    stat, p = friedmanchisquare(*[X[:, j] for j in range(k)])
    R = np.vstack([rankdata(-row) for row in X]).mean(0)   # rank 1 = best
    q = studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2)
    cd = q * math.sqrt(k * (k + 1) / (6.0 * n))
    return dict(chi2=float(stat), p=float(p), ranks=dict(zip(score_table.columns, R.round(3))), cd=float(cd), n=n, k=k)

def fit_temperature(logits, y):
    from scipy.optimize import minimize_scalar
    if len(y) == 0:
        return 1.0
    def nll(lt):
        P = softmax(logits, math.exp(lt)); return -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)))
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(math.exp(r.x))


# ============================================================== loading runs
def load_runs(cfg):
    df = load_manifest(cfg); K = int(cfg.get("N_FOLDS", 5)); runs = {}
    ext_index = W(cfg, "external", "external_index.csv")
    ext = pd.read_csv(ext_index) if ext_index.exists() else None
    for c in CONFIGS:
        for k in range(K):
            d = W(cfg, "runs", c, f"fold{k}")
            if (d / "preds.npz").exists():
                z = dict(np.load(d / "preds.npz", allow_pickle=True))
                z["meta"] = json.load(open(d / "meta.json")); z["hist"] = pd.read_csv(d / "history.csv")
                z["T"] = fit_temperature(z["val_logits"], z["val_labels"].astype(int))
                runs[(c, k)] = z
    return df, ext, runs

def oof(df, runs, config, K):
    L = np.full((len(df), C), np.nan); T = np.full(len(df), np.nan)
    for k in range(K):
        if (config, k) in runs:
            r = runs[(config, k)]; L[r["test_idx"]] = r["test_logits"]; T[r["test_idx"]] = r["T"]
    ok = ~np.isnan(L).any(1)
    return L, T, ok


# ============================================================== main analysis
def analyse(cfg):
    style()
    import matplotlib.pyplot as plt
    out = W(cfg, "results"); figs = out / "figures"; tabs = out / "tables"
    for p in (out, figs, tabs):
        p.mkdir(parents=True, exist_ok=True)
    df, ext, runs = load_runs(cfg); K = int(cfg.get("N_FOLDS", 5)); B = int(cfg.get("BOOTSTRAP", 1000))
    y_all = df.label.values; groups = df.group.values
    R = {}  # flat results
    configs = [c for c in CONFIGS if any((c, k) in runs for k in range(K))]
    R["n_configs_completed"] = len(configs); R["n_runs_completed"] = len(runs)

    # ---------- repeated (per-fold) metrics
    rows = []
    for c in configs:
        for k in range(K):
            if (c, k) in runs:
                r = runs[(c, k)]; m = metrics(r["test_labels"].astype(int), r["test_logits"])
                rows.append(dict(config=c, fold=k, **m, T=r["T"], best_epoch=r["meta"]["best_epoch"],
                                 train_min=r["meta"]["train_seconds"] / 60, peak_mem_mb=r["meta"].get("peak_gpu_mem_mb")))
    perfold = pd.DataFrame(rows); perfold.to_csv(tabs / "per_fold_metrics.csv", index=False)
    keym = ["acc", "bal_acc", "macro_f1", "mcc", "macro_auc", "macro_pr_auc", "ece", "brier"]
    rep = []
    for c in configs:
        d = perfold[perfold.config == c]; row = dict(config=c, n_folds=len(d))
        for m in keym:
            v = d[m].values; lo, hi = t_ci(v)
            row[f"{m}_mean"], row[f"{m}_sd"], row[f"{m}_lo"], row[f"{m}_hi"] = v.mean(), v.std(ddof=1) if len(v) > 1 else 0, lo, hi
            row[f"{m}_cv"] = 100 * v.std(ddof=1) / v.mean() if len(v) > 1 and v.mean() else float("nan")
            for s in ("mean", "sd", "lo", "hi", "cv"):
                R[f"rep.{c}.{m}.{s}"] = row[f"{m}_{s}"]
        rep.append(row)
    rep = pd.DataFrame(rep); rep.to_csv(tabs / "table_repeated_runs.csv", index=False)

    # ---------- pooled out-of-fold metrics with leaf-cluster bootstrap CIs
    pooled = []; OOF = {}
    for c in configs:
        L, Tm, ok = oof(df, runs, c, K); y = y_all[ok]; P = softmax(L[ok]); OOF[c] = (L, Tm, ok)
        m = metrics(y, P=P); g = groups[ok]
        for key in ("acc", "bal_acc", "macro_f1", "mcc"):
            fn = {"acc": lambda i: np.mean(P[i].argmax(1) == y[i]),
                  "bal_acc": lambda i: __import__("sklearn.metrics", fromlist=["x"]).balanced_accuracy_score(y[i], P[i].argmax(1)),
                  "macro_f1": lambda i: __import__("sklearn.metrics", fromlist=["x"]).f1_score(y[i], P[i].argmax(1), average="macro", labels=range(C), zero_division=0),
                  "mcc": lambda i: __import__("sklearn.metrics", fromlist=["x"]).matthews_corrcoef(y[i], P[i].argmax(1))}[key]
            m[f"{key}_lo"], m[f"{key}_hi"] = cluster_bootstrap(fn, g, B=B, seed=1)
        # temperature-scaled calibration
        Ps = softmax(L[ok] / Tm[ok][:, None]); e2, mc2, _ = ece_mce(Ps, y)
        m["ece_ts"], m["mce_ts"] = e2, mc2
        m["brier_ts"] = float(np.mean(((Ps - onehot(y)) ** 2).sum(1)))
        m["n_errors"] = int((P.argmax(1) != y).sum())
        pooled.append(dict(config=c, **m))
        for kk, v in m.items():
            R[f"oof.{c}.{kk}"] = v
        pct = per_class_table(y, P); pct.insert(0, "config", c); pct.to_csv(tabs / f"per_class_{c}.csv", index=False)
        for r_ in pct.itertuples():
            for f in ("precision", "recall", "specificity", "f1", "auc", "support"):
                R[f"pc.{c}.{SHORT[r_.cls]}.{f}"] = getattr(r_, f)
    pooled = pd.DataFrame(pooled); pooled.to_csv(tabs / "table_pooled_oof.csv", index=False)

    # ---------- planned comparisons
    plan = [("EB0-allGAN", "EB0-real", "H2: all GANs vs real (EfficientNet-B0)"),
            ("R18-allGAN", "R18-real", "H2: all GANs vs real (ResNet-18)"),
            ("EB0-real", "R18-real", "Backbone (real data)"),
            ("EB0-allGAN", "R18-allGAN", "Backbone (GAN-augmented)"),
            ("EB0-weighted", "EB0-real", "Class-weighted loss vs plain loss"),
            ("EB0-allGAN", "EB0-weighted", "GAN balancing vs loss re-weighting"),
            ("EB0-cGAN", "EB0-real", "cGAN only vs real"),
            ("EB0-CycleGAN", "EB0-real", "CycleGAN only vs real"),
            ("EB0-SAGAN", "EB0-real", "SAGAN only vs real")]
    comp = []; delong_rows = []
    for a, b, label in plan:
        if a not in OOF or b not in OOF:
            continue
        La, _, oka = OOF[a]; Lb, _, okb = OOF[b]; ok = oka & okb; y = y_all[ok]
        Pa, Pb = softmax(La[ok]), softmax(Lb[ok]); ca, cb = Pa.argmax(1) == y, Pb.argmax(1) == y
        nb, nc, p_mc = mcnemar_exact(ca, cb)
        d_ci = cluster_bootstrap(lambda i: ca[i].mean() - cb[i].mean(), groups[ok], B=B, seed=2)
        fa = perfold[perfold.config == a].sort_values("fold"); fb = perfold[perfold.config == b].sort_values("fold")
        common = sorted(set(fa.fold) & set(fb.fold)); fa = fa[fa.fold.isin(common)]; fb = fb[fb.fold.isin(common)]
        p_w_acc = wilcoxon_p(fa.acc.values, fb.acc.values); p_w_f1 = wilcoxon_p(fa.macro_f1.values, fb.macro_f1.values)
        dl = [delong_paired(y == k, Pa[:, k], Pb[:, k]) for k in range(C)]
        dl_p = [x[2] for x in dl if np.isfinite(x[2])]
        dl_holm = holm(dl_p) if dl_p else []
        it = iter(dl_holm)
        for k, (u1, u2, pk) in enumerate(dl):
            ph = next(it) if np.isfinite(pk) else float("nan")
            delong_rows.append(dict(comparison=label, a=a, b=b, cls=CLASSES[k], auc_a=u1, auc_b=u2, p=pk, p_holm=ph))
            for f_, v_ in (("auc_a", u1), ("auc_b", u2), ("p", pk), ("p_holm", ph)):
                R[f"cmp.{a}_vs_{b}.delong.{SHORT[CLASSES[k]]}.{f_}"] = v_
        comp.append(dict(comparison=label, a=a, b=b, n=int(ok.sum()), acc_a=ca.mean(), acc_b=cb.mean(), delta_acc=ca.mean() - cb.mean(),
                         delta_lo=d_ci[0], delta_hi=d_ci[1], a_only_correct=nb, b_only_correct=nc, p_mcnemar=p_mc,
                         p_wilcoxon_acc=p_w_acc, p_wilcoxon_f1=p_w_f1,
                         delong_min_p=min(dl_p) if dl_p else float("nan"),
                         delong_classes_sig_holm=int(np.sum(np.asarray(dl_holm) < 0.05)) if len(dl_holm) else 0))
    comp = pd.DataFrame(comp)
    if len(comp):
        comp["p_mcnemar_holm"] = holm(comp.p_mcnemar.values)
        for r_ in comp.itertuples():
            key = f"cmp.{r_.a}_vs_{r_.b}"
            for f in ("delta_acc", "delta_lo", "delta_hi", "a_only_correct", "b_only_correct", "p_mcnemar", "p_mcnemar_holm",
                      "p_wilcoxon_acc", "p_wilcoxon_f1", "delong_min_p", "delong_classes_sig_holm"):
                R[f"{key}.{f}"] = getattr(r_, f)
    comp.to_csv(tabs / "table_comparisons.csv", index=False)
    pd.DataFrame(delong_rows).to_csv(tabs / "table_delong_per_class.csv", index=False)

    # ---------- Friedman / Nemenyi over folds
    for metric in ("acc", "macro_f1"):
        st = perfold.pivot(index="fold", columns="config", values=metric).dropna()
        fr = friedman_nemenyi(st)
        R[f"friedman.{metric}.chi2"], R[f"friedman.{metric}.p"], R[f"friedman.{metric}.cd"] = fr["chi2"], fr["p"], fr["cd"]
        for c, rk in fr["ranks"].items():
            R[f"friedman.{metric}.rank.{c}"] = rk
        json.dump(fr, open(tabs / f"friedman_{metric}.json", "w"), indent=1, default=float)

    # ---------- external sets
    ext_rows, ext_preds = [], {}
    if ext is not None:
        for c in configs:
            fold_logits = [runs[(c, k)]["ext_logits"] for k in range(K) if (c, k) in runs and "ext_logits" in runs[(c, k)]]
            if not fold_logits:
                continue
            Pens = np.mean([softmax(l) for l in fold_logits], 0); ext_preds[c] = (Pens, fold_logits)
            for s, d in ext.groupby("set"):
                idx = d.index.values; lab = d.label.values; known = lab >= 0
                if known.sum() == 0:
                    continue
                y = lab[known]; P = Pens[idx][known]
                m = metrics(y, P=P, present_only=True)
                k_ok = int((P.argmax(1) == y).sum()); m["acc_lo"], m["acc_hi"] = clopper_pearson(k_ok, len(y)); m["n_correct"] = k_ok
                if s == "zenodo":   # potato-restricted 3-way accuracy
                    m["potato3_acc"] = float(np.mean(P[:, :3].argmax(1) == y))
                fm = [metrics(y, logits=l[idx][known], present_only=True) for l in fold_logits]
                m["acc_fold_mean"] = float(np.mean([f["acc"] for f in fm])); m["acc_fold_sd"] = float(np.std([f["acc"] for f in fm], ddof=1)) if len(fm) > 1 else 0.0
                m["macro_f1_fold_mean"] = float(np.mean([f["macro_f1"] for f in fm]))
                recalls = {SHORT[CLASSES[k]]: float(np.mean(P[y == k].argmax(1) == k)) for k in sorted(set(y))}
                ext_rows.append(dict(config=c, set=s, **m, **{f"recall_{k}": v for k, v in recalls.items()}))
                for kk, v in m.items():
                    R[f"ext.{c}.{s}.{kk}"] = v
                for kk, v in recalls.items():
                    R[f"ext.{c}.{s}.recall.{kk}"] = v
        # paired external comparisons
        for a, b, label in plan[:6]:
            if a in ext_preds and b in ext_preds:
                for s, d in ext.groupby("set"):
                    idx = d.index.values; lab = d.label.values; known = lab >= 0
                    if known.sum() < 2:
                        continue
                    y = lab[known]; ca = ext_preds[a][0][idx][known].argmax(1) == y; cb = ext_preds[b][0][idx][known].argmax(1) == y
                    nb, nc, p = mcnemar_exact(ca, cb)
                    fa = [np.mean(l[idx][known].argmax(1) == y) for l in ext_preds[a][1]]
                    fb = [np.mean(l[idx][known].argmax(1) == y) for l in ext_preds[b][1]]
                    n_ = min(len(fa), len(fb))
                    R[f"extcmp.{a}_vs_{b}.{s}.delta_acc"] = float(ca.mean() - cb.mean())
                    R[f"extcmp.{a}_vs_{b}.{s}.p_mcnemar"] = p
                    R[f"extcmp.{a}_vs_{b}.{s}.p_wilcoxon"] = wilcoxon_p(fa[:n_], fb[:n_])
        # own field photos: per-image predictions
        fld = ext[ext.set == "field"]
        if len(fld):
            rows_f = []
            for i in fld.index:
                row = dict(file=os.path.basename(fld.path[i]), true=fld.cls[i])
                for c in ("EB0-real", "EB0-allGAN", "R18-real"):
                    if c in ext_preds:
                        p = ext_preds[c][0][i]; row[f"{c}_pred"] = CLASSES[int(p.argmax())]; row[f"{c}_conf"] = float(p.max())
                rows_f.append(row)
            pd.DataFrame(rows_f).to_csv(tabs / "field_photos_predictions.csv", index=False)
    ext_tbl = pd.DataFrame(ext_rows); ext_tbl.to_csv(tabs / "table_external.csv", index=False)

    # ---------- confidence gate (threshold from validation only) and OOD separability
    gate_rows = []
    from sklearn.metrics import roc_auc_score
    q = float(cfg.get("GATE_QUANTILE", 0.01))
    for c in configs:
        vconf = []
        for k in range(K):
            if (c, k) in runs:
                r = runs[(c, k)]; Pv = softmax(r["val_logits"]); ok = Pv.argmax(1) == r["val_labels"].astype(int)
                vconf += list(Pv.max(1)[ok])
        if not vconf:
            continue
        tau = float(np.quantile(vconf, q)); R[f"gate.{c}.tau"] = tau
        L, _, ok = OOF[c]; P = softmax(L[ok]); y = y_all[ok]; conf = P.max(1); acc_ = P.argmax(1) == y; acc_mask = conf >= tau
        row = dict(config=c, set="in-distribution", tau=tau, n=int(ok.sum()), flagged=float(np.mean(~acc_mask)),
                   acc_all=float(acc_.mean()), acc_accepted=float(acc_[acc_mask].mean()) if acc_mask.any() else float("nan"),
                   conf_median=float(np.median(conf)), wrong_but_confident=float(np.mean(~acc_ & acc_mask)), auroc_id_vs_set=float("nan"))
        gate_rows.append(row)
        if c in ext_preds:
            for s, d in ext.groupby("set"):
                idx = d.index.values; lab = d.label.values; known = lab >= 0
                Pe = ext_preds[c][0][idx]; ce = Pe.max(1); am = ce >= tau
                ye = lab; corr = (Pe.argmax(1) == ye) & known
                try:
                    au = roc_auc_score(np.r_[np.ones(len(conf)), np.zeros(len(ce))], np.r_[conf, ce])
                except Exception:
                    au = float("nan")
                gate_rows.append(dict(config=c, set=s, tau=tau, n=int(len(idx)), flagged=float(np.mean(~am)),
                                      acc_all=float(corr[known].mean()) if known.any() else float("nan"),
                                      acc_accepted=float(corr[am & known].mean()) if (am & known).any() else float("nan"),
                                      conf_median=float(np.median(ce)),
                                      wrong_but_confident=float(np.mean((~corr & am)[known])) if known.any() else float("nan"),
                                      auroc_id_vs_set=float(au)))
    gate = pd.DataFrame(gate_rows); gate.to_csv(tabs / "table_confidence_gate.csv", index=False)
    for r_ in gate.itertuples():
        for f in ("flagged", "acc_all", "acc_accepted", "conf_median", "wrong_but_confident", "auroc_id_vs_set"):
            R[f"gate.{r_.config}.{r_.set}.{f}"] = getattr(r_, f)

    # ---------- audit: original image-level random split vs leaf-grouped cross-validation
    for c in ("R18-real", "EB0-real"):
        d = W(cfg, "runs", c, "foldR")
        if (d / "preds.npz").exists() and c in OOF:
            z = np.load(d / "preds.npz", allow_pickle=True); y = z["test_labels"].astype(int); P = softmax(z["test_logits"])
            k_ok = int((P.argmax(1) == y).sum()); lo, hi = clopper_pearson(k_ok, len(y))
            R[f"randsplit.{c}.acc"], R[f"randsplit.{c}.acc_lo"], R[f"randsplit.{c}.acc_hi"] = k_ok / len(y), lo, hi
            R[f"randsplit.{c}.n_test"] = int(len(y)); R[f"randsplit.{c}.n_errors"] = int(len(y) - k_ok)
            m = metrics(y, P=P); R[f"randsplit.{c}.macro_f1"] = m["macro_f1"]
            R[f"randsplit.{c}.minus_grouped_acc"] = k_ok / len(y) - R[f"oof.{c}.acc"]
            R[f"randsplit.{c}.error_rate_ratio_grouped_over_random"] = (1 - R[f"oof.{c}.acc"]) / max(1 - k_ok / len(y), 1e-9)
            if "ext_logits" in z and ext is not None:
                for s, dd in ext.groupby("set"):
                    kn = dd.label.values >= 0
                    if kn.any():
                        R[f"randsplit.{c}.ext.{s}.acc"] = float(np.mean(softmax(z["ext_logits"][dd.index.values][kn]).argmax(1) == dd.label.values[kn]))

    # ---------- figures
    fig_learning_curves(runs, figs); fig_ablation(perfold, figs, configs)
    fig_confusions(df, OOF, ext, ext_preds, figs); fig_roc(df, OOF, ext, ext_preds, figs)
    fig_reliability(df, OOF, ext, ext_preds, figs); fig_gate(df, OOF, ext, ext_preds, R, figs)
    fig_fault_injection(df, runs, figs, R)
    json.dump(R, open(out / "results_analysis.json", "w"), indent=1, default=float)
    return R


# ============================================================== figures
_DISPLAY = [(re.compile(r"\bcGAN\b"), "cDCGAN"), (re.compile(r"\bcgan\b"), "cDCGAN"),
            (re.compile(r"\bsagan\b"), "SAGAN"), (re.compile(r"\bcyclegan\b"), "CycleGAN"),
            (re.compile(r"\bzenodo\b"), "Irish Potato field"), (re.compile(r"\bZenodo\b"), "Irish Potato"),
            (re.compile(r"\bplantdoc\b"), "PlantDoc")]


def display_name(t):
    """Paper terminology for figure text: cDCGAN, CycleGAN, SAGAN (internal keys keep cgan/cyclegan/sagan)."""
    for rx, new in _DISPLAY:
        t = rx.sub(new, t)
    return t


def _save(fig, path):
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter
    for a_ in fig.axes:
        for axis in (a_.xaxis, a_.yaxis):
            f_ = axis.get_major_formatter()
            if isinstance(f_, FixedFormatter):
                f_.seq = [display_name(str(x)) for x in f_.seq]
    for t in fig.findobj(Text):
        s_ = t.get_text()
        if s_:
            t.set_text(display_name(s_))
    fig.savefig(path); fig.savefig(str(path).replace(".png", ".pdf"))
    import matplotlib.pyplot as plt
    plt.close(fig)

def fig_learning_curves(runs, figs):
    import matplotlib.pyplot as plt
    sel = [c for c in ("R18-real", "EB0-real", "EB0-allGAN") if (c, 0) in runs]
    if not sel:
        return
    fig, ax = plt.subplots(2, len(sel), figsize=(2.4 * len(sel) + 0.6, 3.6), squeeze=False)
    for j, c in enumerate(sel):
        h = runs[(c, 0)]["hist"]
        ax[0, j].plot(h.epoch, h.train_loss, color=ORANGE, lw=1.6, label="train")
        ax[0, j].plot(h.epoch, h.val_loss, color=BLUE, lw=1.6, label="validation")
        ax[1, j].plot(h.epoch, 100 * h.train_acc, color=ORANGE, lw=1.6)
        ax[1, j].plot(h.epoch, 100 * h.val_acc, color=BLUE, lw=1.6)
        be = runs[(c, 0)]["meta"]["best_epoch"]
        for a in ax[:, j]:
            a.axvline(be, color=INK2, lw=0.8, ls=":")
        ax[0, j].set_title(c); ax[1, j].set_xlabel("epoch")
    ax[0, 0].set_ylabel("loss"); ax[1, 0].set_ylabel("accuracy (%)"); ax[0, 0].legend(frameon=False)
    fig.suptitle("Learning curves, fold 1 (dotted line: selected epoch)", fontsize=9)
    fig.tight_layout(); _save(fig, figs / "fig_learning_curves.png")

def fig_ablation(perfold, figs, configs):
    import matplotlib.pyplot as plt
    if perfold.empty:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 0.32 * len(configs) + 1.0), sharey=True)
    for j, (m, lab) in enumerate((("acc", "accuracy (%)"), ("macro_f1", "macro-F1 (%)"))):
        xmin = 100.0
        for i, c in enumerate(configs):
            d = perfold[perfold.config == c][m].values * 100; col = ARCH_COLOR[CONFIGS[c]["arch"]]
            ax[j].scatter(d, np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), s=14, color=col, alpha=0.55, lw=0)
            lo, hi = t_ci(d); lo, hi = max(lo, 0.0), min(hi, 100.0); xmin = min(xmin, lo, d.min())
            ax[j].plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round"); ax[j].scatter([d.mean()], [i], s=36, color=col, edgecolor="white", lw=1, zorder=3)
        ax[j].set_xlabel(lab); ax[j].grid(axis="y", visible=False); ax[j].set_xlim(max(0.0, xmin - 3), 100.5)
    ax[0].set_yticks(range(len(configs))); ax[0].set_yticklabels([display_name(c) for c in configs]); ax[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", color=ORANGE, lw=0), Line2D([], [], marker="o", color=BLUE, lw=0)],
               ["ResNet-18", "EfficientNet-B0"], frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Leaf-grouped 5-fold results: folds (dots), mean and 95% CI", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); _save(fig, figs / "fig_ablation.png")

def _cm(ax, y, pred, title, labels_present=None):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=range(C)); rows = labels_present if labels_present is not None else range(C)
    cmr = cm[list(rows)]; norm = cmr / np.maximum(cmr.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap=seq_cmap(), vmin=0, vmax=1, aspect="auto")
    for i in range(cmr.shape[0]):
        for j in range(C):
            if cmr[i, j]:
                ax.text(j, i, f"{cmr[i, j]}", ha="center", va="center", fontsize=6.5, color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(C)); ax.set_xticklabels([SHORT[c] for c in CLASSES], rotation=0)
    ax.set_yticks(range(len(list(rows)))); ax.set_yticklabels([SHORT[CLASSES[r]] for r in rows])
    ax.set_xlabel("predicted"); ax.set_title(title, fontsize=8); ax.grid(False)

def fig_confusions(df, OOF, ext, ext_preds, figs):
    """Row 1: pooled out-of-fold predictions; row 2: external sets."""
    import matplotlib.pyplot as plt
    top, bottom = [], []
    for c in ("R18-real", "EB0-real", "EB0-allGAN"):
        if c in OOF:
            L, _, ok = OOF[c]; top.append((df.label.values[ok], softmax(L[ok]).argmax(1), f"{c} · in-distribution", None))
    if ext is not None:
        for c in ("EB0-real", "EB0-allGAN"):
            if c in ext_preds:
                for s in ("plantdoc", "zenodo", "field"):
                    d = ext[(ext.set == s) & (ext.label >= 0)]
                    if len(d) and (s != "field" or len(bottom) < 4):
                        P = ext_preds[c][0][d.index.values]
                        bottom.append((d.label.values, P.argmax(1), f"{c} · {s}", sorted(set(d.label))))
    bottom = bottom[:4]
    if not top and not bottom:
        return
    cols = max(len(top), len(bottom), 1); rows = (1 if top else 0) + (1 if bottom else 0)
    fig, ax = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.35 * rows), squeeze=False)
    for r, panels in enumerate([p for p in (top, bottom) if p]):
        for j in range(cols):
            if j < len(panels):
                y, p, t, pres = panels[j]; _cm(ax[r, j], y, p, t, pres)
            else:
                ax[r, j].axis("off")
        ax[r, 0].set_ylabel("true")
    fig.tight_layout(); _save(fig, figs / "fig_confusion_matrices.png")

def fig_roc(df, OOF, ext, ext_preds, figs):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    c = "EB0-real"
    if c not in OOF:
        return
    L, _, ok = OOF[c]; y = df.label.values[ok]; P = softmax(L[ok])
    sets = [("in-distribution (OOF)", y, P)]
    if ext is not None and c in ext_preds:
        d = ext[ext.label >= 0]
        if len(d):
            sets.append(("external (PlantDoc + Zenodo + field)", d.label.values, ext_preds[c][0][d.index.values]))
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    fig, ax = plt.subplots(2, len(sets), figsize=(3.3 * len(sets), 5.6), squeeze=False)
    for j, (name, yy, PP) in enumerate(sets):
        for k in range(C):
            pos = yy == k
            if pos.sum() and (~pos).sum():
                f, t, _ = roc_curve(pos, PP[:, k]); pr, rc, _ = precision_recall_curve(pos, PP[:, k])
                ax[0, j].plot(f, t, color=cols[k], lw=1.6, label=SHORT[CLASSES[k]]); ax[1, j].plot(rc, pr, color=cols[k], lw=1.6)
        ax[0, j].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":"); ax[0, j].set_title(f"{c} · {name}")
        ax[0, j].set_xlabel("false-positive rate"); ax[0, j].set_ylabel("true-positive rate")
        ax[1, j].set_xlabel("recall"); ax[1, j].set_ylabel("precision")
    ax[0, 0].legend(frameon=False, loc="lower right"); fig.tight_layout(); _save(fig, figs / "fig_roc_pr.png")

def fig_reliability(df, OOF, ext, ext_preds, figs):
    import matplotlib.pyplot as plt
    sel = [c for c in ("R18-real", "EB0-real") if c in OOF]
    if not sel:
        return
    fig, ax = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.0), squeeze=False)
    for j, c in enumerate(sel):
        L, _, ok = OOF[c]; series = [("in-distribution", df.label.values[ok], softmax(L[ok]))]
        if ext is not None and c in ext_preds:
            for s in ("plantdoc", "zenodo"):
                d = ext[(ext.set == s) & (ext.label >= 0)]
                if len(d):
                    series.append((s, d.label.values, ext_preds[c][0][d.index.values]))
        for name, y, P in series:
            e, _, rows = ece_mce(P, y, 15)
            xs = [r[4] for r in rows]; ys = [r[3] for r in rows]
            ax[0, j].plot(xs, ys, marker="o", ms=4, lw=1.6, color=SET_COLOR[name], label=f"{name} (ECE {e:.3f})")
        ax[0, j].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":"); ax[0, j].set_xlim(0, 1); ax[0, j].set_ylim(0, 1)
        ax[0, j].set_xlabel("mean confidence"); ax[0, j].set_ylabel("accuracy"); ax[0, j].set_title(c); ax[0, j].legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout(); _save(fig, figs / "fig_reliability.png")

def fig_gate(df, OOF, ext, ext_preds, R, figs):
    import matplotlib.pyplot as plt
    c = "EB0-real"
    if c not in OOF or f"gate.{c}.tau" not in R:
        return
    L, _, ok = OOF[c]; conf = {"in-distribution": softmax(L[ok]).max(1)}
    corr = {"in-distribution": softmax(L[ok]).argmax(1) == df.label.values[ok]}
    if ext is not None and c in ext_preds:
        for s in ("plantdoc", "zenodo"):
            d = ext[(ext.set == s) & (ext.label >= 0)]
            if len(d):
                P = ext_preds[c][0][d.index.values]; conf[s] = P.max(1); corr[s] = P.argmax(1) == d.label.values
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    bins = np.linspace(0, 1, 26)
    for s, v in conf.items():
        ax[0].hist(v, bins=bins, histtype="step", lw=1.6, color=SET_COLOR[s], density=True, label=s)
    ax[0].axvline(R[f"gate.{c}.tau"], color=INK, lw=1, ls="--"); ax[0].set_xlabel("max softmax confidence"); ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, loc="upper left"); ax[0].set_title(f"{c}: confidence (dashed: gate)")
    for s, v in conf.items():
        o = np.argsort(-v); cc = corr[s][o]; cov = np.arange(1, len(cc) + 1) / len(cc); acc = np.cumsum(cc) / np.arange(1, len(cc) + 1)
        ax[1].plot(cov, acc, lw=1.6, color=SET_COLOR[s], label=s)
    ax[1].set_xlabel("coverage (most confident first)"); ax[1].set_ylabel("accuracy of accepted"); ax[1].set_ylim(0, 1.02)
    ax[1].set_title("Risk-coverage"); fig.tight_layout(); _save(fig, figs / "fig_confidence_gate.png")

def fig_fault_injection(df, runs, figs, R):
    """Mechanism of the original evaluation fault: decode correct logits with a class list that lost one entry."""
    import matplotlib.pyplot as plt
    key = ("EB0-real", 0) if ("EB0-real", 0) in runs else (next(iter(runs)) if runs else None)
    if key is None:
        return
    r = runs[key]; y = r["test_labels"].astype(int); pred = r["test_logits"].argmax(1)
    shifted = np.array([[0, 1, 3, 4, 5, 5][p] for p in pred])   # a decoder built from a listing that lacks 'Potato_healthy'
    R["fault.correct_acc"] = float(np.mean(pred == y)); R["fault.shifted_acc"] = float(np.mean(shifted == y))
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.4))
    _cm(ax[0], y, pred, f"correct decoding (acc {100 * np.mean(pred == y):.1f}%)")
    _cm(ax[1], y, shifted, f"shifted class list (acc {100 * np.mean(shifted == y):.1f}%)")
    ax[0].set_ylabel("true"); fig.tight_layout(); _save(fig, figs / "fig_fault_injection.png")
