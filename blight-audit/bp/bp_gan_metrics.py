"""bp_gan_metrics: FID, KID, precision/recall, intra-class diversity (mode-collapse check), t-SNE and sample figures."""
import json, math, glob, random
from pathlib import Path
import numpy as np
import pandas as pd
from bp_core import CLASSES, SHORT, W, load_manifest, gan_modules, device, denorm, CLASS_TO_IDX, GANS

def inception():
    import torch
    from pytorch_fid.inception import InceptionV3
    m = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device()).eval()
    return m

def feats(model, images, bs=64):
    """images: list of paths or uint8 arrays; real images are first reduced to 64x64 so that real and synthetic
    are compared at the generation resolution (pytorch-fid then resizes to 299)."""
    import torch
    from PIL import Image
    out = []
    for i in range(0, len(images), bs):
        batch = []
        for im in images[i:i + bs]:
            im = Image.open(im).convert("RGB") if isinstance(im, (str, Path)) else Image.fromarray(im)
            batch.append(np.asarray(im.resize((64, 64), Image.BICUBIC), dtype=np.float32) / 255.0)
        x = torch.tensor(np.stack(batch)).permute(0, 3, 1, 2).to(device())
        with torch.no_grad():
            out.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2048))

def fid(a, b):
    """Frechet distance between Gaussian fits. Uses the identity Tr((S1 S2)^1/2) = sum of singular values of
    A B^T / sqrt((n-1)(m-1)) for centred feature matrices A, B (exact; avoids a 2048x2048 matrix square root)."""
    mu1, mu2 = a.mean(0), b.mean(0); A = a - mu1; Bc = b - mu2; n, m = len(a), len(b)
    tr1 = float((A ** 2).sum() / (n - 1)); tr2 = float((Bc ** 2).sum() / (m - 1))
    sv = np.linalg.svd((A @ Bc.T) / math.sqrt((n - 1) * (m - 1)), compute_uv=False)
    return float(((mu1 - mu2) ** 2).sum() + tr1 + tr2 - 2.0 * sv.sum())

def kid(a, b, n_sub=50, sub=100, seed=0):
    """Unbiased MMD^2 with the cubic polynomial kernel (Binkowski et al., 2018); mean and SD over subsets."""
    rng = np.random.RandomState(seed); d = a.shape[1]; m = min(sub, len(a), len(b)); vals = []
    if m < 2:
        return float("nan"), float("nan")
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))

def prec_recall(real, fake, k=3):
    """Improved precision/recall (Kynkaanniemi et al., 2019) with k-NN manifolds."""
    from sklearn.metrics import pairwise_distances
    if len(real) <= k or len(fake) <= k:
        return float("nan"), float("nan")
    def radii(x):
        d = pairwise_distances(x); np.fill_diagonal(d, np.inf); return np.sort(d, 1)[:, k - 1]
    rr, rf = radii(real), radii(fake); drf = pairwise_distances(fake, real)
    precision = float(np.mean((drf <= rr[None, :]).any(1))); recall = float(np.mean((drf.T <= rf[None, :]).any(1)))
    return precision, recall

def diversity_ratio(real, fake, n=300, seed=0):
    """Mean pairwise Inception-feature distance among synthetic images / the same among real images (1 = as diverse
    as real data; values near 0 indicate mode collapse)."""
    from sklearn.metrics import pairwise_distances
    rng = np.random.RandomState(seed)
    def mpd(x):
        x = x[rng.choice(len(x), min(n, len(x)), replace=False)]; d = pairwise_distances(x)
        return d[np.triu_indices(len(x), 1)].mean() if len(x) > 1 else float("nan")
    return float(mpd(fake) / mpd(real)) if len(real) > 1 and len(fake) > 1 else float("nan")

def generate(G, cls_idx, n, nz=100, bs=256):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, n, bs):
            b = min(bs, n - i)
            img = denorm(G(torch.randn(b, nz, device=device()), torch.full((b,), cls_idx, device=device(), dtype=torch.long))).cpu()
            out.append((img.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))
    return np.concatenate(out) if out else np.zeros((0, 64, 64, 3), np.uint8)

def evaluate_gans(cfg):
    import torch
    out = W(cfg, "results"); figs = out / "figures"; tabs = out / "tables"
    figs.mkdir(parents=True, exist_ok=True); tabs.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg); K = int(cfg.get("N_FOLDS", 5)); M = gan_modules(); R = {}
    try:
        inc = inception()
    except Exception as e:
        print("Inception weights unavailable -> GAN metrics skipped:", repr(e)[:200]); return R
    nmax = int(cfg.get("GAN_METRIC_N", 500)); rows = []; tsne_data = None
    for k in range(K):
        tr = df[df[f"role_f{k}"] == "train"]
        real_f = {c: feats(inc, random.Random(k).sample(tr[tr.cls == c].path.tolist(), min(nmax, int((tr.cls == c).sum()))))
                  for c in CLASSES}
        for g in GANS:
            gdir = W(cfg, "gans", f"fold{k}", g)
            if not (gdir / "G.pt").exists():
                continue
            if g == "cyclegan":
                files = sorted(glob.glob(str(W(cfg, "syn", f"fold{k}", "cyclegan", "Tomato_Early_blight", "*.png"))))
                fk = feats(inc, files[:nmax]); fake = {"Tomato_Early_blight": fk}
            else:
                G = (M["CondGenerator"]() if g == "cgan" else M["SAGenerator"]()).to(device())
                G.load_state_dict(torch.load(gdir / "G.pt", map_location=device())); G.eval()
                fake = {c: feats(inc, list(generate(G, CLASS_TO_IDX[c], len(real_f[c])))) for c in CLASSES}
            for c, fk in fake.items():
                rf = real_f[c]
                if len(fk) < 3 or len(rf) < 3:
                    continue
                km, ks = kid(rf, fk); p, r = prec_recall(rf, fk)
                rows.append(dict(fold=k, gan=g, cls=c, n_real=len(rf), n_fake=len(fk), fid=fid(rf, fk), kid=km, kid_sd=ks,
                                 precision=p, recall=r, diversity=diversity_ratio(rf, fk)))
            if k == 0 and g != "cyclegan" and tsne_data is None:
                tsne_data = (real_f, fake, g)
    T = pd.DataFrame(rows); T.to_csv(tabs / "gan_quality_per_fold.csv", index=False)
    if len(T):
        S = T.groupby(["gan", "cls"])[["fid", "kid", "precision", "recall", "diversity"]].agg(["mean", "std"]).round(4)
        S.to_csv(tabs / "table_gan_quality.csv")
        A = T.groupby("gan")[["fid", "kid", "precision", "recall", "diversity"]].mean()
        for g, r in A.iterrows():
            for m, v in r.items():
                R[f"gan.{g}.{m}"] = float(v)
        for (g, c), r in T.groupby(["gan", "cls"])[["fid", "kid", "diversity", "recall"]].mean().iterrows():
            for m, v in r.items():
                R[f"gan.{g}.{SHORT[c]}.{m}"] = float(v)
    try:
        fig_gan_samples(cfg, figs); fig_gan_losses(cfg, figs)
        if tsne_data:
            fig_tsne(tsne_data, figs)
    except Exception as e:
        print("GAN figures failed:", repr(e)[:300])
    json.dump(R, open(out / "results_gan.json", "w"), indent=1)
    return R

def fig_gan_samples(cfg, figs):
    import torch, matplotlib.pyplot as plt
    from bp_analysis import style, _save, INK2
    style(); M = gan_modules(); torch.manual_seed(0)
    gd = W(cfg, "gans", "fold0")
    panels = []
    for g in ("cgan", "sagan"):
        if (gd / g / "G.pt").exists():
            G = (M["CondGenerator"]() if g == "cgan" else M["SAGenerator"]()).to(device())
            G.load_state_dict(torch.load(gd / g / "G.pt", map_location=device())); G.eval(); panels.append((g, G))
    cyc = sorted(glob.glob(str(W(cfg, "syn", "fold0", "cyclegan", "Tomato_Early_blight", "*.png"))))[:8]
    nrow = 6 * len(panels) + (2 if cyc else 0)
    if nrow == 0:
        return
    fig = plt.figure(figsize=(7.0, 0.62 * nrow + 0.8)); gsp = fig.add_gridspec(nrow, 8, hspace=0.08, wspace=0.04); r0 = 0
    for g, G in panels:
        for i, c in enumerate(CLASSES):
            ims = generate(G, CLASS_TO_IDX[c], 8)
            for j in range(8):
                a = fig.add_subplot(gsp[r0 + i, j]); a.imshow(ims[j]); a.set_xticks([]); a.set_yticks([]); a.grid(False)
                if j == 0:
                    a.set_ylabel(f"{g}\n{SHORT[c]}", fontsize=6, rotation=0, ha="right", va="center")
        r0 += 6
    if cyc:
        meta = json.load(open(gd / "cyclegan" / "meta.json"))
        df = load_manifest(cfg); src = {Path(p).name: p for p in df.path}
        from PIL import Image
        for j, f in enumerate(cyc):
            s = meta["source_images"][j] if j < len(meta.get("source_images", [])) else None
            if s and s in src:
                a = fig.add_subplot(gsp[r0, j]); a.imshow(Image.open(src[s]).convert("RGB").resize((64, 64))); a.set_xticks([]); a.set_yticks([]); a.grid(False)
                if j == 0:
                    a.set_ylabel("CycleGAN\ninput T-H", fontsize=6, rotation=0, ha="right", va="center")
            a = fig.add_subplot(gsp[r0 + 1, j]); a.imshow(Image.open(f)); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if j == 0:
                a.set_ylabel("output\n(T-EB)", fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle("Synthetic images, fold 1 (each row: 8 random latent draws)", fontsize=9)
    _save(fig, figs / "fig_gan_samples.png")
    # SAGAN attention maps
    if any(g == "sagan" for g, _ in panels):
        G = dict(panels)["sagan"]
        with torch.no_grad():
            img, att = G(torch.randn(6, 100, device=device()), torch.arange(6, device=device()), return_attn=True)
        img = denorm(img).cpu().permute(0, 2, 3, 1).numpy(); att = att.mean(1).view(6, 8, 8).cpu().numpy()
        fig, ax = plt.subplots(2, 6, figsize=(7.0, 2.6))
        for j in range(6):
            ax[0, j].imshow(img[j]); ax[1, j].imshow(img[j]); ax[1, j].imshow(np.kron(att[j], np.ones((8, 8))), cmap="magma", alpha=0.55)
            ax[0, j].set_title(SHORT[CLASSES[j]], fontsize=7)
            for a in ax[:, j]:
                a.set_xticks([]); a.set_yticks([]); a.grid(False)
        ax[0, 0].set_ylabel("sample", fontsize=7); ax[1, 0].set_ylabel("attention\nreceived", fontsize=7)
        fig.tight_layout(); _save(fig, figs / "fig_sagan_attention.png")

def fig_gan_losses(cfg, figs):
    import matplotlib.pyplot as plt
    from bp_analysis import style, _save, BLUE, ORANGE
    style(); fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for a, g in zip(ax, GANS):
        f = W(cfg, "gans", "fold0", g, "losses.csv")
        if f.exists():
            h = pd.read_csv(f); a.plot(h.epoch, h.G_loss, color=BLUE, lw=1.6, label="generator"); a.plot(h.epoch, h.D_loss, color=ORANGE, lw=1.6, label="discriminator")
        a.set_title(g); a.set_xlabel("epoch")
    ax[0].set_ylabel("loss"); ax[0].legend(frameon=False); fig.tight_layout(); _save(fig, figs / "fig_gan_losses.png")

def fig_tsne(data, figs):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from bp_analysis import style, _save, BLUE, ORANGE
    style(); real_f, fake, g = data
    X, lab, src = [], [], []
    for c in CLASSES:
        r = real_f[c][:200]; f = fake.get(c, np.zeros((0, 2048)))[:200]
        X += [r, f]; lab += [c] * (len(r) + len(f)); src += ["real"] * len(r) + ["synthetic"] * len(f)
    X = np.concatenate(X); Z = TSNE(2, perplexity=min(30, max(5, len(X) // 10)), init="pca", random_state=0).fit_transform(X)
    lab, src = np.array(lab), np.array(src)
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey=True)
    for a, c in zip(ax.ravel(), CLASSES):
        a.scatter(Z[:, 0], Z[:, 1], s=2, color="#d9d9d9", lw=0)
        for s, col in (("real", BLUE), ("synthetic", ORANGE)):
            m = (lab == c) & (src == s); a.scatter(Z[m, 0], Z[m, 1], s=5, color=col, lw=0, alpha=0.8, label=s)
        a.set_title(SHORT[c]); a.set_xticks([]); a.set_yticks([])
    ax[0, 0].legend(frameon=False, markerscale=2)
    fig.suptitle(f"t-SNE of Inception features: real vs {g} images, fold 1", fontsize=9); fig.tight_layout(); _save(fig, figs / "fig_tsne.png")