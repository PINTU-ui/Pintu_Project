"""bp_xai: Grad-CAM and its quantitative evaluation.

Target layers: ResNet-18 -> layer4 (output of the last residual block, 7x7x512);
               EfficientNet-B0 -> features[-1] (final 1x1 conv + BN + SiLU, 7x7x1280).
CAM = ReLU(sum_k alpha_k A^k), alpha_k = spatial mean of d y^c / d A^k; bilinear upsampling to 224x224; min-max scaling.
Evaluation (no expert lesion masks exist for PlantVillage):
  * leaf-mass ratio and leaf pointing game, against exact leaf masks from the PlantVillage 'segmented' images;
  * symptom-proxy enrichment and pointing game, against a colour-based (non-green) proxy of visible symptoms;
  * deletion / insertion AUC (Petsiuk et al., 2018) versus a random pixel order;
  * model-randomisation sanity check (Adebayo et al., 2018): Spearman correlation between CAMs of the trained model
    and of the same model with its trainable layers re-initialised.
"""
import json, math, random, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
from bp_core import (CLASSES, SHORT, CONFIGS, W, load_manifest, build_classifier, gradcam_layer, device,
                     transforms_cls, IMN_MEAN, IMN_STD)

SEG_REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
PV_DIR = {"Potato_Early_blight": "Potato___Early_blight", "Potato_Late_blight": "Potato___Late_blight",
          "Potato_healthy": "Potato___healthy", "Tomato_Early_blight": "Tomato___Early_blight",
          "Tomato_Late_blight": "Tomato___Late_blight", "Tomato_healthy": "Tomato___healthy"}


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)
    def _fwd(self, m, i, o):
        if o.requires_grad:          # only during the Grad-CAM pass (not during no-grad deletion/insertion passes)
            self.acts = o
            o.register_hook(lambda g: setattr(self, "grads", g))
    def __call__(self, x, cls=None):
        import torch, torch.nn.functional as F
        self.model.eval(); self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True); logits = self.model(x).float()
            idx = logits.argmax(1) if cls is None else torch.as_tensor(cls, device=x.device).view(-1)
            logits.gather(1, idx.view(-1, 1)).sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True); cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mn = cam.flatten(1).min(1)[0][:, None, None]; mx = cam.flatten(1).max(1)[0][:, None, None]
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.detach().cpu().numpy(), idx.cpu().numpy(), torch.softmax(logits, 1).detach().cpu().numpy()


def segmented_root(cfg):
    if cfg.get("SEGMENTED_ROOT") and Path(cfg["SEGMENTED_ROOT"]).exists():
        return Path(cfg["SEGMENTED_ROOT"])
    dst = Path(cfg.get("TMP", "/tmp")) / "pv_segmented"
    try:
        if not (dst / ".git").exists():
            subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", SEG_REPO, str(dst)], check=True)
            subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", "--no-cone"] +
                           [f"/raw/segmented/{d}/" for d in PV_DIR.values()], check=True)
        return dst / "raw" / "segmented"
    except Exception as e:
        print("segmented images unavailable, using colour-threshold leaf masks:", repr(e)[:200]); return None

def leaf_mask(img224, seg_path=None):
    from PIL import Image
    from scipy import ndimage
    if seg_path is not None and Path(seg_path).exists():
        s = np.asarray(Image.open(seg_path).convert("RGB").resize((224, 224), Image.NEAREST), dtype=np.int32)
        m = s.sum(2) > 45
    else:  # excess-green + saturation fallback
        a = img224.astype(np.float32) / 255.0; r, g, b = a[..., 0], a[..., 1], a[..., 2]
        m = ((2 * g - r - b) > 0.05) | ((a.max(2) - a.min(2)) > 0.18)
    m = ndimage.binary_opening(m, iterations=2); m = ndimage.binary_fill_holes(m)
    return m

def symptom_proxy(img224, leaf):
    from matplotlib.colors import rgb_to_hsv
    from scipy import ndimage
    hsv = rgb_to_hsv(img224.astype(np.float32) / 255.0); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 0.17) & (h <= 0.48) & (s > 0.15)
    les = leaf & ~green & ((v < 0.85) | (s > 0.25))
    les = ndimage.binary_opening(les, iterations=1)
    return les

def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a.ravel(), b.ravel()).correlation)

def evaluate_xai(cfg):
    import torch, torch.nn.functional as F
    from PIL import Image, ImageFilter
    from scipy import ndimage
    out = W(cfg, "results"); tabs = out / "tables"; figs = out / "figures"; tabs.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg); te = df[df["role_f0"] == "test"]; dev = device(); R = {}
    n_per = int(cfg.get("XAI_N_PER_CLASS", 40)); rng = random.Random(0)
    pick = pd.concat([d.loc[rng.sample(list(d.index), min(n_per, len(d)))] for _, d in te.groupby("cls")])
    segroot = segmented_root(cfg)
    _, eval_tf = transforms_cls()
    imgs224 = [np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)) for p in pick.path]
    blurred = [np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(10))) for a in imgs224]
    masks, lesions = [], []
    for p, c, a in zip(pick.path, pick.cls, imgs224):
        seg = None
        if segroot is not None:
            uuid = Path(p).name.split("___")[0]
            cands = list((segroot / PV_DIR[c]).glob(f"{uuid}___*")) if uuid else []
            seg = cands[0] if cands else None
        lm = leaf_mask(a, seg); masks.append(lm); lesions.append(symptom_proxy(a, lm))
    R["xai.n_images"] = len(pick)
    R["xai.leaf_masks_from_segmented"] = float(np.mean([segroot is not None])) if segroot else 0.0
    norm = lambda a: ((torch.tensor(a).float().permute(2, 0, 1) / 255.0 - torch.tensor(IMN_MEAN)[:, None, None]) / torch.tensor(IMN_STD)[:, None, None])
    rows, examples = [], {}
    for cname in cfg.get("XAI_CONFIGS", ["R18-real", "EB0-real", "EB0-allGAN"]):
        mp = W(cfg, "runs", cname, "fold0", "model.pt")
        if not mp.exists():
            continue
        arch = CONFIGS[cname]["arch"]
        model = build_classifier(arch, pretrained=False).to(dev); model.load_state_dict(torch.load(mp, map_location=dev)); model.eval()
        cam_engine = GradCAM(model, gradcam_layer(model, arch))
        rnd = build_classifier(arch, pretrained=False).to(dev); rnd.load_state_dict(torch.load(mp, map_location=dev))
        top = [rnd.layer4, rnd.fc] if arch == "resnet18" else [rnd.features[-3], rnd.features[-2], rnd.features[-1], rnd.classifier]
        torch.manual_seed(0)
        for mod in top:
            for m in mod.modules():
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
        rnd.eval(); cam_rnd = GradCAM(rnd, gradcam_layer(rnd, arch))
        for i, (a, lm, les, bl, c) in enumerate(zip(imgs224, masks, lesions, blurred, pick.cls)):
            x = norm(a)[None].to(dev); cam, idx, prob = cam_engine(x); cam = cam[0]; k = int(idx[0])
            cr, _, _ = cam_rnd(x, cls=[k])
            tot = cam.sum() + 1e-8; leaf_mass = float((cam * lm).sum() / tot)
            iy, ix = np.unravel_index(np.argmax(cam), cam.shape); lmd = ndimage.binary_dilation(lm, iterations=5)
            row = dict(config=cname, cls=c, correct=bool(k == CLASSES.index(c)), conf=float(prob[0, k]), leaf_mass=leaf_mass,
                       leaf_area=float(lm.mean()), pointing_leaf=bool(lmd[iy, ix]),
                       sanity_spearman=_spearman(cam[::8, ::8], cr[0][::8, ::8]))
            if "healthy" not in c and les.sum() >= 0.01 * max(lm.sum(), 1):
                ld = ndimage.binary_dilation(les, iterations=5)
                share = float((cam * les).sum() / ((cam * lm).sum() + 1e-8)); area = float(les.sum() / max(lm.sum(), 1))
                row.update(symptom_mass_share=share, symptom_area_share=area, symptom_enrichment=share / max(area, 1e-6),
                           pointing_symptom=bool(ld[iy, ix]))
            # deletion / insertion (16 steps) for CAM order and a random order
            S = 16; orig = norm(a); base = norm(bl); flat = cam.ravel() + 1e-6 * np.random.RandomState(i).rand(cam.size)
            orders = {"cam": np.argsort(-flat), "random": np.random.RandomState(1000 + i).permutation(cam.size)}
            for oname, order in orders.items():
                ranks = np.empty(cam.size, int); ranks[order] = np.arange(cam.size)
                fr = np.linspace(0, 1, S + 1); thr = (fr * cam.size).astype(int)
                sel = torch.tensor(ranks.reshape(224, 224))[None] < torch.tensor(thr)[:, None, None]    # (S+1,224,224)
                sel = sel[:, None].float()
                dele = orig[None] * (1 - sel) + base[None] * sel; ins = base[None] * (1 - sel) + orig[None] * sel
                with torch.no_grad():
                    pd_ = torch.softmax(model(dele.to(dev)).float(), 1)[:, k].cpu().numpy()
                    pi_ = torch.softmax(model(ins.to(dev)).float(), 1)[:, k].cpu().numpy()
                row[f"deletion_auc_{oname}"] = float(_trapz(pd_, fr)); row[f"insertion_auc_{oname}"] = float(_trapz(pi_, fr))
            rows.append(row)
            if c not in examples.get(cname, {}):
                examples.setdefault(cname, {})[c] = (a, cam, k, float(prob[0, k]))
    T = pd.DataFrame(rows); T.to_csv(tabs / "gradcam_per_image.csv", index=False)
    if len(T):
        agg = {"leaf_mass": "mean", "pointing_leaf": "mean", "symptom_enrichment": "mean", "pointing_symptom": "mean",
               "deletion_auc_cam": "mean", "deletion_auc_random": "mean", "insertion_auc_cam": "mean", "insertion_auc_random": "mean",
               "sanity_spearman": "mean", "leaf_area": "mean", "symptom_area_share": "mean"}
        agg = {k: v for k, v in agg.items() if k in T}
        S_ = T.groupby("config").agg(agg); S_["n"] = T.groupby("config").size(); S_.to_csv(tabs / "table_gradcam.csv")
        from scipy.stats import wilcoxon
        for c, r in S_.iterrows():
            for m, v in r.items():
                R[f"xai.{c}.{m}"] = float(v)
            d = T[T.config == c]
            try:
                R[f"xai.{c}.p_deletion_cam_lt_random"] = float(wilcoxon(d.deletion_auc_cam, d.deletion_auc_random, alternative="less").pvalue)
                R[f"xai.{c}.p_insertion_cam_gt_random"] = float(wilcoxon(d.insertion_auc_cam, d.insertion_auc_random, alternative="greater").pvalue)
            except Exception:
                pass
    fig_gradcam(cfg, examples, figs)
    json.dump(R, open(out / "results_xai.json", "w"), indent=1)
    return R

def fig_gradcam(cfg, examples, figs, ext_n=6):
    import torch, matplotlib.pyplot as plt
    from bp_analysis import style, _save
    style(); sel = [c for c in ("R18-real", "EB0-real") if c in examples]
    if not sel:
        return
    fig, ax = plt.subplots(1 + len(sel), 6, figsize=(7.0, 1.25 * (1 + len(sel)) + 0.5))
    for j, c in enumerate(CLASSES):
        a0 = examples[sel[0]].get(c)
        if a0 is None:
            continue
        ax[0, j].imshow(a0[0]); ax[0, j].set_title(SHORT[c], fontsize=7)
        for i, cn in enumerate(sel):
            e = examples[cn].get(c)
            if e:
                ax[i + 1, j].imshow(e[0]); ax[i + 1, j].imshow(e[1], cmap="jet", alpha=0.45, vmin=0, vmax=1)
                ax[i + 1, j].set_xlabel(f"{SHORT[CLASSES[e[2]]]} {100 * e[3]:.0f}%", fontsize=6)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    ax[0, 0].set_ylabel("image", fontsize=7)
    for i, cn in enumerate(sel):
        ax[i + 1, 0].set_ylabel(cn, fontsize=7)
    fig.suptitle("Grad-CAM on held-out PlantVillage images, fold 1 (label: prediction, confidence)", fontsize=8)
    fig.tight_layout(); _save(fig, figs / "fig_gradcam_indist.png")
    # external images
    z = W(cfg, "external", "external_cache.npz"); mp = W(cfg, "runs", "EB0-real", "fold0", "model.pt")
    if not (z.exists() and mp.exists()):
        return
    zz = np.load(z, allow_pickle=True); ext = pd.read_csv(W(cfg, "external", "external_index.csv"))
    rng = random.Random(1); pick = []
    for s in ("field", "zenodo", "plantdoc"):
        d = ext[ext.set == s]
        pick += rng.sample(list(d.index), min(len(d), 3))
    pick = pick[:ext_n]
    if not pick:
        return
    dev = device(); model = build_classifier("efficientnet_b0", pretrained=False).to(dev)
    model.load_state_dict(torch.load(mp, map_location=dev)); eng = GradCAM(model, gradcam_layer(model, "efficientnet_b0"))
    norm = lambda a: ((torch.tensor(a).float().permute(2, 0, 1) / 255.0 - torch.tensor(IMN_MEAN)[:, None, None]) / torch.tensor(IMN_STD)[:, None, None])
    fig, ax = plt.subplots(2, len(pick), figsize=(max(4.0, 1.18 * len(pick) + 0.4), 2.9), squeeze=False)
    for j, i in enumerate(pick):
        a = zz["images"][i]; cam, idx, prob = eng(norm(a)[None].to(dev)); k = int(idx[0])
        ax[0, j].imshow(a); ax[1, j].imshow(a); ax[1, j].imshow(cam[0], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        true = ext.cls[i] if isinstance(ext.cls[i], str) else "?"
        ax[0, j].set_title(f"{ext.set[i]}\ntrue {SHORT.get(true, '?')}", fontsize=6)
        ax[1, j].set_xlabel(f"pred {SHORT[CLASSES[k]]} {100 * prob[0, k]:.0f}%", fontsize=6)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle("Grad-CAM on external images (EfficientNet-B0, real data only, fold 1)", fontsize=8)
    fig.tight_layout(); _save(fig, figs / "fig_gradcam_external.png")