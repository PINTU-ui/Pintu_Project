#!/usr/bin/env python3
"""Paper 2 analyses: advice that farmers would receive for each external photograph (with and without the confidence
gate), the Gemini experiment summary, the literature comparison figure and the advisory flow diagram.

usage: python3 paper2_analysis.py --main UNPACKED_MAIN_ZIP [--llm UNPACKED_ADVISORY_ZIP] --out DIR
       python3 paper2_analysis.py --flow-only --out DIR      (draws the static flow diagram)
"""
import argparse, glob, json, math
from pathlib import Path
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, VIOLET, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#b3b3b3", "#191919", "#666666"
CLASSES = ["Potato_Early_blight", "Potato_Late_blight", "Potato_healthy", "Tomato_Early_blight", "Tomato_Late_blight", "Tomato_healthy"]
SHORT = ["P-EB", "P-LB", "P-H", "T-EB", "T-LB", "T-H"]

# Published figures used in the comparison (each checked against the cited source; see the paper's Table II)
LITERATURE = [
    ("Mohanty et al. 2016", 99.35, 31.4, "online images"),
    ("Zubair et al. 2025", 99.69, 60.0, "PlantDoc"),
    ("Zubair et al. 2025", 99.69, 83.0, "FieldPlant"),
    ("Sangar & Rajasekar 2025", 99.54, 87.82, "uncontrolled"),
]


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100})
    return plt


def softmax(L):
    L = L - L.max(1, keepdims=True); E = np.exp(L); return E / E.sum(1, keepdims=True)


def outcome(y, p, accepted):
    """Advice category for one photograph."""
    if not accepted:
        return "flagged"
    if p == y:
        return "correct"
    if (p < 3) != (y < 3):
        return "wrong_crop"
    yh, ph = y in (2, 5), p in (2, 5)
    if yh and not ph:
        return "unneeded_spray"
    if ph and not yh:
        return "missed_disease"
    return "wrong_disease"


def advice_chain(main, configs=("EB0-real", "EB0-allGAN")):
    R = json.load(open(Path(main) / "results" / "results.json"))
    ext = pd.read_csv(Path(main) / "external" / "external_index.csv")
    out, rows, per_image = {}, [], []
    for c in configs:
        files = sorted(glob.glob(str(Path(main) / "runs" / c / "fold[0-9]*" / "preds.npz")))
        if not files or f"gate.{c}.tau" not in R:
            continue
        P = np.mean([softmax(np.load(f)["ext_logits"]) for f in files], 0)
        tau = float(R[f"gate.{c}.tau"])
        for s, d in ext.groupby("set"):
            d = d[d.label >= 0]
            if not len(d):
                continue
            Pi = P[d.index.values]; y = d.label.values; pred = Pi.argmax(1); conf = Pi.max(1)
            for (_, r), a_, b_, cf in zip(d.iterrows(), y, pred, conf):
                per_image.append(dict(config=c, set=s, md5=r.md5, file=Path(str(r.path)).name, true_class=SHORT[int(a_)],
                                      predicted_class=SHORT[int(b_)], confidence=round(float(cf), 4), tau=round(tau, 4),
                                      accepted=bool(cf >= tau), outcome_with_gate=outcome(int(a_), int(b_), cf >= tau),
                                      outcome_without_gate=outcome(int(a_), int(b_), True)))
            for gated in (True, False):
                cats = [outcome(int(a), int(b), (cf >= tau) if gated else True) for a, b, cf in zip(y, pred, conf)]
                vc = pd.Series(cats).value_counts(normalize=True)
                key = f"chain.{c}.{s}.{'gated' if gated else 'ungated'}"
                for cat in ("correct", "flagged", "wrong_disease", "wrong_crop", "missed_disease", "unneeded_spray"):
                    out[f"{key}.{cat}"] = float(vc.get(cat, 0.0))
                out[f"{key}.harmful"] = float(sum(vc.get(k, 0.0) for k in ("wrong_disease", "wrong_crop", "missed_disease", "unneeded_spray")))
                out[f"{key}.n"] = int(len(y))
                if gated:
                    wrong = pred != y; flagged = conf < tau
                    out[f"{key}.flagged_would_be_correct"] = float(np.mean(flagged & ~wrong))
                    out[f"{key}.flagged_would_be_wrong"] = float(np.mean(flagged & wrong))
                    out[f"{key}.share_of_errors_caught"] = float((flagged & wrong).sum() / max(wrong.sum(), 1))
                    out[f"{key}.share_of_correct_flagged"] = float((flagged & ~wrong).sum() / max((~wrong).sum(), 1))
                rows.append(dict(config=c, set=s, gated=gated, **{k.split(".")[-1]: v for k, v in out.items() if k.startswith(key + ".")}))
            for i, cn in enumerate(SHORT):              # what the confident model says about each true class
                m = y == i
                if m.sum():
                    acc = (pred[m] == i) & (conf[m] >= tau)
                    out[f"chain.{c}.{s}.{cn}.correct_and_accepted"] = float(acc.mean())
                    out[f"chain.{c}.{s}.{cn}.n"] = int(m.sum())
            base = f"chain.{c}.{s}"
            out[f"{base}.harm_reduction"] = out[f"{base}.ungated.harmful"] - out[f"{base}.gated.harmful"]
            out[f"{base}.correct_lost"] = out[f"{base}.ungated.correct"] - out[f"{base}.gated.correct"]
            out[f"{base}.harm_relative_reduction"] = (out[f"{base}.harm_reduction"] / out[f"{base}.ungated.harmful"]
                                                      if out[f"{base}.ungated.harmful"] > 0 else 0.0)
            out[f"chain.{c}.tau"] = tau
    return out, pd.DataFrame(rows), pd.DataFrame(per_image)


def llm_tests(llmdir):
    """Exact tests and name counts from the per-output audit of the Gemini experiment."""
    from scipy.stats import fisher_exact
    f = next(Path(llmdir).rglob("llm_audit_per_output.csv"), None)
    if f is None:
        return {}
    d = pd.read_csv(f)
    d = d[d.get("error").isna()] if "error" in d else d
    out = {}

    def b(x):
        return x.astype(str).str.lower().isin(["true", "1", "1.0"])

    for cond, g in d.groupby("condition"):
        out[f"llm.{cond}.n_warning"] = int(b(g.low_conf_warning).sum()) if g.low_conf.astype(str).str.lower().eq("true").any() else None
        out[f"llm.{cond}.n_out_of_list"] = int((g.n_out_of_list.fillna(0) > 0).sum())
        out[f"llm.{cond}.n_non_fungicide"] = int(b(g.non_fungicide_agent).sum())
        out[f"llm.{cond}.n_outputs"] = int(len(g))

    def fisher(c1, c2, col, cond_fn):
        g1, g2 = d[d.condition == c1], d[d.condition == c2]
        if not len(g1) or not len(g2):
            return None
        a1, a2 = int(cond_fn(g1).sum()), int(cond_fn(g2).sum())
        return float(fisher_exact([[a1, len(g1) - a1], [a2, len(g2) - a2]])[1])
    out["llm.test.warning_gated_vs_ungated.p"] = fisher("gated_low", "ungated_low", "w", lambda g: b(g.low_conf_warning))
    out["llm.test.outoflist_gated_vs_ungated.p"] = fisher("gated_low", "ungated_low", "o", lambda g: g.n_out_of_list.fillna(0) > 0)
    out["llm.test.outoflist_high_vs_low.p"] = fisher("gated_high", "gated_low", "o", lambda g: g.n_out_of_list.fillna(0) > 0)
    names = pd.Series([x.strip() for v in d.out_of_list.dropna() for x in str(v).split(";") if x.strip()]).value_counts()
    out["llm.out_of_list_names"] = ", ".join(f"{k} ({v})" for k, v in names.items()) if len(names) else "none"
    out["llm.n_distinct_out_of_list"] = int(len(names))
    dis = d[~d.cls.str.contains("healthy")]
    out["llm.disease_outputs_with_out_of_list"] = float((dis.n_out_of_list.fillna(0) > 0).mean()) if len(dis) else None
    return {k: v for k, v in out.items() if v is not None}


def fig_chain(out, figdir, c="EB0-real"):
    plt = style()
    sets = [(s, lab) for s, lab in (("zenodo", "Irish Potato field"), ("plantdoc", "PlantDoc")) if f"chain.{c}.{s}.gated.n" in out]
    if not sets:
        return
    cats = [("correct", "correct advice", BLUE), ("flagged", "warning + referral", GREY), ("wrong_disease", "wrong disease", ORANGE),
            ("wrong_crop", "wrong crop", VIOLET), ("hd", "healthy/disease confusion", AQUA)]
    labels, vals = [], []
    for s, lab in sets:
        for g, gl in (("gated", "with gate"), ("ungated", "without gate")):
            k = f"chain.{c}.{s}.{g}"
            v = [out[f"{k}.correct"], out[f"{k}.flagged"], out[f"{k}.wrong_disease"], out[f"{k}.wrong_crop"],
                 out[f"{k}.missed_disease"] + out[f"{k}.unneeded_spray"]]
            labels.append(f"{lab}\n{gl} (n = {out[k + '.n']:,})"); vals.append(v)
    fig, ax = plt.subplots(figsize=(6.8, 0.55 * len(labels) + 1.0))
    for i, v in enumerate(vals):
        left = 0
        for (key, name, col), x in zip(cats, v):
            if x > 0:
                ax.barh(i, 100 * x, left=left, color=col, edgecolor="white", linewidth=1.5, height=0.62, label=name if i == 0 else None)
                if x >= 0.06:
                    ax.text(left + 50 * x, i, f"{100 * x:.0f}%", ha="center", va="center", fontsize=7,
                            color="white" if col in (BLUE, VIOLET, ORANGE) else INK)
                left += 100 * x
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("share of photographs (%)"); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(Path(figdir) / "fig_p2_chain.png"); plt.close(fig)


def fig_llm(R, figdir):
    plt = style()
    conds = [("gated_high", "confident (95%)", BLUE), ("gated_low", "uncertain (50%), gate on", ORANGE), ("ungated_low", "uncertain (50%), no gate", AQUA)]
    mets = [("low_conf_warning", "uncertainty warning"), ("referral", "referral to agriculture office"), ("structure_complete", "all five sections"),
            ("dose_free", "no numeric dose"), ("outputs_with_out_of_list_active", "out-of-list active ingredient"),
            ("outputs_with_non_fungicide", "non-fungicidal agent named")]
    if not any(f"llm.{c}.n" in R for c, _, _ in conds):
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.2)); h = 0.26
    for j, (c, name, col) in enumerate(conds):
        for i, (m, _) in enumerate(mets):
            v = R.get(f"llm.{c}.{m}")
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            y = i + (j - 1) * h
            ax.barh(y, 100 * v, height=h * 0.9, color=col)
            ax.text(100 * v + 1, y, f"{100 * v:.0f}%", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(mets))); ax.set_yticklabels([n for _, n in mets]); ax.invert_yaxis(); ax.set_xlim(0, 112)
    ax.set_xlabel("share of Gemini outputs (%)"); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=col) for _, _, col in conds], [name for _, name, _ in conds], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.03), fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(Path(figdir) / "fig_p2_llm.png"); plt.close(fig)


def fig_literature(R, figdir):
    plt = style()
    rows = [(a, b, c, d) for a, b, c, d in LITERATURE]
    if "randsplit.EB0-real.acc" in R:
        rows.append(("This system, image-level split", 100 * R["randsplit.EB0-real.acc"], None, ""))
    if "oof.EB0-real.acc" in R:
        if "ext.EB0-real.plantdoc.acc" in R:
            rows.append(("This system, leaf-grouped", 100 * R["oof.EB0-real.acc"], 100 * R["ext.EB0-real.plantdoc.acc"], "PlantDoc"))
        if "ext.EB0-real.zenodo.acc" in R:
            rows.append(("This system, leaf-grouped", 100 * R["oof.EB0-real.acc"], 100 * R["ext.EB0-real.zenodo.acc"], "Irish Potato field"))
    fig, ax = plt.subplots(figsize=(6.8, 0.34 * len(rows) + 1.0))
    for i, (name, lab, ood, sname) in enumerate(rows):
        fmt = (lambda v: f"{v:g}%") if not name.startswith("This system") else (lambda v: f"{v:.1f}%")
        lab_right = ood is None or lab >= ood
        if ood is not None:
            ax.plot([ood, lab], [i, i], color="#cfcfcf", lw=2, zorder=1)
            ax.scatter([ood], [i], s=42, color=ORANGE, zorder=3, edgecolor="white", lw=1)
            ax.text(ood - 1.5 if lab_right else ood + 1.5, i, f"{fmt(ood)} ({sname})", ha="right" if lab_right else "left",
                    va="center", fontsize=6.5, color=INK)
        ax.scatter([lab], [i], s=42, color=BLUE, zorder=3, edgecolor="white", lw=1)
        ax.text(lab + 1.5 if lab_right else lab - 1.5, i, fmt(lab), ha="left" if lab_right else "right", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 108); ax.set_xlabel("accuracy (%)"); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    mk = lambda c: Line2D([], [], marker="o", ls="", color=c, markersize=6)
    fig.legend([mk(BLUE), mk(ORANGE)], ["laboratory / in-distribution", "out of domain"], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(Path(figdir) / "fig_p2_literature.png"); plt.close(fig)


def fig_flow(figdir):
    plt = style()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.set_xlim(0, 120); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.8, title, fontsize=7, fontweight="bold", color=INK, va="top", ha="center")
        ax.text(x + w / 2, y + h - 5.6, body, fontsize=6, color="#333333", va="top", ha="center", linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
    box(0.3, 16, 18.2, 14, "Photograph", "leaf photo taken\nby the farmer\non a smartphone", "#eef4fc", BLUE)
    box(22, 16, 21, 14, "Classifier", "EfficientNet-B0\nfive-fold ensemble\nclass c, confidence p", "#eef4fc", BLUE)
    box(49, 28, 33, 16, "p \u2265 \u03c4: five-part report", "LLM online, knowledge base offline\nwhat it is \u00b7 why \u00b7 what to do today\n"
        "treatment by active ingredient\n(no doses) \u00b7 prevention \u00b7 referral", "#fff3ec", ORANGE)
    box(49, 2, 33, 16, "p < \u03c4: uncertainty first", "a warning first, then a request for\na clearer daylight photo and a\n"
        "referral to the agriculture office\nbefore any spraying", "#fff3ec", ORANGE)
    box(88, 14, 31.5, 18, "Automatic audit", "five sections \u00b7 Bengali share\nno numeric doses \u00b7 active\n"
        "ingredients vs reviewed list\nnon-fungicides \u00b7 referral \u00b7 healthy:\nno spray \u00b7 uncertainty warning", "#e9f8f4", AQUA)
    arrow(19.0, 23, 21.7, 23); arrow(43.3, 25, 48.7, 35); arrow(43.3, 21, 48.7, 10)
    arrow(82.3, 36, 87.7, 28); arrow(82.3, 10, 87.7, 18)
    fig.savefig(Path(figdir) / "fig_p2_flow.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main"); ap.add_argument("--llm"); ap.add_argument("--out", required=True); ap.add_argument("--flow-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    fig_flow(out / "figures")
    if a.flow_only:
        return
    R = json.load(open(Path(a.main) / "results" / "results.json"))
    ch, table, per_image = advice_chain(a.main)
    table.to_csv(out / "advice_chain.csv", index=False)
    per_image.to_csv(out / "advice_chain_per_image.csv", index=False)
    L = {}
    if a.llm:
        f = next(Path(a.llm).rglob("results_llm.json"), None)
        if f:
            L = json.load(open(f))
            L.update(llm_tests(a.llm))
            cons = next(Path(a.llm).rglob("llm_consistency.csv"), None)
            if cons:
                (out / "llm_consistency.csv").write_text(cons.read_text())
    P2 = {**ch, **L}
    json.dump(P2, open(out / "paper2_results.json", "w"), indent=1)
    fig_chain(ch, out / "figures"); fig_llm(L, out / "figures"); fig_literature(R, out / "figures")
    print(f"{len(ch)} advice-chain values, {len(L)} LLM values -> {out}")


if __name__ == "__main__":
    main()
