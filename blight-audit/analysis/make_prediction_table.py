"""Per-image predictions of every run in one CSV (out-of-fold, image-level split and external five-fold ensembles)."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1]); out = Path(sys.argv[2])
SHORT = ["P-EB", "P-LB", "P-H", "T-EB", "T-LB", "T-H"]
man = pd.read_csv(root / "meta" / "manifest.csv"); ext = pd.read_csv(root / "external" / "external_index.csv")
sm = lambda L: (lambda E: E / E.sum(1, keepdims=True))(np.exp(L - L.max(1, keepdims=True)))
rows = []
for cdir in sorted((root / "runs").iterdir()):
    ens = []
    for f in sorted(cdir.glob("fold*/preds.npz")):
        d = np.load(f); P = sm(d["test_logits"]); k = f.parent.name[4:]
        m = man.iloc[d["test_idx"]]
        rows.append(pd.DataFrame(dict(config=cdir.name, evaluation="image-level split" if k == "R" else f"leaf-grouped fold {int(k) + 1}",
                                      md5=m.md5.values, file=m.file.values, true_class=[SHORT[i] for i in d["test_labels"]],
                                      predicted_class=[SHORT[i] for i in P.argmax(1)], confidence=P.max(1).round(4))))
        if k != "R":
            ens.append(sm(d["ext_logits"]))
    if ens:
        P = np.mean(ens, 0)
        rows.append(pd.DataFrame(dict(config=cdir.name, evaluation=ext.set.map({"plantdoc": "PlantDoc", "zenodo": "Irish Potato field"}).values,
                                      md5=ext.md5.values, file=[Path(p).name for p in ext.path], true_class=[SHORT[i] for i in ext.label],
                                      predicted_class=[SHORT[i] for i in P.argmax(1)], confidence=P.max(1).round(4))))
df = pd.concat(rows, ignore_index=True); df["correct"] = df.true_class == df.predicted_class
df.to_csv(out, index=False)
print(len(df), "rows")
print(df[df.evaluation.str.startswith("leaf")].groupby("config").correct.mean().round(4).to_dict())
print(df[df.evaluation == "Irish Potato field"].groupby("config").correct.mean().round(4).to_dict())
