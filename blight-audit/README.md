# Blight audit: leakage-free evaluation of a GAN-augmented, explainable potato and tomato blight classifier

Code for two papers:

1. [Authors], *Auditing GAN-Augmented, Explainable Deep Learning for Potato and Tomato Blight: Evaluation Artefacts, Controlled Augmentation, and the Laboratory-to-Field Gap* (submitted).
2. [Authors], *Beyond Accuracy: Comparative Positioning and a Confidence-Gated LLM Advisory Layer for Leakage-Free Potato and Tomato Blight Diagnosis* (submitted).

One Kaggle notebook regenerates every number, table and figure in Paper 1 and its supplement. The advice-chain analysis of Paper 2 runs on the notebook's output.

Trained weights, synthetic images, per-image predictions and all results are archived on Zenodo: [Zenodo DOI to be added].

## Contents

| Path | What it is |
|---|---|
| `notebooks/blight_audit_pipeline.ipynb` | The notebook used for the papers' run. It writes the `bp/` modules below and runs the study end to end. |
| `bp/` | The pipeline modules, identical to the notebook's `%%writefile` cells: data audit and leaf-grouped splitting, GAN and classifier training (`bp_core.py`), external test sets (`bp_external.py`), statistics and figures (`bp_analysis.py`), GAN quality (`bp_gan_metrics.py`), Grad-CAM checks (`bp_xai.py`), advisory layer and audit (`bp_advisory.py`), cost, integrity tests and packaging (`bp_report.py`). |
| `analysis/advice_chain_analysis.py` | Paper 2: the advice a farmer would receive for each external photograph, with and without the confidence gate, and the Paper 2 figures. |
| `analysis/make_prediction_table.py` | Writes every per-image prediction of a finished run to one CSV. |
| `notebooks/pack_for_zenodo.py` | Packs the classifier weights, GAN generators and synthetic images of a finished run into three zip files. |
| `environment/` | Configuration of the papers' run, package versions (`pip_freeze.txt`) and hardware (`environment.json`). |

## Running the study

1. Open the notebook on Kaggle. Set **Accelerator → GPU T4 x2** and **Internet → On**.
2. Attach a copy of the Irish Potato Imagery Dataset (doi:10.5281/zenodo.8286529; zips or unpacked folders) as a Kaggle dataset and set `ZENODO_LOCAL_DIR` in the settings cell. PlantVillage (`emmarex/plantdisease`) and PlantDoc are downloaded by the notebook.
3. Run once with `QUICK_TEST = True` (about 15 minutes), then with `QUICK_TEST = False`. The papers' run took 12.8 GPU-hours on two T4 GPUs.
4. Download `/kaggle/working/blight_audit/results_for_manuscript.zip`. Section 10 of the notebook packs the weights and synthetic images.

Seeds are fixed (base seed 42). cuDNN uses its default non-deterministic algorithms, so a rerun may differ in the last digits.

To run the Paper 2 analysis on an unpacked results zip:

```bash
python3 analysis/advice_chain_analysis.py --main path/to/unpacked_results --out paper2_output
```

## Data

The datasets are not redistributed here. PlantVillage: github.com/spMohanty/PlantVillage-Dataset (CC BY-SA 3.0). PlantDoc: github.com/pratikkayal/PlantDoc-Dataset (CC BY 4.0). Irish Potato Imagery Dataset: doi:10.5281/zenodo.8286529 (CC BY 4.0). Every image used is listed by MD5 hash in the Zenodo deposit (`meta/manifest.csv`, `external/external_index.csv`).

The advisory layer was built on gemini-2.5-flash, which is no longer available through the Gemini API. Without an API key the notebook audits the offline Bengali knowledge base instead, as in the papers.

## Licence and citation

Code: MIT licence (see `LICENSE`). Please cite the papers and the Zenodo deposit (see `CITATION.cff`).
