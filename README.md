# H-MADL | Industrial anomaly detection and localization

**Research release 4.1** · Python 3.11 · PyTorch · Streamlit

Can a visual inspection system adapt to a new product with only normal examples? H-MADL combines ResNet18 and DINOv2 patch features, compares each patch with a memory of normal references, and calibrates image decisions on a separate set of normal images. A guided mask highlights the suspected region.

[Scientific report in French](FULL-v4.1/reports/Rapport_HMADL_v41.pdf) · [10 notebooks](FULL-v4.1/notebooks) · [Protocol](FULL-v4.1/configs/plan.md) · [Calibration audit](FULL-v4.1/audit/CALIBRATION_AUDIT.md)

![Streamlit dashboard comparing the nine held-out VisA categories](docs/dashboard.png)

## What the experiment found

On nine held-out VisA product categories, switching from balanced to sensitive recovered about nine additional defects per 100 defective items, while flagging four additional normal items per 100. Even the sensitive setting missed over a third of defects. **Keep a human reviewer in the loop.**

| Operating point | Nominal level | Image AUROC | Recall | False positive rate |
|---|---:|---:|---:|---:|
| Strict | 2.5% | 88.15% | 41.85% | 1.88% |
| Balanced | 5% | 88.15% | 54.78% | 3.92% |
| Sensitive | 10% | 88.15% | 63.85% | 8.02% |

[Archived macro averages](FULL-v4.1/results/metrics/image_macro.csv) use equal category weights across three seeds (42, 73, 101), before abstention. The score ranking stays fixed as the threshold changes. Candle was exploratory. Capsules and pcb1 were used for development. Each held-out product supplied five normal references and 39 distinct normal calibration images. A conformal p-value measures compatibility with the normal calibration scores. Its validity relies on exchangeability.

![Recall and false alarms by product](FULL-v4.1/results/figures/transfer.png)

## Quick start

From the repository root, create a Python 3.11 environment.

~~~sh
python -m venv .venv
~~~

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

~~~sh
python -m pip install -r requirements.txt
python FULL-v4.1/tests/test_research.py
python -m streamlit run FULL-v4.1/demo/app.py --server.address 127.0.0.1
~~~

- **Résultats VisA** reads the included tables. Select a mode to compare recall and false alarms without downloading images or model weights.
- **Profil adapté** builds a local product profile. Supply five or more normal references and an independent calibration set. Sensitive needs at least 9 calibration images, balanced 19 and strict 39. Use 39 or more for domain rejection. Save a new profile, then upload a separate test image. The first inference loads pretrained ResNet18 and DINOv2 through TorchVision and Torch Hub. Internet access is required on a cold cache. Profiles stay in the ignored local models directory.
- For the notebooks, install `jupyterlab` and run `jupyter lab FULL-v4.1/notebooks`. The included outputs and explanations are in French.

## Reproducibility

The tests check conformal thresholds, disjoint splits, archived decisions, mask overlap and calibration budgets. They run without raw images. [Reproduction instructions](docs/reproduce.md) cover feature extraction and evaluation.

The public package focuses on v4.1. It retains the v4 engine, its minimal encoder interface and the original feature code. Historical v2/v3 pickle loaders and MVTec comparison screens are omitted. The report documents the wider original research environment.

## Data and attribution

VisA by Zou et al., ECCV 2022, is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [AWS registry](https://registry.opendata.aws/visa/) and [official repository](https://github.com/amazon-science/spot-diff). This release includes split metadata, derived evaluation tables, calibration maps and figures. Local paths were normalized. Raw datasets and pretrained weights are excluded. See [scientific references](FULL-v4.1/reports/BASELINES.md) and [DINOv2](https://github.com/facebookresearch/dinov2) for model provenance.
