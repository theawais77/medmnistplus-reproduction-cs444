# Reproducing MedMNIST+ baselines (CS-444 Deep Learning, Assignment 2)

Group 5, BSCS-VII-B (Shift-II), Air University, Islamabad: Awais Tahir (232387), Abeera Zainab (232997), Zain ul Abideen (232420). Instructor: Mr. Qadeer Yasin.

This repository reproduces part of the following paper and adds one extension:

> S. Doerrich, F. Di Salvo, J. Brockmann, C. Ledig, "Rethinking model prototyping through the MedMNIST+ dataset collection," *Scientific Reports* 15, 7669 (2025). doi:10.1038/s41598-025-92156-9.
> Reference code: https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus (commit b67b772).

**Scope:**
- Datasets: BreastMNIST, RetinaMNIST and DermaMNIST at 28 and 64 px.
- Models: AlexNet, ResNet-18 and EfficientNet-B4.
- Evaluation: end-to-end training with the paper's 3 seeds, plus k-NN (k = 11).
- Extension variants:
  - `resize`: bilinear resize to 224 instead of zero-padding.
  - `improved`: resize, augmentation and label smoothing.

## Layout

| Path | Content |
|---|---|
| `notebook/A2_MedMNISTPlus_Reproduction.ipynb` | The notebook that runs everything (Kaggle/Colab GPU). |
| `notebook/build_notebook.py` | Generates the notebook. Run `python build_notebook.py`. |
| `notebook/paper_reference_medmnistplus.json` | Values reported in the paper, transcribed from the reference repository's result tables. |
| `notebook/RUN_INSTRUCTIONS.md` | How to run the notebook on Kaggle. |
| `executed/` | The two executed Kaggle notebooks, with full logs (session 1: `paper`, `knn`, `resize`; session 2: `improved`). |
| `outputs/` | Raw outputs of both sessions: one JSON file per run, per-epoch histories, confusion matrices, `env.json`, `pip_freeze.txt`. |
| `report/` | LaTeX report source. `make_tables.py` regenerates every table, number and figure from `outputs/`. |

## Reproduce the tables from the outputs

```bash
cd outputs && unzip -o outputs_full_paper-knn-resize.zip -d A && unzip -o outputs_full_improved.zip -d B && cd ..
cd report && python make_tables.py ../outputs/A/outputs_full ../outputs/B/outputs_full
# compile report.tex with XeLaTeX (or Tectonic)
```

## Re-run the experiments

Open `notebook/A2_MedMNISTPlus_Reproduction.ipynb` on Kaggle with a GPU (T4 x2), and set `MODE = "full"`.
- Session 1: `PARTS = ["paper", "knn", "resize"]`, about 3 h.
- Session 2: `PARTS = ["improved"]`, about 4 h.

GPU nondeterminism (`cudnn.benchmark`, mixed-precision training) makes end-to-end values differ slightly between runs with the same seed. The k-NN values are deterministic.

## Data and licences

MedMNIST+ (Yang et al., Zenodo 10519652; MedMNIST v2, *Scientific Data* 2023) is downloaded by the `medmnist` package. BreastMNIST and RetinaMNIST are CC BY 4.0; DermaMNIST is CC BY-NC 4.0. The reproduced paper and its code are the work of their authors (code licence: Apache-2.0).
