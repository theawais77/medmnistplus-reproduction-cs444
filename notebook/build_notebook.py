"""Builds A2_MedMNISTPlus_Reproduction.ipynb from the cell sources below.

Run:  python build_notebook.py
The paper reference numbers are read from paper_reference_medmnistplus.json and
embedded in the notebook so it runs stand-alone on Kaggle / Colab.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
REF = json.loads((HERE / "paper_reference_medmnistplus.json").read_text(encoding="utf-8"))

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# CS-444 Deep Learning, Assignment 2: Reproduction of MedMNIST+ (Doerrich et al., Sci. Rep. 2025)

**Group:** Awais Tahir (232387), Abeera Zainab (232997), Zain ul Abideen (232420). BSCS-VII-B, Air University Islamabad.

**Reproduced paper:** S. Doerrich, F. Di Salvo, J. Brockmann, C. Ledig. *Rethinking model prototyping through the MedMNIST+ dataset collection.* Scientific Reports 15, 7669 (2025). DOI 10.1038/s41598-025-92156-9.
Reference code: https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus (pinned commit `b67b7722c26cc88de622b7c0b1eb5934c7a42832`).

**What this notebook does**
1. Dumps the software/hardware environment.
2. Downloads the official MedMNIST+ splits (`medmnist` package, Zenodo), counts classes, and checks for exact and near duplicates inside and across splits.
3. Reproduces the paper's **end-to-end** training and **k-NN (k=11)** protocols for AlexNet, ResNet-18 and EfficientNet-B4 at 28x28 and 64x64 input resolution, over the paper's three seeds.
4. Runs our **extension** (clearly separated): `resize` (upsample instead of zero-padding, everything else as in the paper) and `improved` (resize + train-only augmentation + label smoothing + 30-epoch cosine schedule, model selected on the official validation split only).
5. Computes ACC and AUC exactly as the paper (MedMNIST evaluator), plus macro precision / recall / F1, confusion matrices, validation accuracy and training curves.
6. Compares every number with the value reported in the paper and writes CSV / JSON / PNG files plus one zip to send back.

**How to run (Kaggle, recommended):** New notebook -> File -> Import notebook -> this file. Settings: Accelerator **GPU T4 x1** (or x2), Internet **On**. First run with `MODE = "smoke"` (about 10-15 min). Then set `MODE = "full"`, choose `PARTS`, and use **Save Version -> Save & Run All (Commit)** so the run continues in the background and the output files are kept. Download `/kaggle/working/<OUT_DIR>.zip` from the Output tab.

**Colab:** Runtime -> Change runtime type -> T4 GPU, then Run all. Set `OUT_ROOT` to a Google Drive folder if you want resume after a disconnect.
""")

code(r"""
# ============================ CONFIGURATION ============================
MODE = "smoke"          # "smoke" (quick end-to-end test) or "full"
# Which experiment groups to run in this session. Split across two sessions if needed:
#   session 1: ["paper", "knn"]          session 2: ["resize", "improved"]
PARTS = ["paper", "knn", "resize", "improved"]

FULL_DATASETS = ["breastmnist", "retinamnist", "dermamnist"]   # add "pneumoniamnist" if time allows
FULL_RESOLUTIONS = [28, 64]
FULL_MODELS = ["alexnet", "resnet18", "efficientnet_b4"]
SEEDS = [9930641, 115149041, 252139603]   # the three seeds used by the paper (config.yaml)

OUT_ROOT = None          # None -> /kaggle/working or ./ ; or e.g. "/content/drive/MyDrive/a2_runs"
EXTRA_RUN_DIRS = []      # optional: folders with runs/*.json from another session, merged in the summary
USE_AMP = True           # fp16 mixed precision on GPU (deviation from the paper, documented)
""")

code(r"""
import os, sys, subprocess, importlib
def _ensure(pkg, spec=None):
    try:
        importlib.import_module(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec or pkg], check=True)
_ensure("medmnist", "medmnist==3.0.2")
_ensure("timm")
""")

code(r"""
import json, time, math, random, hashlib, platform, shutil, zipfile, copy, glob, datetime
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, timm, sklearn, scipy, medmnist
from medmnist import INFO
from medmnist.evaluator import getACC, getAUC
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.neighbors import NearestNeighbors
from timm.scheduler import CosineLRScheduler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CPU_TEST = os.environ.get("NB_CPU_TEST") == "1"     # only used to check the code on a laptop
DEVICE = torch.device("cuda" if torch.cuda.is_available() and not CPU_TEST else "cpu")
AMP = USE_AMP and DEVICE.type == "cuda"

if OUT_ROOT is None:
    OUT_ROOT = "/kaggle/working" if Path("/kaggle/working").exists() else "."
OUT = Path(OUT_ROOT) / ("outputs_smoke" if MODE == "smoke" else "outputs_full")
for sub in ["runs", "histories", "curves", "confusion", "plots", "ckpt", "tables"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
DATA_ROOT = Path(OUT_ROOT) / "medmnist_data"
DATA_ROOT.mkdir(parents=True, exist_ok=True)

if MODE == "smoke":
    DATASETS, RESOLUTIONS, MODELS, RUN_SEEDS = ["breastmnist"], [28], FULL_MODELS, SEEDS[:1]
    EPOCH_CAP = 2
else:
    DATASETS, RESOLUTIONS, MODELS, RUN_SEEDS = FULL_DATASETS, FULL_RESOLUTIONS, FULL_MODELS, SEEDS
    EPOCH_CAP = None
if CPU_TEST:
    MODELS = ["resnet18", "alexnet"]

# ---------------- environment dump ----------------
env = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "mode": MODE, "parts": PARTS, "datasets": DATASETS, "resolutions": RESOLUTIONS, "models": MODELS, "seeds": RUN_SEEDS,
    "python": sys.version, "platform": platform.platform(),
    "torch": torch.__version__, "torchvision": torchvision.__version__, "timm": timm.__version__,
    "medmnist": medmnist.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
    "scipy": scipy.__version__, "pandas": pd.__version__,
    "cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_count": torch.cuda.device_count(), "cpu_count": os.cpu_count(), "amp": AMP,
    "reference_repo": "https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus",
    "reference_commit": "b67b7722c26cc88de622b7c0b1eb5934c7a42832",
}
(OUT / "env.json").write_text(json.dumps(env, indent=2))
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
(OUT / "pip_freeze.txt").write_text(freeze)
print(json.dumps(env, indent=2))
""")

md(r"""
## Values reported in the paper
Hand-transcribed from the authors' benchmark tables (repository `BENCHMARK.md`, commit `b67b772`). Percent, mean and std over the paper's three seeds; k-NN has no std and no AUC.
""")

code("PAPER = json.loads(r'''" + json.dumps(REF) + "''')\n"
     "(OUT / 'paper_reference.json').write_text(json.dumps(PAPER, indent=2))\n"
     "print('datasets with reference values:', [k for k in PAPER if not k.startswith('_')])")

md(r"""
## Data: download, class counts, leakage checks
Official MedMNIST+ train/val/test splits are used unchanged. Images are kept as uint8 on the GPU; all preprocessing happens per batch. Augmentation exists only in the training branch of `make_batch` (`train=True`) and only for the `improved` variant.
Leakage checks: (1) exact duplicates via MD5 of the raw pixel array; (2) near duplicates via a 64-bit average hash (8x8 grey thumbnail), both within and across splits.
""")

code(r"""
def load_split(name, size, split):
    info = INFO[name]
    DataClass = getattr(medmnist, info["python_class"])
    kw = dict(split=split, download=True, root=str(DATA_ROOT))
    if size != 28:
        kw["size"] = size
    ds = DataClass(**kw)
    imgs = np.asarray(ds.imgs)
    if imgs.ndim == 3:                       # grey -> 3 channels (paper: as_rgb=True)
        imgs = np.repeat(imgs[..., None], 3, axis=-1)
    labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)
    if CPU_TEST:
        imgs, labels = imgs[:48], labels[:48]
    return imgs, labels

DATA = {}
rows = []
for name in DATASETS:
    for size in RESOLUTIONS:
        for split in ["train", "val", "test"]:
            x, y = load_split(name, size, split)
            DATA[(name, size, split)] = (x, y)
            counts = np.bincount(y, minlength=len(INFO[name]["label"]))
            for c, n in enumerate(counts):
                rows.append({"dataset": name, "size": size, "split": split, "class_id": c,
                             "class_name": INFO[name]["label"][str(c)], "count": int(n)})
data_summary = pd.DataFrame(rows)
data_summary.to_csv(OUT / "tables" / "data_summary.csv", index=False)
pivot = data_summary[data_summary["size"] == RESOLUTIONS[0]].pivot_table(
    index=["dataset", "class_name"], columns="split", values="count", aggfunc="sum")
print(pivot.to_string())
print("\nSplit sizes:")
print(data_summary.groupby(["dataset", "size", "split"])["count"].sum().unstack().to_string())
""")

code(r"""
def md5s(x):
    return [hashlib.md5(a.tobytes()).hexdigest() for a in x]

def ahash(x):
    g = torch.from_numpy(x).float().mean(-1, keepdim=True).permute(0, 3, 1, 2)
    t = F.adaptive_avg_pool2d(g, 8).flatten(1)
    bits = (t > t.mean(1, keepdim=True)).numpy().astype(np.uint8)
    return [b.tobytes() for b in bits]

leak_rows = []
for name in DATASETS:
    for size in RESOLUTIONS:
        H = {s: md5s(DATA[(name, size, s)][0]) for s in ["train", "val", "test"]}
        A = {s: ahash(DATA[(name, size, s)][0]) for s in ["train", "val", "test"]}
        r = {"dataset": name, "size": size}
        for s in ["train", "val", "test"]:
            r[f"exact_dup_within_{s}"] = len(H[s]) - len(set(H[s]))
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            r[f"exact_{a}_{b}"] = len(set(H[a]) & set(H[b]))
            r[f"ahash_{a}_{b}"] = len(set(A[a]) & set(A[b]))
        # label conflicts among exact duplicates across all splits
        lab = {}
        conflicts = 0
        for s in ["train", "val", "test"]:
            for h, l in zip(H[s], DATA[(name, size, s)][1]):
                if h in lab and lab[h] != l:
                    conflicts += 1
                lab.setdefault(h, l)
        r["exact_dup_label_conflicts"] = conflicts
        leak_rows.append(r)
leak = pd.DataFrame(leak_rows)
leak.to_csv(OUT / "tables" / "leakage_check.csv", index=False)
print(leak.T.to_string())
print("\nNote: ahash collisions are candidates for near duplicates, not proof; exact_* counts are byte-identical images.")
""")

md(r"""
## Models, preprocessing variants and training loop
* **paper**: exactly the reference preprocessing: `ToTensor -> Normalize(model mean/std) -> zero-pad to 224x224` (no augmentation), AdamW lr 1e-4, batch 64, cosine schedule over 100 epochs, early stopping with patience 5 on validation loss, best checkpoint = lowest validation loss, cross-entropy.
* **resize** (extension, ablation): same as `paper` but the image is bilinearly upsampled to 224x224 instead of zero-padded.
* **improved** (extension): resize + train-only augmentation (horizontal flip, rotation +-10 deg, scale 0.9-1.1, translation +-5%, brightness/contrast +-10%) + label smoothing 0.1 + cosine schedule over 30 epochs, patience 10, best checkpoint = highest validation accuracy (official val split; the test split is never used for any choice).
""")

code(r"""
def build_model(arch, num_classes, pretrained=True):
    if arch == "alexnet":
        from torchvision.models import alexnet, AlexNet_Weights
        m = alexnet(weights=AlexNet_Weights.DEFAULT if pretrained else None)
        m.classifier[6] = nn.Linear(4096, num_classes)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        tag = "torchvision AlexNet_Weights.DEFAULT"
    else:
        m = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
        mean, std = m.pretrained_cfg["mean"], m.pretrained_cfg["std"]
        tag = f"timm {m.pretrained_cfg.get('architecture', arch)}.{m.pretrained_cfg.get('tag', '')}"
    return m, mean, std, tag

VARIANTS = {
    "paper":    dict(resize=False, aug=False, ls=0.0, sched_epochs=100, max_epochs=100, patience=5,  select="val_loss"),
    "resize":   dict(resize=True,  aug=False, ls=0.0, sched_epochs=100, max_epochs=100, patience=5,  select="val_loss"),
    "improved": dict(resize=True,  aug=True,  ls=0.1, sched_epochs=30,  max_epochs=30,  patience=10, select="val_acc"),
}

class GPUSet:
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(DEVICE)   # uint8 N,3,H,W
        self.y = torch.from_numpy(y).to(DEVICE)
    def __len__(self):
        return len(self.y)

def augment(x, gen):
    n = x.shape[0]
    dev = x.device
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device="cpu", generator=gen).to(dev)
    flip = (torch.rand(n, generator=gen) < 0.5).to(dev)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    ang = r(-10, 10) * math.pi / 180
    sc = r(0.9, 1.1)
    tx, ty = r(-0.05, 0.05), r(-0.05, 0.05)
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    c = r(0.9, 1.1)[:, None, None, None]
    b = r(-0.1, 0.1)[:, None, None, None]
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m + b).clamp(0, 1)

def make_batch(ds, idx, var, mean_t, std_t, train=False, gen=None):
    x = ds.x[idx].float() / 255.0
    if var["resize"]:
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    if train and var["aug"]:                       # augmentation only ever runs on training batches
        x = augment(x, gen)
    x = (x - mean_t) / std_t
    if not var["resize"]:
        p = max(0, 224 - x.shape[-1])
        if p:
            x = F.pad(x, (p // 2, p - p // 2, p // 2, p - p // 2), value=0.0)   # same order as reference: Normalize, then Pad(0)
    return x, ds.y[idx]

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True        # speed; the reference disables this for non-AlexNet models (documented deviation)

@torch.no_grad()
def predict(model, ds, var, mean_t, std_t, bs=256, criterion=None):
    model.eval()
    probs, losses = [], []
    for i in range(0, len(ds), bs):
        idx = torch.arange(i, min(i + bs, len(ds)), device=DEVICE)
        x, y = make_batch(ds, idx, var, mean_t, std_t, train=False)
        out = model(x).float()          # evaluation always in fp32 (fp16 eval overflowed to NaN for EfficientNet-B4 on Kaggle, Version 1)
        if criterion is not None:
            losses.append(F.cross_entropy(out, y).item())          # val loss = mean of batch means (as reference)
        probs.append(torch.softmax(out, 1).cpu())
    p = torch.cat(probs).numpy()
    if not np.isfinite(p).all():
        raise FloatingPointError(f"non-finite predictions in {int((~np.isfinite(p)).any(1).sum())} samples")
    return p, (float(np.mean(losses)) if losses else None)

def metrics(y, p, task):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"acc": float(getACC(y, p, task)) * 100, "auc": float(getAUC(y, p, task)) * 100,
            "macro_precision": pr * 100, "macro_recall": rc * 100, "macro_f1": f1 * 100,
            "confusion": confusion_matrix(y, pred, labels=list(range(p.shape[1]))).tolist()}
""")

code(r"""
def run_key(name, size, arch, variant, seed):
    return f"{name}_{size}_{arch}_{variant}_s{seed}"

def train_run(name, size, arch, variant, seed):
    key = run_key(name, size, arch, variant, seed)
    out_json = OUT / "runs" / f"{key}.json"
    if out_json.exists():
        print("skip (done):", key); return json.loads(out_json.read_text())
    var = VARIANTS[variant]
    info = INFO[name]; task = info["task"]; nc = len(info["label"])
    set_seed(seed)
    model, mean, std, tag = build_model(arch, nc)
    model = model.to(DEVICE).to(memory_format=torch.channels_last)
    mean_t = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1); std_t = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
    tr, va, te = (GPUSet(*DATA[(name, size, s)]) for s in ["train", "val", "test"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    sched = CosineLRScheduler(opt, t_initial=var["sched_epochs"], cycle_limit=1, t_in_epochs=True)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    crit = nn.CrossEntropyLoss(label_smoothing=var["ls"])
    gen = torch.Generator().manual_seed(seed)
    max_ep = var["max_epochs"] if EPOCH_CAP is None else min(EPOCH_CAP, var["max_epochs"])
    hist, best, best_state, best_ep, no_imp, start_ep = [], None, None, -1, 0, 0
    ck = OUT / "ckpt" / f"{key}.pt"
    if ck.exists():                                   # resume after a disconnect
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        hist, best, best_ep, no_imp, start_ep = s["hist"], s["best"], s["best_ep"], s["no_imp"], s["epoch"] + 1
        best_state = s["best_state"]; gen.set_state(s["gen"]); torch.set_rng_state(s["rng"])
        sched.step(epoch=s["epoch"])
        print(f"resumed {key} at epoch {start_ep}")
    t0 = time.time()
    for ep in range(start_ep, max_ep):
        te0 = time.time(); model.train()
        perm = torch.randperm(len(tr), generator=gen).to(DEVICE)
        tl, correct, nb = 0.0, 0, 0
        for i in range(0, len(tr), 64):
            idx = perm[i:i + 64]
            x, y = make_batch(tr, idx, var, mean_t, std_t, train=True, gen=gen)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                out = model(x); loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1; correct += (out.argmax(1) == y).sum().item()
        sched.step(epoch=ep)                               # same call pattern as reference train.py
        pv, vloss = predict(model, va, var, mean_t, std_t, criterion=crit)
        vacc = float(getACC(va.y.cpu().numpy(), pv, task)) * 100
        h = {"epoch": ep, "train_loss": tl / nb, "train_acc": 100 * correct / len(tr), "val_loss": vloss,
             "val_acc": vacc, "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - te0}
        hist.append(h)
        score = -vloss if var["select"] == "val_loss" else vacc
        if best is None or score > best:
            best, best_ep, no_imp = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        print(f"{key} ep{ep:3d} tl={h['train_loss']:.4f} ta={h['train_acc']:.2f} vl={vloss:.4f} va={vacc:.2f} "
              f"lr={h['lr']:.2e} {h['epoch_time_s']:.1f}s{' *' if best_ep == ep else ''}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "hist": hist,
                    "best": best, "best_ep": best_ep, "no_imp": no_imp, "epoch": ep, "best_state": best_state,
                    "gen": gen.get_state(), "rng": torch.get_rng_state()}, ck)
        if no_imp == var["patience"]:
            print("early stopping"); break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    pv, vloss = predict(model, va, var, mean_t, std_t, criterion=crit)
    pt, tloss = predict(model, te, var, mean_t, std_t, criterion=crit)
    mv = metrics(va.y.cpu().numpy(), pv, task); mt = metrics(te.y.cpu().numpy(), pt, task)
    res = {"key": key, "dataset": name, "size": size, "arch": arch, "variant": variant, "procedure": "endToEnd",
           "seed": seed, "weights": tag, "n_params": sum(p.numel() for p in model.parameters()),
           "epochs_run": len(hist), "best_epoch": best_ep, "train_time_s": train_time, "amp": AMP,
           "epoch_cap": EPOCH_CAP, "val_loss_best": vloss,
           "val_acc": mv["acc"], "val_auc": mv["auc"], "val_macro_f1": mv["macro_f1"],
           "test_acc": mt["acc"], "test_auc": mt["auc"], "test_macro_precision": mt["macro_precision"],
           "test_macro_recall": mt["macro_recall"], "test_macro_f1": mt["macro_f1"], "test_confusion": mt["confusion"],
           "train_acc_last": hist[-1]["train_acc"], "gpu": env["gpu"]}
    pd.DataFrame(hist).to_csv(OUT / "histories" / f"{key}.csv", index=False)
    out_json.write_text(json.dumps(res, indent=1))
    ck.unlink(missing_ok=True)
    del model, opt; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    print(f"DONE {key}: test ACC {mt['acc']:.2f} AUC {mt['auc']:.2f} F1 {mt['macro_f1']:.2f} | val ACC {mv['acc']:.2f} | {train_time/60:.1f} min")
    return res
""")

code(r"""
@torch.no_grad()
def embed(model, arch, ds, var, mean_t, std_t, bs=256):
    model.eval(); outs = []
    for i in range(0, len(ds), bs):
        idx = torch.arange(i, min(i + bs, len(ds)), device=DEVICE)
        x, _ = make_batch(ds, idx, var, mean_t, std_t, train=False)
        if arch == "alexnet":
            o = model(x)                                         # classifier truncated to fc7+ReLU (as reference)
        else:
            o = model.forward_head(model.forward_features(x), pre_logits=True)
        outs.append(o.reshape(o.shape[0], -1).float().cpu())
    return torch.cat(outs).numpy()

def knn_run(name, size, arch):
    key = f"{name}_{size}_{arch}_knn"
    out_json = OUT / "runs" / f"{key}.json"
    if out_json.exists():
        print("skip (done):", key); return json.loads(out_json.read_text())
    info = INFO[name]; nc = len(info["label"]); task = info["task"]
    set_seed(SEEDS[0])
    model, mean, std, tag = build_model(arch, nc)
    if arch == "alexnet":
        model.classifier = nn.Sequential(*[model.classifier[i] for i in range(6)])
    model = model.to(DEVICE)
    mean_t = torch.tensor(mean, device=DEVICE).view(1, 3, 1, 1); std_t = torch.tensor(std, device=DEVICE).view(1, 3, 1, 1)
    var = VARIANTS["paper"]
    tr, va, te = (GPUSet(*DATA[(name, size, s)]) for s in ["train", "val", "test"])
    t0 = time.time()
    etr = embed(model, arch, tr, var, mean_t, std_t)               # fp32, no AMP: deterministic features
    nbrs = NearestNeighbors(n_neighbors=11, algorithm="ball_tree").fit(etr)
    ytr = tr.y.cpu().numpy()
    out = {}
    for sname, ds in [("val", va), ("test", te)]:
        _, ind = nbrs.kneighbors(embed(model, arch, ds, var, mean_t, std_t))
        pred = np.array([np.bincount(ytr[r], minlength=nc).argmax() for r in ind])   # majority vote, ties -> lowest label (= scipy.stats.mode)
        y = ds.y.cpu().numpy()
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        out[sname] = {"acc": float((pred == y).mean() * 100), "macro_precision": pr * 100, "macro_recall": rc * 100,
                      "macro_f1": f1 * 100, "confusion": confusion_matrix(y, pred, labels=list(range(nc))).tolist()}
    res = {"key": key, "dataset": name, "size": size, "arch": arch, "variant": "paper", "procedure": "kNN", "seed": None,
           "weights": tag, "val_acc": out["val"]["acc"], "test_acc": out["test"]["acc"], "test_auc": None,
           "test_macro_precision": out["test"]["macro_precision"], "test_macro_recall": out["test"]["macro_recall"],
           "test_macro_f1": out["test"]["macro_f1"], "test_confusion": out["test"]["confusion"],
           "train_time_s": time.time() - t0, "gpu": env["gpu"]}
    out_json.write_text(json.dumps(res, indent=1))
    print(f"DONE {key}: test ACC {res['test_acc']:.2f} (paper {PAPER.get(name, {}).get('kNN', {}).get(arch, {}).get(str(size), {}).get('acc', [None])[0]})")
    return res
""")

md(r"""
## Throughput benchmark and projected time
Measures training and inference images/second for each model at the 224x224 network input, then projects the time of the planned runs. Epoch counts for the projection are assumptions (paper/resize: 12 epochs on average because of early stopping with patience 5; improved: 30), printed so they can be checked against the real `epochs_run` afterwards.
""")

code(r"""
def throughput(arch, nc=7, steps=8):
    model, mean, std, _ = build_model(arch, nc)
    model = model.to(DEVICE).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    bs = 64 if DEVICE.type == "cuda" else 8
    x = torch.randn(bs, 3, 224, 224, device=DEVICE).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, nc, (bs,), device=DEVICE)
    def step():
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    model.train()
    for _ in range(3): step()
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(steps): step()
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    tr_ips = steps * bs / (time.time() - t)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        for _ in range(2): model(x)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps): model(x)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
    ev_ips = steps * bs / (time.time() - t)
    del model, opt; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    return tr_ips, ev_ips

TP = {a: throughput(a) for a in FULL_MODELS if a in MODELS or not CPU_TEST}
tp_df = pd.DataFrame([{"arch": a, "train_img_per_s": v[0], "eval_img_per_s": v[1]} for a, v in TP.items()])
tp_df.to_csv(OUT / "tables" / "throughput.csv", index=False)
print(tp_df.to_string(index=False))

EP_ASSUMED = {"paper": 12, "resize": 12, "improved": 30}
def project(datasets, sizes, models, seeds, parts, ep=EP_ASSUMED):
    tot = 0.0; rows = []
    for name in datasets:
        ntr = INFO[name]["n_samples"]["train"]; nev = INFO[name]["n_samples"]["val"]
        nte = INFO[name]["n_samples"]["test"]
        for a in models:
            tri, evi = TP[a]
            for v in [p for p in parts if p in VARIANTS]:
                sec = len(sizes) * len(seeds) * (ep[v] * (ntr / tri + nev / evi) + (nev + nte) / evi)
                rows.append({"dataset": name, "arch": a, "variant": v, "minutes": sec / 60}); tot += sec
            if "knn" in parts:
                sec = len(sizes) * (ntr + nev + nte) / evi * 2
                rows.append({"dataset": name, "arch": a, "variant": "knn", "minutes": sec / 60}); tot += sec
    return tot / 3600, pd.DataFrame(rows)

hrs, proj = project(FULL_DATASETS, FULL_RESOLUTIONS, [m for m in FULL_MODELS if m in TP], SEEDS, PARTS)
proj.to_csv(OUT / "tables" / "projected_time_full.csv", index=False)
print(proj.groupby(["arch", "variant"])["minutes"].sum().round(1).to_string())
print(f"\nPROJECTED GPU TIME for MODE='full' with PARTS={PARTS}: {hrs:.2f} h (assumed epochs {EP_ASSUMED}; excludes downloads)")
ep_now = EP_ASSUMED if EPOCH_CAP is None else {k: min(EPOCH_CAP, v) for k, v in EP_ASSUMED.items()}
h2, _ = project(DATASETS, RESOLUTIONS, [m for m in MODELS if m in TP], RUN_SEEDS, PARTS, ep_now)
print(f"Projected GPU time for this session (MODE='{MODE}'): {h2*60:.1f} min")
""")

md("## Run all planned experiments (resumable: finished runs are skipped, an interrupted run resumes from its last epoch)")

code(r"""
T_START = time.time()
FAILURES = []
plan = []
for name in DATASETS:
    for size in RESOLUTIONS:
        for arch in MODELS:
            if "knn" in PARTS:
                plan.append(("knn", name, size, arch, None))
            for variant in ["paper", "resize", "improved"]:
                if variant in PARTS:
                    for seed in RUN_SEEDS:
                        plan.append((variant, name, size, arch, seed))
print(f"{len(plan)} runs planned")
for i, (variant, name, size, arch, seed) in enumerate(plan):
    print(f"\n===== [{i+1}/{len(plan)}] {variant} {name} {size} {arch} {seed} | elapsed {(time.time()-T_START)/60:.1f} min =====")
    try:
        if variant == "knn":
            knn_run(name, size, arch)
        else:
            train_run(name, size, arch, variant, seed)
    except Exception as ex:                       # record the failure and keep going; failures are reported, not hidden
        import traceback; traceback.print_exc()
        FAILURES.append({"variant": variant, "dataset": name, "size": size, "arch": arch, "seed": seed, "error": repr(ex)})
        pd.DataFrame(FAILURES).to_csv(OUT / "tables" / "failures.csv", index=False)
        if DEVICE.type == "cuda": torch.cuda.empty_cache()
print(f"\nAll planned runs finished in {(time.time()-T_START)/60:.1f} min; failed runs: {len(FAILURES)}")
if FAILURES: print(pd.DataFrame(FAILURES).to_string())
""")

md(r"""
## Results tables and comparison with the paper
`diff_pp` = this work minus the value reported in the paper, in percentage points. Welch t-test from summary statistics (n=3 vs n=3) is given only as an indication; with three seeds it has little power.
""")

code(r"""
from scipy import stats as st
run_files = sorted(glob.glob(str(OUT / "runs" / "*.json")))
for d in EXTRA_RUN_DIRS:
    run_files += sorted(glob.glob(str(Path(d) / "*.json")))
R = pd.DataFrame([json.loads(Path(f).read_text()) for f in run_files]).drop_duplicates("key")
R.drop(columns=["test_confusion"], errors="ignore").to_csv(OUT / "tables" / "results_all_runs.csv", index=False)
print(len(R), "runs loaded")

def paper_val(name, proc, arch, size, metric):
    try:
        return PAPER[name][proc][arch][str(size)][metric]
    except KeyError:
        return [None, None]

e2e = R[R.procedure == "endToEnd"]
agg = (e2e.groupby(["dataset", "size", "arch", "variant"])
          .agg(n=("seed", "count"), test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
               test_auc_mean=("test_auc", "mean"), test_auc_std=("test_auc", "std"),
               test_f1_mean=("test_macro_f1", "mean"), test_f1_std=("test_macro_f1", "std"),
               test_prec_mean=("test_macro_precision", "mean"), test_rec_mean=("test_macro_recall", "mean"),
               val_acc_mean=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
               epochs_mean=("epochs_run", "mean"), minutes_mean=("train_time_s", lambda s: s.mean() / 60))
          .reset_index())
rows = []
for _, r in agg.iterrows():
    pa, ps = paper_val(r.dataset, "endToEnd", r.arch, r["size"], "acc")
    ua, us = paper_val(r.dataset, "endToEnd", r.arch, r["size"], "auc")
    d = r.to_dict()
    d.update({"paper_acc_mean": pa, "paper_acc_std": ps, "paper_auc_mean": ua, "paper_auc_std": us,
              "diff_acc_pp": (r.test_acc_mean - pa) if pa is not None else None,
              "diff_auc_pp": (r.test_auc_mean - ua) if ua is not None else None})
    if pa is not None and r.n >= 2 and ps is not None:
        t = st.ttest_ind_from_stats(r.test_acc_mean, r.test_acc_std, r.n, pa, max(ps, 1e-6), 3, equal_var=False)
        d["welch_p_acc_vs_paper"] = t.pvalue
    rows.append(d)
S = pd.DataFrame(rows)
S.to_csv(OUT / "tables" / "summary_endToEnd_vs_paper.csv", index=False)

# paired comparison (same seeds) of extension variants against our own reproduction
pair_rows = []
for (name, size, arch), g in e2e.groupby(["dataset", "size", "arch"]):
    base = g[g.variant == "paper"].set_index("seed")
    for v in ["resize", "improved"]:
        o = g[g.variant == v].set_index("seed")
        common = sorted(set(base.index) & set(o.index))
        if not common:
            continue
        diff = o.loc[common, "test_acc"].values - base.loc[common, "test_acc"].values
        p = st.ttest_rel(o.loc[common, "test_acc"], base.loc[common, "test_acc"]).pvalue if len(common) >= 2 else None
        pair_rows.append({"dataset": name, "size": size, "arch": arch, "variant": v, "n_seeds": len(common),
                          "ours_paper_variant_acc": base.loc[common, "test_acc"].mean(), "variant_acc": o.loc[common, "test_acc"].mean(),
                          "gain_pp_mean": diff.mean(), "gain_pp_std": diff.std(ddof=1) if len(diff) > 1 else None,
                          "paired_t_p": p, "seeds_improved": int((diff > 0).sum())})
P = pd.DataFrame(pair_rows)
P.to_csv(OUT / "tables" / "extension_vs_reproduction_paired.csv", index=False)

K = R[R.procedure == "kNN"].copy()
if len(K):
    K["paper_acc"] = [paper_val(r.dataset, "kNN", r.arch, r["size"], "acc")[0] for _, r in K.iterrows()]
    K["diff_acc_pp"] = K["test_acc"] - K["paper_acc"]
    K.drop(columns=["test_confusion"], errors="ignore").to_csv(OUT / "tables" / "summary_kNN_vs_paper.csv", index=False)

pd.set_option("display.width", 250)
fmt = lambda m, s: f"{m:.2f} ± {s:.2f}" if pd.notna(s) else f"{m:.2f}"
if len(S):
    show = S.copy()
    show["test ACC (this work)"] = [fmt(m, s) for m, s in zip(show.test_acc_mean, show.test_acc_std)]
    show["test ACC (reported)"] = [fmt(m, s) if m is not None else "-" for m, s in zip(show.paper_acc_mean, show.paper_acc_std)]
    show["test AUC (this work)"] = [fmt(m, s) for m, s in zip(show.test_auc_mean, show.test_auc_std)]
    show["macro F1"] = [fmt(m, s) for m, s in zip(show.test_f1_mean, show.test_f1_std)]
    show["val ACC"] = [fmt(m, s) for m, s in zip(show.val_acc_mean, show.val_acc_std)]
    print(show[["dataset", "size", "arch", "variant", "n", "test ACC (this work)", "test ACC (reported)", "diff_acc_pp",
                "test AUC (this work)", "diff_auc_pp", "macro F1", "val ACC", "epochs_mean"]].round(2).to_string(index=False))
if len(P):
    print("\nExtension vs our reproduction (paired by seed):")
    print(P.round(3).to_string(index=False))
if len(K):
    print("\nk-NN:")
    print(K[["dataset", "size", "arch", "test_acc", "paper_acc", "diff_acc_pp", "val_acc", "test_macro_f1"]].round(2).to_string(index=False))
""")

md("## Figures: training curves, confusion matrices, comparison with the paper")

code(r"""
# training / validation curves (first seed of every configuration)
for (name, size, arch, variant), g in e2e.groupby(["dataset", "size", "arch", "variant"]):
    r = g.sort_values("seed").iloc[0]
    hp = OUT / "histories" / f"{r.key}.csv"
    if not hp.exists():
        continue
    h = pd.read_csv(hp)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val")
    ax[0].axvline(r.best_epoch, ls="--", c="grey", lw=0.8); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="val")
    ax[1].axvline(r.best_epoch, ls="--", c="grey", lw=0.8); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy (%)"); ax[1].legend()
    fig.suptitle(f"{name} {size}px {arch} [{variant}] seed {r.seed} (dashed = selected epoch)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "curves" / f"{r.key}.png", dpi=130); plt.close(fig)

# confusion matrices (test split, first seed)
for _, r in R.iterrows():
    if r.procedure == "endToEnd" and int(r.seed) != SEEDS[0]:
        continue
    cm = np.array(r.test_confusion)
    labels = [INFO[r.dataset]["label"][str(i)][:18] for i in range(cm.shape[0])]
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(labels), 0.8 + 0.5 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(r.key, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "confusion" / f"{r.key}.png", dpi=130); plt.close(fig)

# reproduced vs reported (end-to-end, paper preprocessing) and extension variants
if len(S):
    for name in S.dataset.unique():
        sub = S[S.dataset == name]
        cfgs = sorted({(a, s) for a, s in zip(sub.arch, sub["size"])}, key=lambda t: (t[1], t[0]))
        xs = np.arange(len(cfgs)); w = 0.2
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(cfgs)), 3.6))
        def get(v, col):
            out = []
            for a, s in cfgs:
                m = sub[(sub.arch == a) & (sub["size"] == s) & (sub.variant == v)]
                out.append(m[col].values[0] if len(m) else np.nan)
            return np.array(out, dtype=float)
        ref = np.array([paper_val(name, "endToEnd", a, s, "acc")[0] or np.nan for a, s in cfgs], dtype=float)
        refs = np.array([paper_val(name, "endToEnd", a, s, "acc")[1] or 0 for a, s in cfgs], dtype=float)
        ax.bar(xs - 1.5 * w, ref, w, yerr=refs, label="reported in paper", color="#9e9e9e", capsize=2)
        for k, (v, c) in enumerate([("paper", "#1f77b4"), ("resize", "#ff7f0e"), ("improved", "#2ca02c")]):
            ax.bar(xs + (k - 0.5) * w, get(v, "test_acc_mean"), w, yerr=np.nan_to_num(get(v, "test_acc_std")),
                   label={"paper": "this work: reproduction", "resize": "this work: resize", "improved": "this work: improved"}[v], color=c, capsize=2)
        ax.set_xticks(xs); ax.set_xticklabels([f"{a}\n{s}px" for a, s in cfgs], fontsize=8)
        lo = np.nanmin(np.concatenate([ref, get("paper", "test_acc_mean")])) - 10
        ax.set_ylim(max(0, lo), 100); ax.set_ylabel("test accuracy (%)"); ax.set_title(f"{name}: test accuracy, mean ± std over seeds")
        ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(OUT / "plots" / f"compare_{name}.png", dpi=150); plt.close(fig)

    rep = S[S.variant == "paper"].dropna(subset=["diff_acc_pp"])
    if len(rep):
        fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(rep)), 3.4))
        lab = [f"{d[:6]}-{a[:6]}-{s}" for d, a, s in zip(rep.dataset, rep.arch, rep["size"])]
        ax.bar(range(len(rep)), rep.diff_acc_pp, color=["#2ca02c" if v >= 0 else "#d62728" for v in rep.diff_acc_pp])
        ax.axhline(0, c="black", lw=0.8); ax.set_xticks(range(len(rep))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("this work − reported (pp)"); ax.set_title("Reproduction gap, end-to-end test accuracy")
        fig.tight_layout(); fig.savefig(OUT / "plots" / "reproduction_gap_pp.png", dpi=150); plt.close(fig)
print("figures written to", OUT)
""")

code(r"""
summary = {"env": env, "n_runs": int(len(R)), "parts": PARTS, "mode": MODE,
           "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2))
shutil.rmtree(OUT / "ckpt", ignore_errors=True)
zpath = Path(OUT_ROOT) / f"{OUT.name}_{'-'.join(PARTS)}.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(OUT.parent))
print("ZIP:", zpath, f"{zpath.stat().st_size/1e6:.2f} MB")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "A2_MedMNISTPlus_Reproduction.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
