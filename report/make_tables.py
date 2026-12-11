"""Generate every number-bearing LaTeX fragment of the A2 report from the notebook outputs.

Usage:  python make_tables.py <outputs_dir> [<outputs_dir> ...]
Each <outputs_dir> is an extracted 'outputs_full' (or 'outputs_smoke') folder from one Kaggle/Colab session.
Writes report/gen/*.tex, report/gen/numbers.tex (macros used in the prose), report/gen/merged_*.csv and copies figures to report/figs/.
Nothing in the report's results sections is typed by hand: all values come from runs/*.json and tables/*.csv.
"""
import json, sys, shutil, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st

HERE = Path(__file__).parent
GEN = HERE / "gen"; FIG = HERE / "figs"
GEN.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
PAPER = json.loads((HERE.parent / "paper_reference_medmnistplus.json").read_text(encoding="utf-8"))
ARCH = {"alexnet": "AlexNet", "resnet18": "ResNet-18", "efficientnet_b4": "EfficientNet-B4"}
DS = {"breastmnist": "BreastMNIST", "retinamnist": "RetinaMNIST", "dermamnist": "DermaMNIST", "pneumoniamnist": "PneumoniaMNIST"}
ORDER_A = list(ARCH); ORDER_D = list(DS)

dirs = [Path(d) for d in sys.argv[1:]]
assert dirs, "give at least one outputs directory"

# ---------------- load ----------------
runs, envs, datas, leaks = [], [], [], []
for d in dirs:
    for f in sorted((d / "runs").glob("*.json")):
        r = json.loads(f.read_text()); r["_src"] = d.name; runs.append(r)
    envs.append(json.loads((d / "env.json").read_text()))
    if (d / "tables" / "data_summary.csv").exists():
        datas.append(pd.read_csv(d / "tables" / "data_summary.csv"))
    if (d / "tables" / "leakage_check.csv").exists():
        leaks.append(pd.read_csv(d / "tables" / "leakage_check.csv"))
R = pd.DataFrame(runs).drop_duplicates("key")
R.drop(columns=["test_confusion"], errors="ignore").to_csv(GEN / "merged_runs.csv", index=False)
DATA = pd.concat(datas).drop_duplicates()
LEAK = pd.concat(leaks).drop_duplicates(subset=["dataset", "size"])
E = R[R.procedure == "endToEnd"].copy(); K = R[R.procedure == "kNN"].copy()
print(f"{len(R)} runs ({len(E)} end-to-end, {len(K)} k-NN) from {[d.name for d in dirs]}")

def pv(ds, proc, arch, size, m):
    try:
        return PAPER[ds][proc][arch][str(size)][m]
    except KeyError:
        return [None, None]

def f2(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"

def pm(m, s):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "--"
    return f"{m:.2f}" if s is None or (isinstance(s, float) and math.isnan(s)) else f"{m:.2f} $\\pm$ {s:.2f}"

def sgn(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return "0.00" if abs(x) < 0.005 else f"{x:+.2f}"

def W(name, s):
    (GEN / name).write_text(s, encoding="utf-8")

macros = {}
def M(name, val):
    macros[name] = val

# ---------------- parameter counts ----------------
for a in ORDER_A:
    sub = E[E.arch == a]
    if len(sub) and "n_params" in sub:
        lo, hi = sub.n_params.min() / 1e6, sub.n_params.max() / 1e6
        W(f"params_{a}.tex", f"{lo:.2f}M" if abs(hi - lo) < 0.005 else f"{lo:.2f}--{hi:.2f}M")
    else:
        W(f"params_{a}.tex", "--")

# ---------------- data table ----------------
size0 = sorted(DATA["size"].unique())[0]
d0 = DATA[DATA["size"] == size0]
lines = ["\\begin{longtable}{p{2.6cm}p{6.6cm}rrrr}",
         f"\\caption{{Class counts per official split (computed from the downloaded {size0}$\\times${size0} arrays; the 64$\\times$64 files have identical counts).}}\\label{{tab:data}}\\\\\\toprule",
         "\\thead{Dataset} & \\thead{Class} & \\thead{Train} & \\thead{Val} & \\thead{Test} & \\thead{Total}\\\\\\midrule\\endfirsthead\\toprule \\thead{Dataset} & \\thead{Class} & \\thead{Train} & \\thead{Val} & \\thead{Test} & \\thead{Total}\\\\\\midrule\\endhead"]
for ds in [x for x in ORDER_D if x in set(d0.dataset)]:
    p = d0[d0.dataset == ds].pivot_table(index=["class_id", "class_name"], columns="split", values="count", aggfunc="sum").reset_index()
    first = True
    for _, r in p.iterrows():
        tot = int(r.train + r.val + r.test)
        name = str(r.class_name).replace("&", "\\&").replace("_", "\\_")
        lines.append(f"{DS[ds] if first else ''} & {name} & {int(r.train)} & {int(r.val)} & {int(r.test)} & {tot}\\\\"); first = False
    lines.append(f" & \\textit{{total}} & {int(p.train.sum())} & {int(p.val.sum())} & {int(p.test.sum())} & {int(p.train.sum()+p.val.sum()+p.test.sum())}\\\\\\midrule")
    M(f"n{ds}", f"{int(p.train.sum()+p.val.sum()+p.test.sum()):,}".replace(",", "{,}"))
    maj = p.assign(t=p.train + p.val + p.test).sort_values("t").iloc[-1]
    M(f"maj{ds}", f"{100 * maj.test / p.test.sum():.2f}")   # majority-class share of the test split
lines[-1] = lines[-1].replace("\\midrule", "\\bottomrule")
lines.append("\\end{longtable}")
W("data_table.tex", "\n".join(lines))

# ---------------- leakage table ----------------
L = ["\\begin{table}[H]\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\caption{Duplicate checks on the official splits (\\texttt{tables/leakage\\_check.csv}). ``Exact'' = byte-identical pixel arrays; ``aHash'' = identical 64-bit average hash, a candidate near-duplicate only.}\\label{tab:leak}",
     "\\begin{tabular}{p{2.3cm}r*{7}{>{\\raggedleft\\arraybackslash}p{1.45cm}}}\\toprule", "\\thead{Dataset} & \\thead{px} & \\thead{Exact, within split} & \\thead{Exact, train--val} & \\thead{Exact, train--test} & \\thead{Exact, val--test} & \\thead{Label conflicts} & \\thead{aHash, train--test} & \\thead{aHash, val--test}\\\\\\midrule"]
for _, r in LEAK.sort_values(["dataset", "size"]).iterrows():
    within = int(r.exact_dup_within_train + r.exact_dup_within_val + r.exact_dup_within_test)
    L.append(f"{DS.get(r.dataset, r.dataset)} & {r['size']} & {within} & {int(r.exact_train_val)} & {int(r.exact_train_test)} & {int(r.exact_val_test)} & {int(r.exact_dup_label_conflicts)} & {int(r.ahash_train_test)} & {int(r.ahash_val_test)}\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]
W("leak_table.tex", "\n".join(L))

# ---------------- environment table ----------------
keys = ["gpu", "gpu_count", "python", "torch", "torchvision", "timm", "medmnist", "numpy", "sklearn", "scipy", "cuda", "cudnn", "amp", "parts", "timestamp_utc"]
Et = ["\\begin{table}[H]\\centering\\small", "\\caption{Software and hardware of each execution session (from \\texttt{env.json}; full package list in \\texttt{pip\\_freeze.txt}).}\\label{tab:env}",
      "\\begin{tabular}{l" + "p{5.6cm}" * len(envs) + "}\\toprule", "\\thead{Item} & " + " & ".join(f"\\thead{{Session {i+1}}}" for i in range(len(envs))) + "\\\\\\midrule"]
for k in keys:
    vals = []
    for e in envs:
        v = e.get(k)
        v = ", ".join(v) if isinstance(v, list) else str(v)
        if k == "python":
            v = v.split(" ")[0]
        vals.append(v.replace("_", "\\_"))
    Et.append(f"\\texttt{{{k.replace('_', chr(92)+'_')}}} & " + " & ".join(vals) + "\\\\")
Et += ["\\bottomrule\\end{tabular}\\end{table}"]
W("env_table.tex", "\n".join(Et))

# ---------------- end-to-end aggregation ----------------
agg = (E.groupby(["dataset", "size", "arch", "variant"])
         .agg(n=("seed", "count"), acc=("test_acc", "mean"), acc_s=("test_acc", "std"), auc=("test_auc", "mean"), auc_s=("test_auc", "std"),
              f1=("test_macro_f1", "mean"), f1_s=("test_macro_f1", "std"), prec=("test_macro_precision", "mean"), rec=("test_macro_recall", "mean"),
              vacc=("val_acc", "mean"), vacc_s=("val_acc", "std"), ep=("epochs_run", "mean"), best_ep=("best_epoch", "mean"),
              mins=("train_time_s", lambda s: s.sum() / 60), tracc=("train_acc_last", "mean"))
         .reset_index())
agg["p_acc"] = [pv(r.dataset, "endToEnd", r.arch, r["size"], "acc")[0] for _, r in agg.iterrows()]
agg["p_acc_s"] = [pv(r.dataset, "endToEnd", r.arch, r["size"], "acc")[1] for _, r in agg.iterrows()]
agg["p_auc"] = [pv(r.dataset, "endToEnd", r.arch, r["size"], "auc")[0] for _, r in agg.iterrows()]
agg["p_auc_s"] = [pv(r.dataset, "endToEnd", r.arch, r["size"], "auc")[1] for _, r in agg.iterrows()]
agg["d_acc"] = agg.acc - agg.p_acc.astype(float); agg["d_auc"] = agg.auc - agg.p_auc.astype(float)
agg["welch_p"] = [st.ttest_ind_from_stats(r.acc, r.acc_s, r.n, r.p_acc, max(r.p_acc_s, 1e-6), 3, equal_var=False).pvalue
                  if r.n >= 2 and r.p_acc is not None else np.nan for _, r in agg.iterrows()]
agg.to_csv(GEN / "merged_endToEnd_summary.csv", index=False)

def sortkey(df):
    return df.assign(_d=df.dataset.map(ORDER_D.index), _a=df.arch.map(ORDER_A.index)).sort_values(["_d", "size", "_a"])

rep = sortkey(agg[agg.variant == "paper"])
hdr = "\\thead{px} & \\thead{Model} & \\thead{n} & \\thead{ACC this work} & \\thead{ACC reported} & \\thead{$\\Delta$ACC} & \\thead{AUC this work} & \\thead{AUC reported} & \\thead{$\\Delta$AUC} & \\thead{macro F1} & \\thead{Val ACC}\\\\\\midrule"
T = []
for k, ds in enumerate([x for x in ORDER_D if x in set(rep.dataset)]):
    cap = (f"{DS[ds]}, end-to-end training with the paper's protocol: test metrics of this work (mean $\\pm$ std over n seeds) and values reported in \\cite{{doerrich2025}}. $\\Delta$ = this work $-$ reported (percentage points). Macro F1 is not reported in the paper. Val ACC = validation accuracy of the selected checkpoint."
           if k == 0 else f"{DS[ds]}, end-to-end training with the paper's protocol (columns as in Table~\\ref{{tab:repro}}).")
    T += ["\\begin{table}[H]\\centering\\small", f"\\caption{{{cap}}}" + ("\\label{tab:repro}" if k == 0 else ""),
          "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{rlrrrrrrrrr}\\toprule", hdr]
    for _, r in rep[rep.dataset == ds].iterrows():
        T.append(f"{r['size']} & {ARCH[r.arch]} & {r.n} & {pm(r.acc, r.acc_s)} & {pm(r.p_acc, r.p_acc_s)} & {sgn(r.d_acc)} & {pm(r.auc, r.auc_s)} & {pm(r.p_auc, r.p_auc_s)} & {sgn(r.d_auc)} & {pm(r.f1, r.f1_s)} & {pm(r.vacc, r.vacc_s)}\\\\")
    T += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
W("repro_table.tex", "\n".join(T))

if len(rep):
    M("nRepCells", str(len(rep)))
    M("meanAbsDacc", f"{rep.d_acc.abs().mean():.2f}")
    M("medAbsDacc", f"{rep.d_acc.abs().median():.2f}")
    M("maxAbsDacc", f"{rep.d_acc.abs().max():.2f}")
    worst = rep.loc[rep.d_acc.abs().idxmax()]
    M("worstCell", f"{DS[worst.dataset]} {worst['size']}px {ARCH[worst.arch]}")
    M("nWithinTwoSd", str(int((rep.d_acc.abs() <= 2 * np.sqrt(rep.acc_s.fillna(0) ** 2 + rep.p_acc_s.astype(float) ** 2)).sum())))
    M("nWithinOnePp", str(int((rep.d_acc.abs() <= 1).sum())))
    M("nAbove", str(int((rep.d_acc > 0).sum()))); M("nBelow", str(int((rep.d_acc < 0).sum())))
    M("nWelchSig", str(int((rep.welch_p < 0.05).sum())))
    M("meanDacc", f"{rep.d_acc.mean():+.2f}"); M("meanDauc", f"{rep.d_auc.mean():+.2f}")

# ---------------- k-NN ----------------
if len(K):
    K["p_acc"] = [pv(r.dataset, "kNN", r.arch, r["size"], "acc")[0] for _, r in K.iterrows()]
    K["d_acc"] = K.test_acc - K.p_acc.astype(float)
    K = sortkey(K); K.drop(columns=["test_confusion"], errors="ignore").to_csv(GEN / "merged_knn.csv", index=False)
    T = ["\\begin{table}[H]\\centering\\footnotesize", "\\caption{k-NN ($k=11$) on frozen ImageNet features. k-NN has no training randomness, so the paper reports one value without std. $\\Delta$ = this work $-$ reported (pp).}\\label{tab:knn}",
         "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lrlrrrrr}\\toprule", "\\thead{Dataset} & \\thead{px} & \\thead{Model} & \\thead{ACC this work} & \\thead{ACC reported} & \\thead{$\\Delta$} & \\thead{macro F1} & \\thead{Val ACC}\\\\\\midrule"]
    for _, r in K.iterrows():
        T.append(f"{DS[r.dataset]} & {r['size']} & {ARCH[r.arch]} & {f2(r.test_acc)} & {f2(r.p_acc)} & {sgn(r.d_acc)} & {f2(r.test_macro_f1)} & {f2(r.val_acc)}\\\\")
    T += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    W("knn_table.tex", "\n".join(T))
    M("nKnn", str(len(K))); M("nKnnExact", str(int((K.d_acc.abs() < 0.005).sum())))
    M("maxAbsKnn", f"{K.d_acc.abs().max():.2f}")

# ---------------- extension ----------------
ext_rows = []
for (ds, size, arch), g in E.groupby(["dataset", "size", "arch"]):
    base = g[g.variant == "paper"].set_index("seed")
    for v in ["resize", "improved"]:
        o = g[g.variant == v].set_index("seed")
        common = sorted(set(base.index) & set(o.index))
        if not common:
            continue
        da = o.loc[common, "test_acc"].values - base.loc[common, "test_acc"].values
        df1 = o.loc[common, "test_macro_f1"].values - base.loc[common, "test_macro_f1"].values
        p = st.ttest_rel(o.loc[common, "test_acc"], base.loc[common, "test_acc"]).pvalue if len(common) >= 2 else np.nan
        ext_rows.append({"dataset": ds, "size": size, "arch": arch, "variant": v, "n": len(common),
                         "base_acc": base.loc[common, "test_acc"].mean(), "var_acc": o.loc[common, "test_acc"].mean(),
                         "var_acc_s": o.loc[common, "test_acc"].std(ddof=1) if len(common) > 1 else np.nan,
                         "gain": da.mean(), "gain_s": da.std(ddof=1) if len(da) > 1 else np.nan, "p": p, "wins": int((da > 0).sum()),
                         "f1_gain": df1.mean(), "var_auc": o.loc[common, "test_auc"].mean(),
                         "p_acc": pv(ds, "endToEnd", arch, size, "acc")[0]})
X = pd.DataFrame(ext_rows)
if len(X):
    X["vs_paper"] = X.var_acc - X.p_acc.astype(float)
    X = sortkey(X); X.to_csv(GEN / "merged_extension.csv", index=False)
    hdr = "\\thead{px} & \\thead{Model} & \\thead{Variant} & \\thead{ACC variant} & \\thead{Gain ACC} & \\thead{$p$} & \\thead{Seeds up} & \\thead{Gain macro F1} & \\thead{vs.\\ reported}\\\\\\midrule"
    T = []
    for k, ds in enumerate([x for x in ORDER_D if x in set(X.dataset)]):
        cap = (f"{DS[ds]}, extension variants against our reproduction with the paper protocol, paired by seed. Gain = variant $-$ paper-protocol run with the same seed (pp, mean $\\pm$ std). $p$ = paired t-test over seeds (n=3, low power; indicative only). vs.\\ reported = variant mean $-$ value reported in \\cite{{doerrich2025}}."
               if k == 0 else f"{DS[ds]}, extension variants (columns as in Table~\\ref{{tab:ext}}).")
        T += ["\\begin{table}[H]\\centering\\small", f"\\caption{{{cap}}}" + ("\\label{tab:ext}" if k == 0 else ""),
              "\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{rllrrrrrr}\\toprule", hdr]
        for _, r in X[X.dataset == ds].iterrows():
            T.append(f"{r['size']} & {ARCH[r.arch]} & \\texttt{{{r.variant}}} & {pm(r.var_acc, r.var_acc_s)} & {pm(r.gain, r.gain_s)} & {f2(r.p) if not math.isnan(r.p) else '--'} & {r.wins}/{r.n} & {sgn(r.f1_gain)} & {sgn(r.vs_paper)}\\\\")
        T += ["\\bottomrule\\end{tabular}\\end{adjustbox}\\end{table}"]
    W("ext_table.tex", "\n".join(T))
    for v in ["resize", "improved"]:
        s = X[X.variant == v]
        if len(s):
            M(f"n{v}Cells", str(len(s))); M(f"n{v}Up", str(int((s.gain > 0).sum()))); M(f"mean{v}Gain", f"{s.gain.mean():+.2f}")
            M(f"n{v}Sig", str(int((s.p < 0.05).sum()))); M(f"n{v}BeatsPaper", str(int((s.vs_paper > 0).sum())))
            b = s.loc[s.gain.idxmax()]; M(f"best{v}", f"{DS[b.dataset]} {b['size']}px {ARCH[b.arch]} ({b.gain:+.2f} pp)")
            w = s.loc[s.gain.idxmin()]; M(f"worst{v}", f"{DS[w.dataset]} {w['size']}px {ARCH[w.arch]} ({w.gain:+.2f} pp)")

# ---------------- compute used ----------------
M("gpuHours", f"{R.train_time_s.sum() / 3600:.2f}")
M("nRuns", str(len(R)))
M("meanEpochsPaper", f"{E[E.variant == 'paper'].epochs_run.mean():.1f}" if len(E[E.variant == 'paper']) else "--")

W("numbers.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")

# ---------------- figures ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for d in dirs:
    for sub in ["plots", "curves", "confusion"]:
        for f in (d / sub).glob("*.png"):
            (FIG / sub).mkdir(exist_ok=True); shutil.copy(f, FIG / sub / f.name)

if len(rep):   # merged comparison figure, one panel per dataset (all sessions)
    dsets = [x for x in ORDER_D if x in set(agg.dataset)]
    fig, axes = plt.subplots(len(dsets), 1, figsize=(8.5, 2.9 * len(dsets)))
    axes = np.atleast_1d(axes)
    cols = {"paper": "#1f77b4", "resize": "#ff7f0e", "improved": "#2ca02c"}
    for ax, ds in zip(axes, dsets):
        sub = agg[agg.dataset == ds]
        cfg = [(s, a) for s in sorted(sub["size"].unique()) for a in ORDER_A if a in set(sub.arch)]
        x = np.arange(len(cfg)); w = 0.2
        ref = [pv(ds, "endToEnd", a, s, "acc") for s, a in cfg]
        ax.bar(x - 1.5 * w, [r[0] for r in ref], w, yerr=[r[1] for r in ref], color="#9e9e9e", capsize=2, label="reported in [1]")
        for k, v in enumerate(["paper", "resize", "improved"]):
            m = [sub[(sub["size"] == s) & (sub.arch == a) & (sub.variant == v)] for s, a in cfg]
            ax.bar(x + (k - 0.5) * w, [q.acc.values[0] if len(q) else np.nan for q in m], w,
                   yerr=[q.acc_s.values[0] if len(q) else 0 for q in m], color=cols[v], capsize=2,
                   label={"paper": "this work: paper protocol", "resize": "this work: resize", "improved": "this work: improved"}[v])
        ax.set_xticks(x); ax.set_xticklabels([f"{ARCH[a]}\n{s}px" for s, a in cfg], fontsize=8)
        lo = np.nanmin([r[0] for r in ref] + list(sub.acc)) - 8
        ax.set_ylim(max(0, lo), min(100, np.nanmax([r[0] for r in ref] + list(sub.acc)) + 6)); ax.set_ylabel("test ACC (%)"); ax.set_title(DS[ds], fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (2.9 * len(dsets)))); fig.savefig(FIG / "compare_all.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    lab = [f"{DS[r.dataset][:-5]} {r['size']} {ARCH[r.arch]}" for _, r in rep.iterrows()]
    ax.bar(range(len(rep)), rep.d_acc, yerr=rep.acc_s, color=["#2ca02c" if v >= 0 else "#d62728" for v in rep.d_acc], capsize=2)
    ax.axhline(0, c="black", lw=0.8); ax.set_xticks(range(len(rep))); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("this work − reported (pp)"); ax.set_title("End-to-end test accuracy: difference from the paper", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "gap_all.png", dpi=170); plt.close(fig)
print("wrote", sorted(p.name for p in GEN.iterdir()))
print(json.dumps(macros, indent=1))
