"""Draw the paper's figures and tables from results/results.json (study 1) and results/study2.json.

  python scripts/make_figures.py      # writes paper/figures/*.png and paper/tables.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
FAMILY = {"softmax": "#111827", "window": "#60A5FA", "linear": "#A78BFA", "hybrid": "#F59E0B"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200})


def fam(name):
    return name.split("-")[0]


def main():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    M, Ns = res["models"], [str(n) for n in res["Ns"]]
    OUT.mkdir(parents=True, exist_ok=True)
    nmax = Ns[-1]

    # Figure 1: accuracy against number of pairs, one line per model
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for ax, f in zip(axes, FAMILY):
        names = [m for m in M if fam(m) == f]
        for i, m in enumerate(names):
            ys = [M[m]["by_N"][n]["test_acc"] for n in Ns]
            lo = [M[m]["by_N"][n]["test_acc_ci"][0] for n in Ns]
            hi = [M[m]["by_N"][n]["test_acc_ci"][1] for n in Ns]
            a = 1.0 - 0.28 * (len(names) - 1 - i)
            ax.plot([int(n) for n in Ns], ys, "o-", color=FAMILY[f], alpha=a, label=f"{m} ({M[m]['state']:,})")
            ax.fill_between([int(n) for n in Ns], lo, hi, color=FAMILY[f], alpha=0.12)
        ax.plot([int(n) for n in Ns], [1 / int(n) for n in Ns], ":", color="#6B7280", lw=1,
                label="1/N (any in-context value)" if f == "softmax" else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks([int(n) for n in Ns], Ns)
        ax.set_title(f)
        ax.set_xlabel("key-value pairs N")
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("recall accuracy (test)")
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_accuracy_vs_pairs.png")
    plt.close(fig)

    # Figure 2: accuracy at the largest N against state size
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m, v in M.items():
        y = v["by_N"][nmax]["test_acc"]
        ax.scatter(v["state"], y, s=46, color=FAMILY[fam(m)], zorder=3)
        ax.annotate(m, (v["state"], y), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("decode-time state per layer (stored values, log)")
    ax.set_ylabel(f"recall accuracy at N={nmax}")
    ax.set_ylim(0, 1.02)
    if "H2" in res:
        ax.set_title(f"Spearman ρ (fixed-state models) = {res['H2']['spearman_state_vs_acc_at_Nmax']:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_accuracy_vs_state.png")
    plt.close(fig)

    # Figure 3: H3 paired differences
    h3 = {k: v for k, v in res.get("H3", {}).items() if isinstance(v, dict)}
    if h3:
        fig, ax = plt.subplots(figsize=(6, 2.6))
        labels = [k.replace("_minus_", " − ").replace("_", " ", 1) for k in h3]
        d = [100 * v["diff"] for v in h3.values()]
        err = [[100 * (v["diff"] - v["ci"][0]) for v in h3.values()], [100 * (v["ci"][1] - v["diff"]) for v in h3.values()]]
        ax.barh(range(len(d)), d, xerr=err, color="#F59E0B", capsize=3)
        ax.axvline(0, color="#111827", lw=0.8)
        ax.set_yticks(range(len(d)), labels, fontsize=8)
        ax.set_xlabel("accuracy difference, points (95% bootstrap CI)")
        fig.tight_layout()
        fig.savefig(OUT / "fig3_h3_paired.png")
        plt.close(fig)

    # Table
    rows = ["| model | state | " + " | ".join(f"N={n}" for n in Ns) + " | lr (N=" + nmax + ") |",
            "|---|---:|" + "---:|" * len(Ns) + "---:|"]
    for m, v in M.items():
        cells = []
        for n in Ns:
            b = v["by_N"][n]
            cells.append(f"{100 * b['test_acc']:.1f} [{100 * b['test_acc_ci'][0]:.1f}, {100 * b['test_acc_ci'][1]:.1f}]")
        rows.append(f"| {m} | {v['state']:,} | " + " | ".join(cells) + f" | {v['by_N'][nmax]['lr']:g} |")
    s2p = ROOT / "results" / "study2.json"
    if s2p.exists():
        s2 = json.loads(s2p.read_text())
        A = s2["accuracy"]
        names = sorted(A, key=lambda m: A[m]["state"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.bar(range(len(names)), [100 * A[m]["acc"] for m in names], color=[FAMILY[fam(m)] for m in names])
        ax.axhline(100 / 8, ls=":", color="#6B7280", lw=1)
        ax.text(len(names) - 0.5, 100 / 8 + 2, "1/N: any in-context value", ha="right", fontsize=8, color="#6B7280")
        ax.set_xticks(range(len(names)), [f"{m}\n{A[m]['state']:,}" for m in names], fontsize=8)
        ax.set_ylabel("recall accuracy, % (test)")
        ax.set_ylim(0, 105)
        ax.set_title("Study 2: T = 64, N = 8, 12,000 steps (state per layer under each name)", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / "fig4_study2.png")
        plt.close(fig)
        rows += ["", "Study 2 (T = 64, N = 8, 12,000 steps)", "",
                 "| model | state | accuracy | seeds |", "|---|---:|---:|---:|"]
        rows += [f"| {m} | {A[m]['state']:,} | {100 * A[m]['acc']:.1f} | {A[m]['seeds']} |" for m in names]
    (ROOT / "paper" / "tables.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
