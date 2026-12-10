"""Figures (PDF) and LaTeX tables from the JSON results of Experiments 1-4.

Colours: the first slots of a validated categorical palette, in fixed order; every series also
has its own marker and line style, so the figures stay readable in grayscale print.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow
MARKERS = ["o", "s", "^", "D"]
STYLES = ["-", "--", "-.", ":"]
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 1.5,
    "lines.markersize": 4.5, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
})


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def series(ax, i, x, y, label):
    ax.plot(x, y, STYLES[i], marker=MARKERS[i], color=COLORS[i], label=label,
            markeredgecolor="white", markeredgewidth=0.6)


def decay_figure(prefix, cases, labels, out, title_dim, tol=0.05):
    data = [load(f"{prefix}_{c}.json") for c in cases]
    if any(d is None for d in data):
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for i, (d, lab) in enumerate(zip(data, labels)):
        a = np.array([r["a"] for r in d["rows"]])
        g = np.array([r["rel_gap"] for r in d["rows"]])
        series(ax1, i, a, g, lab)
        lo = np.array([r["eta_min"] for r in d["rows"]])
        hi = np.array([min(r["eta_max"], 1e9) for r in d["rows"]])
        eta = 0.5 * (lo + hi)
        ok = np.array([math.isfinite(r["eta_max"]) and r["eta_max"] - r["eta_min"] < tol
                       for r in d["rows"]])
        series(ax2, i, a[ok], eta[ok], lab)
        if tol > 0.05:  # show the uncertainty of eta due to the reference interval
            ax2.errorbar(a[ok], eta[ok], yerr=[eta[ok] - lo[ok], hi[ok] - eta[ok]], fmt="none",
                         ecolor=COLORS[i], elinewidth=0.8, capsize=2)
    # reference slope exp(-2 pi a/w), anchored at the T junction at a = 1
    a_line = np.linspace(0.25, max(r["a"] for r in data[0]["rows"]), 50)
    anchor = data[min(1, len(data) - 1)]
    g1 = [r["rel_gap"] for r in anchor["rows"] if r["a"] == 1.0][0]
    ax1.plot(a_line, 3 * g1 * np.exp(-2 * np.pi * (a_line - 1.0)), color=INK2, lw=1.0,
             ls=(0, (1, 1.5)))
    a_lab = 0.45
    ax1.text(a_lab, 3 * g1 * np.exp(-2 * np.pi * (a_lab - 1.0)) * 1.6,
             r"$\propto e^{-2\pi a/w}$", color=INK2, ha="left", va="bottom", fontsize=8)
    if title_dim == 3:  # discretisation level: relative width of the reference brackets
        def ref_width(d):
            if "reference" in d:  # intersection of all brackets
                return (d["reference"][1] - d["reference"][0]) / d["reference"][1]
            r = d["reference_skeleton"]
            return (r["E_plus"] - r["E_minus"]) / r["E_plus"]
        floor = max(ref_width(d) for d in data)
        ax1.axhline(floor, color=INK2, lw=0.8, ls="--")
        ax1.text(0.25, floor * 1.35, "width of the reference brackets", color=INK2, fontsize=7,
                 va="bottom")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"arm length $a/w$")
    ax1.set_ylabel(r"$(E^+-E^-)/E^+$")
    ax2.set_xlabel(r"arm length $a/w$")
    ax2.set_ylabel(r"$(E^+-E^-)/(E^+-E)$")
    ax2.set_ylim(1.0, 3.0)
    ax1.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / out)
    plt.close(fig)
    return out


def discrete_figure():
    d = load("ex2_discrete_2d.json")
    if d is None:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for i, k in enumerate(sorted({r["k"] for r in d["rows"]})):
        rows = [r for r in d["rows"] if r["k"] == k]
        h = np.array([r["h"] for r in rows])
        series(ax1, i, 1 / h, [r["rel_gap"] for r in rows], f"$k={k}$")
        series(ax2, i, 1 / h, [0.5 * (r["eta_min"] + r["eta_max"]) for r in rows], f"$k={k}$")
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"$w/h$")
    ax1.set_yscale("log")
    ax1.set_ylabel(r"$(E_h^+-E_h^-)/E_h^+$")
    ax2.set_ylabel(r"$(E_h^+-E_h^-)/(E_h^+-E)$")
    ax2.set_ylim(1.0, 3.0)
    ax1.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_discrete_2d.pdf")
    plt.close(fig)
    return "fig_discrete_2d.pdf"


def manhattan_figure():
    d = load("ex3_manhattan_2d.json")
    if d is None:
        return None
    rows = d["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    groups = [("core w", (12.0, 24.0), r"cores $w$, $\ell/w\in[12,24]$"),
              ("core w-3w", (12.0, 24.0), r"cores $w$–$3w$, $\ell/w\in[12,24]$"),
              ("core w", (24.0, 48.0), r"cores $w$, $\ell/w\in[24,48]$"),
              ("core w", (48.0, 96.0), r"cores $w$, $\ell/w\in[48,96]$")]
    for i, (cores, sp, lab) in enumerate(groups):
        sel = [r for r in rows if r["cores"] == cores and tuple(r["spacing"]) == sp]
        if not sel:
            continue
        # groups slightly offset in x (all eta values coincide at about 2)
        n = np.array([r["n_junctions"] for r in sel]) * (0.82, 0.94, 1.06, 1.18)[i]
        eta = np.array([0.5 * (r["eta_min"] + r["eta_max"]) for r in sel])
        ratio = np.array([abs(r["kirchhoff_rel_error"]) / r["rel_gap"] for r in sel])
        kw = dict(marker=MARKERS[i], color=COLORS[i], ls="none", label=lab,
                  markeredgecolor="white", markeredgewidth=0.6, markersize=5)
        ax1.plot(n, eta, **kw)
        ax2.plot(n, ratio, **kw)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([4, 16, 64, 256, 1024])
        ax.set_xticklabels(["4", "16", "64", "256", "1024"])
        ax.minorticks_off()
        ax.set_xlabel("number of junctions")
    ax1.set_ylim(1.0, 3.0)
    ax1.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_ylabel(r"$(E^+-E^-)/(E^+-E)$")
    ax2.set_yscale("log")
    ax2.set_ylabel("Kirchhoff error / certified gap")
    ax1.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_manhattan_2d.pdf")
    plt.close(fig)
    return "fig_manhattan_2d.pdf"


def fe_discrete_figure():
    d = load("fe2_discrete_2d.json")
    if d is None:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    ks = sorted({r["k"] for r in d["rows"]})
    for i, k in enumerate(ks):
        for m, ls, lab in ((k, "-", f"$k=m={k}$"), (k - 1, "--", None)):
            rows = [r for r in d["rows"] if r["k"] == k and r["m"] == m]
            if not rows:
                continue
            h = np.array([r["h"] for r in rows])
            eta = [0.5 * (r["eta_min"] + r["eta_max"]) for r in rows]
            kw = dict(color=COLORS[i], marker=MARKERS[i], ls=ls, markeredgecolor="white",
                      markeredgewidth=0.6, label=lab)
            if m == k:
                ax1.plot(1 / h, [r["rel_gap"] for r in rows], **kw)
            ax2.plot(1 / h, eta, **kw)
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"$w/h$")
    ax1.set_yscale("log")
    ax1.set_ylabel(r"$(E_h^+-E_h^-)/E_h^+$")
    ax2.set_ylabel(r"$(E_h^+-E_h^-)/(E_h^+-E)$")
    ax2.set_ylim(1.0, 3.5)
    ax2.plot([], [], color=INK2, ls="--", label="$m=k-1$")
    ax1.legend(loc="upper right")
    ax2.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fe_discrete_2d.pdf")
    plt.close(fig)
    return "fig_fe_discrete_2d.pdf"


def fe_random_figure():
    d = load("fe3_random_2d.json")
    if d is None:
        return None
    nets = {k: v for k, v in d["networks"].items() if k.startswith("random")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for i, eps in enumerate(["0.04", "0.02", "0.01"]):
        sel = [v for k, v in nets.items() if k.endswith(f"eps{eps}")]
        if not sel:
            continue
        for case, mk in (("X", MARKERS[i]), ("Y", MARKERS[i])):
            n = [v["info"]["junctions"] * (1.0 if case == "X" else 1.04) for v in sel]
            eta = [0.5 * sum(v["cases"][case]["eta"]) for v in sel]
            ratio = [v["cases"][case]["kirchhoff_rel_error"] / v["cases"][case]["rel_width"]
                     for v in sel]
            kw = dict(color=COLORS[i], marker=mk, ls="none", markersize=5,
                      markeredgecolor="white", markeredgewidth=0.6,
                      label=rf"$\varepsilon={eps}$" if case == "X" else None)
            ax1.plot(n, eta, **kw)
            ax2.plot(n, ratio, **kw)
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([70, 200, 500, 900])
        ax.set_xticklabels(["70", "200", "500", "900"])
        ax.minorticks_off()
        ax.set_xlabel("number of junctions")
    ax1.set_ylim(1.0, 3.0)
    ax1.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_ylabel(r"$(E^+-E^-)/(E^+-E)$")
    ax2.set_ylabel("Kirchhoff error / certified width")
    ax2.set_ylim(3500, 4800)
    ax1.legend(loc="lower left", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_fe_random_2d.pdf")
    plt.close(fig)
    return "fig_fe_random_2d.pdf"


def tables():
    lines = []
    for case in ["L", "T", "X"]:
        d = load(f"ex1_junctions_2d_{case}.json")
        if d is None:
            continue
        ref = d["reference_skeleton"]
        full = d["reference_full"]
        lines.append(f"% Experiment 1, {case}: skeleton ref (a=4w) [{ref['E_minus']:.12f}, "
                     f"{ref['E_plus']:.12f}], full-domain [{full['E_minus']:.12f}, "
                     f"{full['E_plus']:.12f}], Kirchhoff {d['kirchhoff']:.12f}")
    d1 = {c: load(f"ex1_junctions_2d_{c}.json") for c in ["L", "T", "X"]}
    if all(d1.values()):
        lines += [r"\begin{tabular}{r" + "cc" * 3 + "}", r"\toprule",
                  r" & \multicolumn{2}{c}{L} & \multicolumn{2}{c}{T} & \multicolumn{2}{c}{X}\\",
                  r"$a/w$ & gap & $\eta$ & gap & $\eta$ & gap & $\eta$\\", r"\midrule"]
        for i, r0 in enumerate(d1["T"]["rows"]):
            cells = [f"{r0['a']:g}"]
            for c in ["L", "T", "X"]:
                r = d1[c]["rows"][i]
                eta = (f"{0.5 * (r['eta_min'] + r['eta_max']):.2f}"
                       if math.isfinite(r["eta_max"]) and r["eta_max"] - r["eta_min"] < 0.05
                       else "--")
                cells += [f"{r['rel_gap']:.1e}", eta]
            lines.append(" & ".join(cells) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
    d2 = load("ex2_discrete_2d.json")
    if d2:
        hs = sorted({r["h"] for r in d2["rows"]}, reverse=True)
        lines += [r"\begin{tabular}{r" + "c" * len(hs) + "}", r"\toprule",
                  "$k$ & " + " & ".join(f"$h=w/{int(round(1 / h))}$" for h in hs) + r"\\",
                  r"\midrule"]
        for k in sorted({r["k"] for r in d2["rows"]}):
            cells = [str(k)]
            for h in hs:
                r = [x for x in d2["rows"] if x["k"] == k and x["h"] == h][0]
                cells.append(f"{r['rel_gap']:.1e} ({0.5 * (r['eta_min'] + r['eta_max']):.2f})")
            lines.append(" & ".join(cells) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
    (RES / "tables.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    made = [decay_figure("ex1_junctions_2d", ["L", "T", "X"], ["L", "T", "X"],
                         "fig_decay_2d.pdf", 2),
            discrete_figure(), manhattan_figure(),
            decay_figure("ex4_junctions_3d", ["corner", "T", "X6"],
                         ["corner", "T", "6-cross"], "fig_decay_3d.pdf", 3, tol=0.3),
            decay_figure("fe1_junctions_2d", ["L", "T", "X"], ["L", "T", "X"],
                         "fig_fe_decay_2d.pdf", 2),
            fe_discrete_figure(), fe_random_figure(),
            decay_figure("fe4c_junctions_3d", ["corner", "T", "X6"],
                         ["corner", "T", "6-cross"], "fig_fe_decay_3d.pdf", 3, tol=0.2)]
    tables()
    print("figures:", [m for m in made if m])
