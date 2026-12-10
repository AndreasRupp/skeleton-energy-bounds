"""LaTeX tables of the conforming experiments (results/table_fe_*.tex)."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "results").mkdir(exist_ok=True)
RES = ROOT / "results"


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def eta_str(r, tol):
    if math.isfinite(r["eta_max"]) and r["eta_max"] - r["eta_min"] < tol:
        return f"{0.5 * (r['eta_min'] + r['eta_max']):.2f}"
    return "--"


def sci(x):
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def junctions_2d():
    d = {c: load(f"fe1_junctions_2d_{c}.json") for c in "LTX"}
    if not all(d.values()):
        return
    lines = [r"\begin{tabular}{rcccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{L} & \multicolumn{2}{c}{T} & \multicolumn{2}{c}{X}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"$a/w$ & width & $\eta$ & width & $\eta$ & width & $\eta$\\", r"\midrule"]
    for i, r0 in enumerate(d["T"]["rows"]):
        if r0["a"] not in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
            continue
        cells = [f"{r0['a']:g}"]
        for c in "LTX":
            r = d[c]["rows"][i]
            cells += [sci(r["rel_gap"]), eta_str(r, 0.05)]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RES / "table_fe_junctions_2d.tex").write_text("\n".join(lines) + "\n")


def discrete_3d():
    d = load("fe4_robustness_3d.json")
    if d is None:
        return
    hs = [0.5, 1 / 3, 0.25]
    lines = [r"\begin{tabular}{rccc}", r"\toprule",
             r"$k=m$ & $h=w/2$ & $h=w/3$ & $h=w/4$\\", r"\midrule"]
    for k in sorted({r["k"] for r in d["rows"]}):
        cells = [str(k)]
        for h in hs:
            rr = [r for r in d["rows"] if r["k"] == k and abs(r["h"] - h) < 1e-9]
            cells.append(f"{sci(rr[0]['rel_gap'])} ({eta_str(rr[0], 0.1)})" if rr else "--")
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RES / "table_fe_discrete_3d.tex").write_text("\n".join(lines) + "\n")


def random_2d():
    d = load("fe3_random_2d.json")
    if d is None:
        return
    lines = [r"\begin{tabular}{rrcccc}", r"\toprule",
             r"$\varepsilon$ & junctions & width & $\eta$ & Kirchhoff/width & calibrated/width\\",
             r"\midrule"]
    for key, v in d["networks"].items():
        if not key.startswith("random"):
            continue
        eps = key.split("eps")[1]
        cs = list(v["cases"].values())
        width = max(c["rel_width"] for c in cs)
        eta = [min(c["eta"][0] for c in cs), max(c["eta"][1] for c in cs)]
        kw = [min(c["kirchhoff_rel_error"] / c["rel_width"] for c in cs),
              max(c["kirchhoff_rel_error"] / c["rel_width"] for c in cs)]
        cal = [c.get("calibrated_over_width") for c in cs if "calibrated_over_width" in c]
        cal_s = f"{min(cal):.0f}--{max(cal):.0f}" if cal else "--"
        eta_s = f"{eta[0]:.2f}" if f"{eta[0]:.2f}" == f"{eta[1]:.2f}" else f"{eta[0]:.2f}--{eta[1]:.2f}"
        lines.append(f"{eps} & {v['info']['junctions']} & {sci(width)} & "
                     f"{eta_s} & {kw[0]:.0f}--{kw[1]:.0f} & {cal_s}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RES / "table_fe_random_2d.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    junctions_2d()
    discrete_3d()
    random_2d()
    print(sorted(p.name for p in RES.glob("table_fe_*.tex")))
