"""
How much of the docking ranking is carried by the electrostatic term?

Reviewer comment 1 asks that, if the paper keeps a claim about charge bias in
docking, it show how rankings change with the electrostatic weight. HADDOCK's
water-stage score is a fixed linear combination of four energies and all four are
deposited per peptide, so the weight can be varied without redocking anything.

This is arithmetic on phase5_5_docking.csv. No pose is touched and nothing is
refitted. Before any swept value is used, a check asserts that the published
weighting reproduces all eight published scores, so an error in the recovered
energies would stop the script rather than propagate into a figure.

The default water-stage weight is 0.2. Reported are the ranking at a range of
weights and, for every comparator-against-reference pair, the exact weight at
which the two draw level, which is a closed-form solution rather than a search.

INPUTS   results/phase5_5_docking.csv      (energies and published scores)
         results/phase6_6_docking_charge.csv (net charge per peptide)
OUTPUTS  results/phase7_10_weight_sweep.csv
         results/phase7_10_weight_crossovers.csv
         results/phase7_10_weight_sweep.txt
         figures/phase7_10_weight_sweep_rank.png
         figures/phase7_10_weight_sweep_score.png
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(REPO, "results")
FIG = os.path.join(REPO, "figures")

W_DEFAULT = 0.2  # HADDOCK 2.4 water-refinement electrostatic weight
W_VDW, W_DESOLV, W_AIR = 1.0, 1.0, 0.1

# the sweep runs to 1.0 in the deposited table, but the figures stop at 0.5.
# every order change except one lead-against-lead swap happens below it, and the
# compressed range would otherwise hide the crossings the reviewer asked about
W_MAX_PLOT = 0.5

# the role names the revision adopts, replacing Table 4's "+ve/-ve control"
ROLE = {
    "Tier-1 lead": "Tier-1 lead",
    "Tier-2 lead": "Tier-2 lead",
    "+ve control": "reference inhibitor",
    "-ve control": "model-rejected comparator",
}

SHORT = {
    "FVAPFPEVF": "FVAPFPEVF",
    "ALPMHIRLSFNPTQLEEQCHI": "CAND3348",
    "TNDTPMIGTLAGANSLLNALPEEVIQHTFNLK": "CAND3554",
    "IPAVF": "IPAVF",
    "IPI": "Diprotin A",
    "RRRLNKHEE": "RRRLNKHEE",
    "SSKDRLRR": "SSKDRLRR",
    "GRADR": "GRADR",
}

# Okabe-Ito, as the rest of the manuscript figures use
COLOUR = {
    "Tier-1 lead": "#0072B2",
    "Tier-2 lead": "#56B4E9",
    "reference inhibitor": "#009E73",
    "model-rejected comparator": "#D55E00",
}
INK = "#222222"


def load():
    """The eight docked peptides with their component energies and net charge."""
    rows = list(csv.DictReader(open(f"{OUT}/phase5_5_docking.csv")))
    charge = {r["peptide"]: float(r["net_charge_pH7.4"])
              for r in csv.DictReader(open(f"{OUT}/phase6_6_docking_charge.csv"))}

    out = []
    for r in rows:
        seq = r["peptide"]
        out.append({
            "seq": seq,
            "name": SHORT[seq],
            "role": ROLE[r["role"]],
            "length": len(seq),
            "charge": charge[seq],
            "vdw": float(r["vdw"]),
            "elec": float(r["elec"]),
            "desolv": float(r["desolv"]),
            "air": float(r["air"]),
            "published": float(r["score"]),
        })
    return out


def score(p, w):
    """HADDOCK water-stage score with the electrostatic weight set to w."""
    return W_VDW * p["vdw"] + w * p["elec"] + W_DESOLV * p["desolv"] + W_AIR * p["air"]


def verify(peps):
    """Stop unless the published weighting reproduces every published score."""
    worst = 0.0
    for p in peps:
        d = abs(score(p, W_DEFAULT) - p["published"])
        worst = max(worst, d)
        assert d < 1e-3, f"{p['name']}: recomputed {score(p, W_DEFAULT)} vs published {p['published']}"
    print(f"  all eight scores reproduced at w = {W_DEFAULT}, worst error {worst:.1e}")
    return worst


def ranks_at(peps, w):
    """Peptide names ordered most to least favourable at weight w."""
    return [p["name"] for p in sorted(peps, key=lambda q: score(q, w))]


def crossover(a, b):
    """The weight at which peptides a and b draw level.

    Each score is linear in w, so setting them equal solves exactly. Returns None
    where the two never meet, which happens if their electrostatic terms are equal.
    """
    den = a["elec"] - b["elec"]
    if abs(den) < 1e-9:
        return None
    num = ((b["vdw"] + b["desolv"] + W_AIR * b["air"])
           - (a["vdw"] + a["desolv"] + W_AIR * a["air"]))
    return num / den


def sweep_table(peps, grid):
    """Score and rank for every peptide at every weight on the grid."""
    rows = []
    for w in grid:
        order = ranks_at(peps, w)
        for p in peps:
            rows.append({
                "w_elec": round(float(w), 4),
                "peptide": p["name"],
                "role": p["role"],
                "net_charge_pH7.4": p["charge"],
                "score": round(score(p, w), 4),
                "rank": order.index(p["name"]) + 1,
            })
    return rows


def figures(peps, grid):
    """Two panels: rank against weight, and score against weight."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
    })
    os.makedirs(FIG, exist_ok=True)
    ordered = sorted(peps, key=lambda p: p["published"])
    g = [w for w in grid if w <= W_MAX_PLOT]

    # the band over which all three comparators pass Diprotin A
    dip = next(p for p in peps if p["name"] == "Diprotin A")
    band = [crossover(p, dip) for p in peps
            if p["role"] == "model-rejected comparator"]

    for kind, ylab in (("score", "HADDOCK score"),
                       ("rank", "Rank (1 = most favourable)")):
        fig, ax = plt.subplots(figsize=(4.6, 3.5), dpi=300)
        ax.axvspan(min(band), max(band), color="#EDEDED", zorder=0, linewidth=0)
        for p in ordered:
            y = ([ranks_at(peps, w).index(p["name"]) + 1 for w in g] if kind == "rank"
                 else [score(p, w) for w in g])
            ax.plot(g, y, color=COLOUR[p["role"]], linewidth=1.6, zorder=3,
                    solid_capstyle="round",
                    linestyle="--" if p["role"] == "Tier-2 lead" else "-")
            # label at the right edge, so the lines need no legend entries
            ax.annotate(p["name"], xy=(g[-1], y[-1]), xytext=(3, 0),
                        textcoords="offset points", va="center",
                        fontsize=6.5, color=COLOUR[p["role"]], zorder=3)

        ax.axvline(W_DEFAULT, color=INK, linewidth=0.9, linestyle=":", zorder=2)
        if kind == "rank":
            ax.invert_yaxis()
            ax.set_yticks(range(1, len(peps) + 1))
        ax.set_xlabel("Electrostatic weight applied to $E_{elec}$")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, W_MAX_PLOT * 1.30)
        lo, hi = ax.get_ylim()
        ax.annotate("HADDOCK\ndefault", xy=(W_DEFAULT, hi), xytext=(2, -2),
                    textcoords="offset points", fontsize=6.2, color=INK,
                    va="top", linespacing=1.15)
        ax.annotate("comparators\npass Diprotin A", xy=(min(band), lo),
                    xytext=(-1, 3), textcoords="offset points", fontsize=6.2,
                    color="#666666", va="bottom", linespacing=1.15)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

        handles = [plt.Line2D([], [], color=c, linewidth=1.6,
                              linestyle="--" if r == "Tier-2 lead" else "-", label=r)
                   for r, c in COLOUR.items()]
        # below the axes, so no series is ever hidden behind the key
        fig.legend(handles=handles, frameon=False, fontsize=6.4, ncol=2,
                   loc="lower center", bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        path = f"{FIG}/phase7_10_weight_sweep_{kind}.png"
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)
        print(f"  wrote {os.path.relpath(path, REPO)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    peps = load()
    print(f"{len(peps)} docked peptides")
    verify(peps)

    grid = np.round(np.arange(0.0, 1.0001, 0.01), 4)
    rows = sweep_table(peps, grid)
    with open(f"{OUT}/phase7_10_weight_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    comparators = [p for p in peps if p["role"] == "model-rejected comparator"]
    others = [p for p in peps if p["role"] != "model-rejected comparator"]
    cross = []
    for a in comparators:
        for b in others:
            w = crossover(a, b)
            cross.append({
                "comparator": a["name"],
                "other": b["name"],
                "other_role": b["role"],
                "w_crossover": None if w is None else round(w, 4),
                "within_0_to_1": "" if w is None else ("yes" if 0 < w <= 1 else "no"),
                "below_default": "" if w is None else ("yes" if 0 < w < W_DEFAULT else "no"),
            })
    with open(f"{OUT}/phase7_10_weight_crossovers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cross[0]))
        w.writeheader()
        w.writerows(cross)

    # the figures the manuscript will carry
    figures(peps, grid)

    # the readable summary, which is what the paper quotes
    lines = ["Ranking of the docked panel as a function of the electrostatic weight.",
             "",
             "HADDOCK's water-refinement score is",
             "   1.0 E_vdw + w E_elec + 1.0 E_desolv + 0.1 E_AIR",
             f"with w = {W_DEFAULT} as the published default. Every energy below is the",
             "deposited best-cluster mean, so this re-weights the published numbers",
             "rather than redocking anything.", ""]

    for w in (0.0, 0.05, 0.10, W_DEFAULT, 0.30, 0.50):
        tag = "   <-- published default" if w == W_DEFAULT else ""
        lines.append(f"w = {w:.2f}{tag}")
        for i, nm in enumerate(ranks_at(peps, w), 1):
            p = next(q for q in peps if q["name"] == nm)
            flag = "  *" if p["role"] == "model-rejected comparator" else ""
            lines.append(f"   {i}. {nm:<12s} {score(p, w):8.2f}"
                         f"   charge {p['charge']:+.2f}   {p['role']}{flag}")
        lines.append("")

    comp_names = [p["name"] for p in comparators]
    at0 = [i for i, nm in enumerate(ranks_at(peps, 0.0), 1) if nm in comp_names]
    atd = [i for i, nm in enumerate(ranks_at(peps, W_DEFAULT), 1) if nm in comp_names]
    at5 = [i for i, nm in enumerate(ranks_at(peps, 0.5), 1) if nm in comp_names]

    dip = [c for c in cross if c["other"] == "Diprotin A" and c["w_crossover"]]
    ipavf = [c for c in cross if c["other"] == "IPAVF" and c["w_crossover"]]
    lines += [
        "Summary.",
        f"  The three model-rejected comparators hold ranks {at0} with the",
        f"  electrostatic term switched off, {atd} at the published default and",
        f"  {at5} at w = 0.50.",
        f"  They overtake Diprotin A, a documented inhibitor, between w = "
        f"{min(c['w_crossover'] for c in dip):.3f} and {max(c['w_crossover'] for c in dip):.3f},",
        f"  all below the default. They draw level with IPAVF between w = "
        f"{min(c['w_crossover'] for c in ipavf):.3f} and {max(c['w_crossover'] for c in ipavf):.3f},",
        "  which straddles the default.",
        "",
        "  The ordering within the panel is therefore set by the electrostatic",
        "  weight rather than being a stable property of the poses. This is a",
        "  decomposition of an empirical score across eight peptides and is not",
        "  a measurement of docking behaviour in general.",
    ]
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/phase7_10_weight_sweep.txt", "w").write(txt)
    print()
    print(txt)


if __name__ == "__main__":
    main()
