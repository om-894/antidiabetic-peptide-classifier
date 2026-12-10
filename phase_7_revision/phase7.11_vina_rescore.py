"""
Rescore the docked poses with a scoring function that has no charge term.

Reviewer comment 3 asks for a comparison against another docking program and
names AutoDock Vina. Vina is not re-run as a docking search here, because its
sampling is parameterised for drug-like ligands and a published assessment finds
it already struggles on peptides far shorter than the 9 to 32 residues docked in
this work (Rentzsch and Renard, Brief Bioinform 2015, 16, 1045). Re-docking a
32-mer with it would produce a number neither we nor a reader could defend.

What Vina is used for instead is scoring. Its function is built from steric,
hydrophobic and hydrogen-bonding terms and carries no explicit Coulomb term, so
applying it to poses HADDOCK already produced asks one question directly: does
the advantage the cationic comparators hold survive when the electrostatic term
is removed entirely? That is the same question phase 7.10 asks by re-weighting,
answered with an independent function rather than by arithmetic on our own.

Both the total and the intermolecular term are recorded, since the HADDOCK score
is intermolecular. Vina's score also grows with ligand size, as HADDOCK's does,
so a per-heavy-atom figure is reported alongside the raw one and neither is read
as a binding affinity.

SETUP, once, on a Viking login node (see the .sbatch alongside this file):
    python -m venv ~/vinaenv && source ~/vinaenv/bin/activate
    pip install openbabel-wheel numpy scipy
    curl -L -o ~/vinaenv/bin/vina \
      https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64
    chmod +x ~/vinaenv/bin/vina

INPUTS   docking/haddock_runs/*_summary.tgz   (252 water-refined models)
         results/phase5_5_docking.csv         (HADDOCK scores, best cluster ids)
OUTPUTS  results/phase7_11_vina_rescore.csv       (per model)
         results/phase7_11_vina_by_peptide.csv    (per peptide)
         results/phase7_11_vina_rescore.txt
"""

import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
from Bio.PDB import PDBParser, PDBIO, Select

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(REPO, "results")
RUNS = os.path.join(REPO, "docking", "haddock_runs")

# archive stem to the peptide sequence it was run for
JOBS = {
    "734078": "FVAPFPEVF",
    "734086": "ALPMHIRLSFNPTQLEEQCHI",
    "734087": "TNDTPMIGTLAGANSLLNALPEEVIQHTFNLK",
    "734089": "IPI",
    "734090": "IPAVF",
    "734091": "RRRLNKHEE",
    "734093": "SSKDRLRR",
    "734094": "GRADR",
}

SHORT = {"ALPMHIRLSFNPTQLEEQCHI": "CAND3348",
         "TNDTPMIGTLAGANSLLNALPEEVIQHTFNLK": "CAND3554",
         "IPI": "Diprotin A"}

ROLE = {"Tier-1 lead": "Tier-1 lead", "Tier-2 lead": "Tier-2 lead",
        "+ve control": "reference inhibitor",
        "-ve control": "model-rejected comparator"}

PARSER = PDBParser(QUIET=True)
IO = PDBIO()


class OneChain(Select):
    """Write a single chain, dropping waters and heteroatoms."""

    def __init__(self, cid):
        self.cid = cid

    def accept_chain(self, chain):
        return chain.id == self.cid

    def accept_residue(self, residue):
        return residue.id[0] == " "


def tool(explicit, name):
    """An executable given explicitly, else found on PATH."""
    path = explicit or shutil.which(name)
    if not path or not os.path.exists(path):
        sys.exit(f"{name} not found. Pass --{name} with its path, or follow the "
                 f"SETUP block in this file's docstring.")
    return path


def to_pdbqt(obabel, src, dst, receptor):
    """Convert a PDB to PDBQT at pH 7.4, as a rigid receptor or a ligand."""
    cmd = [obabel, src, "-O", dst, "-p", "7.4"]
    if receptor:
        cmd.append("-xr")
    r = subprocess.run(cmd, capture_output=True, text=True)
    return os.path.exists(dst) and os.path.getsize(dst) > 0, r.stderr.strip()[:200]


SCORE_LINES = {
    "vina_total": r"Estimated Free Energy of Binding\s*:\s*(-?\d+\.?\d*)",
    "vina_intermolecular": r"Final Intermolecular Energy\s*:\s*(-?\d+\.?\d*)",
    "vina_torsional": r"Torsional Free Energy\s*:\s*(-?\d+\.?\d*)",
}


def score_pose(vina, rec, lig):
    """Vina's score for one pose, with no search performed."""
    # --autobox is required even for --score_only: Vina 1.2 leaves the grid
    # uninitialised otherwise and returns no score at all
    r = subprocess.run([vina, "--receptor", rec, "--ligand", lig,
                        "--score_only", "--autobox"],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    got = {}
    for key, pat in SCORE_LINES.items():
        m = re.search(pat, out)
        if m:
            got[key] = float(m.group(1))
    if "vina_total" not in got:
        return None, out.strip()[-300:]
    return got, ""


def heavy_atoms(path, chain):
    """Heavy-atom count of one chain, for the per-atom figure."""
    model = PARSER.get_structure("x", path)[0]
    return sum(1 for r in model[chain] if r.id[0] == " "
               for a in r if a.element != "H")


def haddock_table():
    """Published HADDOCK score and best-cluster id, keyed by job id."""
    rows = list(csv.DictReader(open(f"{OUT}/phase5_5_docking.csv")))
    return {r["job_id"]: r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vina", default=None)
    ap.add_argument("--obabel", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N models per peptide, for a smoke test")
    args = ap.parse_args()

    vina, obabel = tool(args.vina, "vina"), tool(args.obabel, "obabel")
    print(f"vina   {vina}\nobabel {obabel}\n")
    had = haddock_table()
    os.makedirs(OUT, exist_ok=True)

    rows, failures = [], []
    for arc in sorted(glob.glob(f"{RUNS}/*_summary.tgz")):
        job = os.path.basename(arc).split("-")[0]
        seq = JOBS[job]
        meta = had[job]
        best_cl = int(float(meta["best_cl"]))
        name = SHORT.get(seq, seq)
        print(f"{name} (job {job}, best cluster {best_cl})")

        with tempfile.TemporaryDirectory() as td:
            with tarfile.open(arc) as t:
                t.extractall(td, filter="data")
            poses = sorted(glob.glob(f"{td}/*.pdb"))
            if args.limit:
                poses = poses[:args.limit]

            for path in poses:
                stem = os.path.basename(path)
                cl = int(re.match(r"cluster(\d+)_", stem).group(1))
                struct = PARSER.get_structure("m", path)

                rec_pdb = os.path.join(td, f"{stem}.rec.pdb")
                lig_pdb = os.path.join(td, f"{stem}.lig.pdb")
                IO.set_structure(struct)
                IO.save(rec_pdb, OneChain("A"))
                IO.save(lig_pdb, OneChain("B"))

                rec_q, lig_q = rec_pdb + "qt", lig_pdb + "qt"
                ok_r, err_r = to_pdbqt(obabel, rec_pdb, rec_q, receptor=True)
                ok_l, err_l = to_pdbqt(obabel, lig_pdb, lig_q, receptor=False)
                if not (ok_r and ok_l):
                    failures.append((name, stem, "obabel", err_r or err_l))
                    continue

                got, err = score_pose(vina, rec_q, lig_q)
                if got is None:
                    failures.append((name, stem, "vina", err))
                    continue

                n_heavy = heavy_atoms(path, "B")
                rows.append({
                    "peptide": name,
                    "sequence": seq,
                    "role": ROLE[meta["role"]],
                    "job_id": job,
                    "model": stem,
                    "cluster": cl,
                    "in_best_cluster": cl == best_cl,
                    "ligand_heavy_atoms": n_heavy,
                    "haddock_score_best_cluster": float(meta["score"]),
                    **{k: round(v, 3) for k, v in got.items()},
                    "vina_total_per_heavy_atom": round(got["vina_total"] / n_heavy, 4),
                })
        print(f"   scored {sum(1 for r in rows if r['job_id'] == job)} models")

    if not rows:
        sys.exit("nothing scored, see the failures above")

    with open(f"{OUT}/phase7_11_vina_rescore.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # per peptide, summarised over the same best cluster HADDOCK reports on
    per = []
    for seq in dict.fromkeys(r["sequence"] for r in rows):
        mine = [r for r in rows if r["sequence"] == seq]
        best = [r for r in mine if r["in_best_cluster"]] or mine
        per.append({
            "peptide": mine[0]["peptide"],
            "role": mine[0]["role"],
            "n_models": len(mine),
            "n_best_cluster": len(best),
            "haddock_score": mine[0]["haddock_score_best_cluster"],
            "vina_total_best_cluster_mean": round(
                float(np.mean([r["vina_total"] for r in best])), 3),
            "vina_inter_best_cluster_mean": round(
                float(np.mean([r.get("vina_intermolecular", np.nan) for r in best])), 3),
            "vina_total_all_models_mean": round(
                float(np.mean([r["vina_total"] for r in mine])), 3),
            "ligand_heavy_atoms": mine[0]["ligand_heavy_atoms"],
            "vina_per_heavy_atom": round(
                float(np.mean([r["vina_total_per_heavy_atom"] for r in best])), 4),
        })
    per.sort(key=lambda r: r["haddock_score"])
    with open(f"{OUT}/phase7_11_vina_by_peptide.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)

    from scipy.stats import spearmanr
    h = [r["haddock_score"] for r in per]
    v = [r["vina_total_best_cluster_mean"] for r in per]
    e = [r["vina_per_heavy_atom"] for r in per]
    rho_v, p_v = spearmanr(h, v)
    rho_e, p_e = spearmanr(h, e)

    lines = ["Rescoring the HADDOCK poses with AutoDock Vina.", "",
             "No docking search was run. Vina's function carries no explicit",
             "Coulomb term, so this asks whether the comparators keep their",
             "advantage once electrostatics are absent rather than down-weighted.",
             "", f"{'peptide':<14}{'role':<28}{'HADDOCK':>9}{'Vina':>9}{'Vina/atom':>11}"]
    for r in per:
        lines.append(f"{r['peptide']:<14}{r['role']:<28}{r['haddock_score']:>9.1f}"
                     f"{r['vina_total_best_cluster_mean']:>9.2f}"
                     f"{r['vina_per_heavy_atom']:>11.3f}")

    order_h = [r["peptide"] for r in sorted(per, key=lambda r: r["haddock_score"])]
    order_v = [r["peptide"] for r in sorted(per, key=lambda r: r["vina_total_best_cluster_mean"])]
    comp = [r["peptide"] for r in per if r["role"] == "model-rejected comparator"]
    lines += [
        "",
        f"HADDOCK order: {' > '.join(order_h)}",
        f"Vina order:    {' > '.join(order_v)}",
        "",
        f"comparator ranks under HADDOCK: {sorted(order_h.index(c) + 1 for c in comp)}",
        f"comparator ranks under Vina:    {sorted(order_v.index(c) + 1 for c in comp)}",
        "",
        f"Spearman, HADDOCK against Vina total      rho = {rho_v:+.3f} (p = {p_v:.3f})",
        f"Spearman, HADDOCK against Vina per atom   rho = {rho_e:+.3f} (p = {p_e:.3f})",
        "",
        "n = 8, so the correlation is indicative rather than a measurement.",
        "Neither score is read as a binding affinity.",
    ]
    if failures:
        lines += ["", f"{len(failures)} models could not be scored:"]
        lines += [f"  {n} {m} ({stage}) {err}" for n, m, stage, err in failures[:10]]

    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/phase7_11_vina_rescore.txt", "w").write(txt)
    print()
    print(txt)


if __name__ == "__main__":
    main()
