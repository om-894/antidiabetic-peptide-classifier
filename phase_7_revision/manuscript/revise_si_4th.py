"""
Fourth-draft revisions to the Supporting Information, for JCIM ci-2026-03832w.

Three reviewer comments land on the docking section, so every change here
concerns Table S7 and what was added to answer them.

  Reviewer 1a/1d  scopes the electrostatic-share sentence to this panel
  Reviewer 1d     adds Figure S7, the electrostatic-weight sweep
  Reviewer 2      adds Figure S8, the docked Diprotin A against its crystals
  Reviewer 3      adds Table S16, the AutoDock Vina rescore
  audit           adds the restraint and clustering rows Table S7 omitted,
                  and points the Figure S3 caption at Table S7 as well as S6

ACS asks for a clean SI only, with no marked copy, so nothing here is tracked.
Table S16 is generated from the deposited CSV so it cannot drift from the
analysis, and the new figures are appended after Figure S6 so every existing
S-number keeps its meaning.

Usage:  python revise_si_4th.py <submitted_si.docx> <out_dir>

INPUTS   the submitted Supporting Information, plus
         results/phase7_11_vina_by_peptide.csv
         figures/phase7_10_weight_sweep_combined.png
         figures/phase7_12_pose_vs_crystal.png
OUTPUTS  ADP_supporting_information_4th_draft.docx
"""

import csv
import os
import re
import shutil
import sys
import zipfile

from PIL import Image

REPO = "/Users/olivermcquillan/antidiabetic-peptide-classifier"
EMU = 914400

# plain replacements: each target sits in a table cell as a single run
FIX = [
 # the definition was stated universally; it holds for this panel
 ("The denominator is therefore not the HADDOCK score. A high value marks a "
  "pose held together by charge rather than by shape",
  "The denominator is therefore not the HADDOCK score. Within this panel a high "
  "value marks a pose whose score is dominated by the charge term rather than "
  "by shape"),

 # the caption also describes the docking panel, whose parameters are in S7
 ("Full parameters are given in Table S6.",
  "Full parameters are given in Tables S6 and S7."),
]

# rows added to Table S7, inserted after the row whose first cell is this
AFTER_ROW = "Binding site"
NEW_ROWS = [
 ("Restraint assignment",
  "All 22 receptor site residues active, all peptide residues active. Passive "
  "residues were left to the interface default, which defines them "
  "automatically around the active set.",
  "No residue on either side is privileged in advance, so the restraint is "
  "ambiguous over the whole site. Listed in "
  "docking/haddock_active_residues.txt."),
 ("Clustering",
  "Fraction of common contacts over the 200 water-refinement models, cutoff "
  "0.6, minimum 4 members. Clusters below that size are discarded.",
  "HADDOCK 2.4 'EASY' defaults. The downloadable archive carries the models "
  "but not the parameter file, so these are the documented interface defaults "
  "rather than values recovered from the run."),
]

TBL_PR = (
    '<w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblBorders>'
    '<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '<w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '<w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
    '</w:tblBorders><w:tblCellMar><w:left w:w="10" w:type="dxa"/>'
    '<w:right w:w="10" w:type="dxa"/></w:tblCellMar>'
    '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" '
    'w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
)
CELL_MAR = ('<w:tcMar><w:top w:w="50" w:type="dxa"/><w:left w:w="60" w:type="dxa"/>'
            '<w:bottom w:w="50" w:type="dxa"/><w:right w:w="60" w:type="dxa"/>'
            '</w:tcMar><w:vAlign w:val="center"/>')
S16_WIDTHS = [1900, 2100, 1250, 1250, 1300, 1560]


def esc(t):
    return (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def cell(text, w, head=False):
    shd = '<w:shd w:val="clear" w:color="auto" w:fill="D9D9D9"/>' if head else ""
    rpr = ("<w:rPr><w:rFonts w:ascii=\"Times New Roman\" w:cs=\"Times New Roman\" "
           "w:eastAsia=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/>"
           + ("<w:b/><w:bCs/>" if head else '<w:b w:val="false"/><w:bCs w:val="false"/>')
           + '<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>')
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}{CELL_MAR}</w:tcPr>'
            '<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
            '<w:jc w:val="left"/></w:pPr>'
            f'<w:r>{rpr}<w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>'
            f'</w:tc>')


def clone_row(template, values):
    """Reuse an existing row's formatting, swapping in the new cell text.

    Table S7's cells carry explicit fonts and spacing, so a generic row would
    look foreign beside them. Each cell keeps its first run and loses any
    others, which is where its old text lived.
    """
    cells = re.findall(r'<w:tc>.*?</w:tc>', template, re.S)
    if len(cells) != len(values):
        sys.exit(f"template has {len(cells)} cells, got {len(values)} values")
    out = ""
    for tc, val in zip(cells, values):
        runs = list(re.finditer(r'<w:r>.*?</w:r>', tc, re.S))
        if not runs:
            sys.exit("template cell carries no run")
        first = runs[0].group(0)
        new = re.sub(r'(<w:t[^>]*>).*?(</w:t>)',
                     lambda mm: mm.group(1) + esc(val) + mm.group(2),
                     first, count=1, flags=re.S)
        tc = tc[:runs[0].start()] + new + tc[runs[0].end():]
        for extra in reversed(runs[1:]):
            tc = tc[:extra.start()] + tc[extra.end():]
        out += tc
    return "<w:tr>" + out + "</w:tr>"


def caption(text):
    return ('<w:p><w:pPr><w:spacing w:before="200" w:after="100" w:line="276" '
            'w:lineRule="auto"/><w:jc w:val="both"/></w:pPr><w:r>'
            '<w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
            f'<w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>')


def contents_line(text):
    return ('<w:p><w:pPr><w:spacing w:line="276" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>')


def picture(rid, png, width_in, n):
    """An inline image scaled to width_in inches, aspect preserved."""
    w, h = Image.open(png).size
    cx = int(width_in * EMU)
    cy = int(cx * h / w)
    return ('<w:p><w:pPr><w:spacing w:after="60" w:before="160"/>'
            '<w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            '<wp:effectExtent t="0" r="0" b="0" l="0"/>'
            f'<wp:docPr id="{n}" name="" descr="" title=""/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:nvPicPr><pic:cNvPr id="0" name="" descr=""/><pic:cNvPicPr>'
            '<a:picLocks noChangeAspect="1" noChangeArrowheads="1"/>'
            '</pic:cNvPicPr></pic:nvPicPr><pic:blipFill>'
            f'<a:blip r:embed="{rid}" cstate="none"/><a:srcRect/>'
            '<a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            '<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline>'
            '</w:drawing></w:r></w:p>')


def table_s16():
    """Built from the deposited CSV so the table cannot drift."""
    path = f"{REPO}/results/phase7_11_vina_by_peptide.csv"
    if not os.path.exists(path):
        sys.exit(f"missing {path}: run phase7.11_vina_rescore.py first")
    rows = list(csv.DictReader(open(path)))
    order = sorted(rows, key=lambda r: float(r["vina_total_best_cluster_mean"]))
    head = ("<w:tr><w:trPr><w:tblHeader/></w:trPr>"
            + cell("Peptide", S16_WIDTHS[0], True)
            + cell("Role", S16_WIDTHS[1], True)
            + cell("HADDOCK", S16_WIDTHS[2], True)
            + cell("Vina total", S16_WIDTHS[3], True)
            + cell("Vina interm.", S16_WIDTHS[4], True)
            + cell("Vina per heavy atom", S16_WIDTHS[5], True)
            + "</w:tr>")
    body = ""
    for r in order:
        body += ("<w:tr>"
                 + cell(r["peptide"], S16_WIDTHS[0])
                 + cell(r["role"], S16_WIDTHS[1])
                 + cell(f'{float(r["haddock_score"]):.1f}', S16_WIDTHS[2])
                 + cell(f'{float(r["vina_total_best_cluster_mean"]):.2f}', S16_WIDTHS[3])
                 + cell(f'{float(r["vina_inter_best_cluster_mean"]):.2f}', S16_WIDTHS[4])
                 + cell(f'{float(r["vina_per_heavy_atom"]):.3f}'
                        + f' ({r["ligand_heavy_atoms"]})', S16_WIDTHS[5])
                 + "</w:tr>")
    grid = ("<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in S16_WIDTHS)
            + "</w:tblGrid>")
    return "<w:tbl>" + TBL_PR + grid + head + body + "</w:tbl>", len(order)


CAP_S16 = (
 "Table S16. AutoDock Vina rescoring of the HADDOCK poses, which answers the "
 "request for a comparison against a second docking program. All 252 "
 "water-refined models were rescored with Vina 1.2.5 using --score_only, so "
 "the geometry is identical to that scored by HADDOCK and only the function "
 "changes. Vina carries no explicit Coulomb term. Figures are means over the "
 "models of each peptide's best-scoring cluster, in kcal/mol, ordered by Vina "
 "total. Ligand heavy-atom counts are parenthesised. Vina was not used to "
 "search for new poses, because its sampling is parameterised for drug-like "
 "ligands and it is already reported unreliable on peptides shorter than those "
 "docked here. The two functions rank the panel almost independently, at "
 "Spearman +0.14 (P = 0.74, n = 8). Every Vina quantity here is confounded by "
 "peptide length: the total correlates with length at +0.74 (P = 0.038), the "
 "intermolecular term at -0.87 (P = 0.005) and the per-heavy-atom figure at "
 "+0.95. Diprotin A is the shortest peptide in the panel at three residues, so "
 "its rise from last under HADDOCK to third under Vina is consistent with size "
 "alone. None of these figures is a binding affinity. Reproduced in "
 "phase7.11_vina_rescore.py."
)

CAP_S7FIG = (
 "Figure S7. The ordering of the docked panel is set by the weight on one term. "
 "HADDOCK's water-refinement score is the fixed linear combination 1.0 E_vdw + "
 "0.2 E_elec + 1.0 E_desolv + 0.1 E_AIR, so the electrostatic weight can be "
 "varied analytically on the deposited energies without redocking. The "
 "published weighting reproduces all eight published scores to within 7e-05, "
 "which is asserted before any swept value is reported. (a) Score against "
 "electrostatic weight. The shaded band spans the weights at which the three "
 "model-rejected comparators cross the reference inhibitors. (b) Rank against "
 "the same weight. With the term switched off the three comparators occupy the "
 "last three places; at the published weight of 0.2 they sit fourth, fifth and "
 "seventh; at 0.5 they take the top three. Each crosses Diprotin A between "
 "0.072 and 0.095, below the published default, and draws level with IPAVF "
 "between 0.203 and 0.237, which straddles it. Geometry, peptides and the other "
 "three terms are held fixed throughout, so the weight is the only variable. "
 "Reproduced in phase7.10_electrostatic_weight_sweep.py."
)

CAP_S8FIG = (
 "Figure S8. The docking protocol recovered an approximately correct pose for "
 "the one panel peptide whose bound structure is known, then scored it last. "
 "Diprotin A is crystallised with human DPP-IV in 1WCY at 2.2 A, which models "
 "no covalency and is therefore the fair comparator, and in 1NU8 at 2.50 A as a "
 "tetrahedral intermediate at Ser630. Each docked model's own receptor chain is "
 "superposed on the crystal receptor over 726 shared CA atoms, that transform "
 "is applied to the peptide, then the peptide is compared where it lands, so "
 "these are ligand RMSDs in the receptor frame and the peptide is never fitted. "
 "All 28 output models are shown rather than the closest. Against 1WCY the "
 "scored pose lies 2.17 A from the crystallographic peptide in backbone RMSD, "
 "second closest of the 28, and places its free alpha-amino nitrogen 3.59 A "
 "from the Glu205 and Glu206 carboxylates against 2.61 A in the crystal. The "
 "comparison against 1NU8 agrees at 2.19 A. No model reaches the 2 A criterion "
 "conventionally applied to peptide docking and the median across the 28 is "
 "6.6 A, so the ensemble as a whole is not near-native and only the scored "
 "cluster approaches it. Reproduced in phase7.12_pose_vs_crystal.py."
)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out_dir = sys.argv[1], sys.argv[2]
    work = os.path.join(out_dir, "_si_work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        z.extractall(work)

    doc = os.path.join(work, "word/document.xml")
    x = open(doc, encoding="utf-8").read()

    # 1. plain replacements
    for old, new in FIX:
        n = x.count(old)
        if n != 1:
            sys.exit(f"expected 1 occurrence, found {n}: {old[:60]!r}")
        x = x.replace(old, new)
    print(f"applied {len(FIX)} replacements")

    # 2. two new rows in Table S7, after the binding-site row
    m = re.search(r'<w:tr(?: [^>]*)?>(?:(?!</w:tr>).)*?'
                  + re.escape(f'<w:t xml:space="preserve">{AFTER_ROW}</w:t>')
                  + r'(?:(?!</w:tr>).)*?</w:tr>', x, re.S)
    if not m:
        sys.exit(f"Table S7 row {AFTER_ROW!r} not found")
    added = "".join(clone_row(m.group(0), r) for r in NEW_ROWS)
    x = x[:m.end()] + added + x[m.end():]
    print(f"inserted {len(NEW_ROWS)} rows into Table S7 after {AFTER_ROW!r}")

    # 3. Table S16, placed where Table S15 ends and the figure captions begin
    tbl, nrow = table_s16()
    anchor = "Figure S1. Four published ADP predictors"
    hits = [mm for mm in re.finditer(r'<w:p(?: [^>]*)?>.*?</w:p>|<w:p(?: [^>]*)?/>',
                                     x, re.S) if anchor in mm.group(0)]
    if len(hits) != 1:
        sys.exit(f"{anchor!r} matched {len(hits)} paragraphs")
    at = hits[0].start()
    x = x[:at] + "<w:p/>" + caption(CAP_S16) + tbl + "<w:p/>" + x[at:]
    print(f"added Table S16 with {nrow} data rows")

    # 4. the two new figures, appended after Figure S6 so nothing renumbers
    figs = [("rId901", f"{REPO}/figures/phase7_10_weight_sweep_combined.png",
             4.8, CAP_S7FIG, 901),
            ("rId902", f"{REPO}/figures/phase7_12_pose_vs_crystal.png",
             6.0, CAP_S8FIG, 902)]
    block = ""
    rels_add = ""
    for rid, png, wide, cap, n in figs:
        if not os.path.exists(png):
            sys.exit(f"missing figure {png}")
        base = os.path.basename(png)
        shutil.copy(png, os.path.join(work, "word/media", base))
        rels_add += (f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats'
                     f'.org/officeDocument/2006/relationships/image" '
                     f'Target="media/{base}"/>')
        block += picture(rid, png, wide, n) + caption(cap)
    i = x.rindex("<w:sectPr>")
    x = x[:i] + block + x[i:]

    rels_path = os.path.join(work, "word/_rels/document.xml.rels")
    r = open(rels_path, encoding="utf-8").read()
    r = r.replace("</Relationships>", rels_add + "</Relationships>")
    open(rels_path, "w", encoding="utf-8").write(r)
    print(f"appended {len(figs)} figures and their relationships")

    # 5. contents list
    for after, line in [
        ("Table S15. Selection stability of the shortlist across the five "
         "fine-tuning seeds",
         "Table S16. AutoDock Vina rescoring of the HADDOCK poses"),
        ("Figure S6. Both safety tools flag short peptides at higher rates",
         "Figure S7. The ordering of the docked panel is set by the weight on "
         "one term"),
    ]:
        mm = re.search(r'<w:p(?: [^>]*)?>(?:(?!</w:p>).)*?' + re.escape(after)
                       + r'(?:(?!</w:p>).)*?</w:p>', x, re.S)
        if not mm:
            sys.exit(f"contents anchor not found: {after[:50]!r}")
        x = x[:mm.end()] + contents_line(line) + x[mm.end():]
    # S8 goes after the S7 line just inserted
    mm = re.search(r'<w:p(?: [^>]*)?>(?:(?!</w:p>).)*?'
                   + re.escape("Figure S7. The ordering of the docked panel")
                   + r'(?:(?!</w:p>).)*?</w:p>', x, re.S)
    x = x[:mm.end()] + contents_line(
        "Figure S8. The docked Diprotin A pose against its crystal structures"
    ) + x[mm.end():]
    print("added 3 contents lines")

    open(doc, "w", encoding="utf-8").write(x)

    # repack, original entry order first so the package stays well formed
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "ADP_supporting_information_4th_draft.docx")
    extra = sorted(set(
        os.path.relpath(os.path.join(dp, f), work)
        for dp, _, fs in os.walk(work) for f in fs) - set(names))
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names + extra:
            z.write(os.path.join(work, n), n)
    shutil.rmtree(work, ignore_errors=True)
    print(f"{os.path.basename(dst)}: written, {len(names) + len(extra)} parts")


if __name__ == "__main__":
    main()
