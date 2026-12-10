"""
Build the point-by-point response to Reviewer 1 for JCIM ci-2026-03832w.

A new document rather than an edit, so python-docx builds it directly. The
reviewer's text is reproduced verbatim in italics with the response beneath it,
which is what the decision letter asks for. Items the corresponding author has
to action in the submission system rather than in the manuscript are marked.

Usage:  python make_response_4th.py [out_dir]

OUTPUTS  ADP_response_to_reviewers_4th_draft.docx
"""

import os
import sys

import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ACTION = RGBColor(0xB0, 0x30, 0x00)


def new_doc():
    d = docx.Document()
    s = d.styles["Normal"]
    s.font.name = "Calibri"
    s.font.size = Pt(11)
    for sec in d.sections:
        sec.left_margin = sec.right_margin = Inches(1.0)
        sec.top_margin = sec.bottom_margin = Inches(0.9)
    return d


def para(d, text, bold=False, italic=False, space=6, align=None, size=None,
         indent=0.0):
    p = d.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space)
    p.paragraph_format.left_indent = Inches(indent)
    if align:
        p.alignment = align
    return p


def action(d, text):
    p = d.add_paragraph()
    r = p.add_run(text)
    r.font.color.rgb = ACTION
    r.bold = True
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.25)
    return p


def comment(d, label, text):
    p = d.add_paragraph()
    p.add_run(f"{label} ").bold = True
    r = p.add_run(text)
    r.italic = True
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    return p


def response(d, paras):
    for i, t in enumerate(paras):
        p = d.add_paragraph()
        if i == 0:
            p.add_run("Response. ").bold = True
        p.add_run(t)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.left_indent = Inches(0.25)


def build():
    d = new_doc()
    para(d, "Response to Reviewer Comments", bold=True, size=14)
    para(d, "Manuscript ci-2026-03832w. Negative-Class Design Reveals a "
            "Net-Charge Shortcut in Anti-Diabetic Peptide Prediction",
         italic=True, space=10)
    para(d, "Oliver McQuillan and Manish Chauhan. Prepared 8 December 2026.",
         space=14)
    para(d, "We thank the reviewer for three comments that all land on the "
            "docking section, which is where the manuscript was weakest. Each "
            "is reproduced in italics below with the change made beneath it. "
            "Section and table numbers refer to the revised manuscript. "
            "One new main-text figure (Figure 7), one new "
            "supporting figure (S7) and one new supporting table (S16) "
            "carry the new analyses. Every number in them is produced by a "
            "named script that reads the deposited files, so nothing is "
            "transcribed by hand. The marked copy of the manuscript is uploaded "
            "as Supporting Information for Review Only.", space=14)

    para(d, "Summary of what changed", bold=True, space=6)
    for t in [
        "The three cationic peptides are relabelled as model-rejected "
        "comparators throughout, and the fact that their DPP-IV activity is "
        "unknown is now stated where they are introduced.",
        "The broader claim about charge bias in docking is narrowed to this "
        "workflow and this panel, which also removes a contradiction between "
        "the Section 4 preamble and Section 4.2 in the submitted version.",
        "The electrostatic weight is swept analytically over the deposited "
        "energies, which is the ranking test the reviewer asked for and needs "
        "no new docking (new Figure S7, Section 3.4).",
        "The docked Diprotin A pose is compared against its two experimental "
        "structures, 1WCY and 1NU8, which adds the pose-validation control the "
        "submitted version lacked (new main-text Figure 7, Sections 2.6 "
        "and 3.4).",
        "All 252 water-refined poses are rescored with AutoDock Vina (new "
        "Table S16, Section 3.4).",
        "The corresponding author's email now appears on the first page, as "
        "the editorial office requested.",
    ]:
        p = d.add_paragraph(t, style="List Bullet")
        p.paragraph_format.space_after = Pt(4)

    para(d, "", space=4)
    para(d, "Reviewer 1", bold=True, size=12, space=4)

    comment(d, "Comment 1.",
            "The score decomposition shows that electrostatics account for much "
            "of the favorable score of three cationic, model-rejected "
            "fragments. Their DPP-IV activity is unknown, and selection at "
            "consensus scores below 0.01 enriches the panel for the charge "
            "pattern under discussion. Relabel them as model-rejected "
            "comparators in Table 4. If the paper retains a broader claim about "
            "charge bias in docking, include length-matched comparators "
            "spanning charge and show how rankings change with the "
            "electrostatic weight.")
    response(d, [
        "We accept all four points and have acted on each.",

        "Relabelling. The three peptides were labelled negative controls in "
        "Table 4 while the body text already called them rejected peptides, so "
        "the table contradicted its own prose. They are now model-rejected "
        "comparators in Table 4, in the Table 4 caption, in Methods 2.6 and in "
        "Supporting Table S7. For symmetry the two documented inhibitors are "
        "now reference inhibitors rather than positive controls, which matches "
        "the wording already used in the text.",

        "Unknown activity. The Table 4 caption now states that these three "
        "peptides were selected on classifier confidence below 0.01, that their "
        "activity against DPP-IV is unknown and that they are not reported as "
        "inactive.",

        "Selection enrichment. This is correct and we now quantify it from our "
        "own deposited data rather than conceding it in general terms. The "
        "three docked comparators carry a mean net charge of +2.008 at pH 7.4 "
        "against +0.007 across all 45 held-out hard negatives, so selecting on "
        "classifier confidence selected for the charge pattern under "
        "discussion. Section 3.4 now says so, and states that this is what "
        "makes the docking panel non-independent of the classifier.",

        "The broader claim. We have taken the first option the reviewer offers "
        "and narrowed the claim rather than adding length-matched comparators, "
        "for a reason we now state in the paper: this panel cannot separate "
        "charge from size. Peptide length and buried surface area correlate at "
        "Spearman 0.964 (P = 0.0001) across the eight, and the three cationic "
        "peptides are 5, 8 and 9 residues while the anionic leads are 9, 21 and "
        "32. Adding further dockings to a panel with that confound would not "
        "resolve it. The claim is now scoped to workflows of this shape rather "
        "than to docking in general, which also removes a contradiction in the "
        "submitted version, where the Section 4 preamble said all three "
        "recommendations generalise beyond DPP-IV while Section 4.2 described "
        "the finding as a caution for workflows of this shape rather than a "
        "measured property of docking.",

        "We have, however, done the second thing the reviewer asks for, which "
        "is to show how the rankings change with the electrostatic weight. This "
        "needs no new docking. HADDOCK's water-refinement score is the fixed "
        "linear combination 1.0 E_vdw + 0.2 E_elec + 1.0 E_desolv + 0.1 E_AIR, "
        "and Table 4 already reports the four energies unweighted, so the "
        "weight can be varied analytically on the deposited values. We assert "
        "that the published weighting reproduces all eight published scores to "
        "within 7e-05 before reporting any swept value. With the electrostatic "
        "term switched off the three comparators occupy the last three places; "
        "at the published weight of 0.2 they sit fourth, fifth and seventh; at "
        "0.5 they take the top three. Each crosses Diprotin A between weights "
        "of 0.072 and 0.095, below the published default, and draws level with "
        "IPAVF between 0.203 and 0.237, which straddles it. This is a "
        "controlled test, because geometry, peptides and the other three terms "
        "are held fixed and the weight is the only variable. It is now Figure "
        "S7, with the result in Section 3.4, and it is what the narrowed claim "
        "rests on.",
    ])

    comment(d, "Comment 2.",
            "A comparison with an experimental peptide-bound structure could "
            "assess pose geometry, while a substrate-concentration series would "
            "be needed to assign an inhibition mechanism.")
    response(d, [
        "We have added the pose comparison. We cannot run the "
        "substrate-concentration series and have made the limit explicit "
        "instead of implying otherwise.",

        "Pose geometry. Diprotin A is already in the docked panel and is "
        "crystallised with human DPP-IV twice, in 1WCY at 2.2 A and in 1NU8 at "
        "2.50 A. We take 1WCY as the fair comparator because HADDOCK models no "
        "covalency while 1NU8 is trapped as a tetrahedral intermediate at "
        "Ser630. Each docked model's own receptor chain is superposed on the "
        "crystal receptor over 726 shared CA atoms, that transform is applied "
        "to the peptide, then the peptide is compared where it lands, so these "
        "are ligand RMSDs in the receptor frame and the peptide is never "
        "fitted. All 28 output models are reported rather than the closest.",

        "The result is mixed and we report it as such. The pose the score comes "
        "from lies 2.17 A from the crystallographic peptide in backbone RMSD, "
        "second closest of the 28, and reproduces the recognition contact, "
        "placing its free alpha-amino nitrogen 3.59 A from the Glu205 and "
        "Glu206 carboxylates against 2.61 A in the crystal. The comparison "
        "against 1NU8 agrees at 2.19 A. Against that, no model reaches the 2 A "
        "criterion conventionally applied to peptide docking and the median "
        "across the 28 is 6.6 A, so the ensemble as a whole is not near-native "
        "and only the scored cluster approaches it. Backbone accuracy and the "
        "Glu205/Glu206 recognition contact move together across the 28 models "
        "at Spearman 0.84, so the scored cluster is near-native rather than "
        "near-native by chance. The protocol therefore "
        "found and selected an approximately correct pose for the one peptide "
        "in the panel whose bound structure is known, then scored that peptide "
        "last of the eight. What fails in this panel is the scoring rather than "
        "the search, which is a sharper statement of the paper's argument than "
        "the submitted version could make. This is new main-text Figure 7, with "
        "the protocol in Methods 2.6 and the result in Section 3.4. The two "
        "figures that followed it are renumbered 8 and 9.",

        "Inhibition mechanism. We agree, and we make no mechanistic claim. This "
        "is a computational study with no assay, so a substrate-concentration "
        "series is outside what we can report. The submitted manuscript already "
        "said that separating the possibilities needs experiment rather than "
        "more docking, and Section 3.5 now states plainly that no inhibition "
        "mechanism is assigned and that an assay reporting competition with "
        "substrate is what would assign one.",
    ])

    comment(d, "Comment 3.",
            "Compare docking results with other docking like autodock vina, "
            "etc.")
    response(d, [
        "Done, and we report an outcome that does not support our own reading, "
        "because we think the reason it does not is worth stating.",

        "All 252 water-refined models were rescored with AutoDock Vina 1.2.5 "
        "using --score_only, so the geometry is identical to that scored by "
        "HADDOCK and only the function changes. Vina was chosen partly because "
        "its function carries no explicit Coulomb term, which looked like a "
        "direct test of whether the cationic advantage is electrostatic in "
        "origin. The results are new Table S16, with the protocol in Methods "
        "2.6 and the reading in Section 3.4.",

        "The two functions rank the panel almost independently, at Spearman "
        "+0.14 (P = 0.74, n = 8). The ordering moves substantially, with "
        "Diprotin A rising from last under HADDOCK to third and both reference "
        "inhibitors entering the top three. We do not claim this as support for "
        "the charge reading, because every Vina quantity available on this "
        "panel is confounded by peptide length. The total correlates with "
        "length at +0.74 (P = 0.038) as the torsional penalty on flexible "
        "ligands accumulates, the intermolecular term alone runs the other way "
        "at -0.87 and the per-heavy-atom figure is close to a pure length "
        "surrogate at +0.95. Diprotin A is the shortest peptide in the panel at "
        "three residues, so its rise is consistent with size alone. This is the "
        "same confound the reviewer identifies in Comment 1, and it is why the "
        "narrowed claim rests on the weight sweep rather than on this "
        "comparison. We report the rescoring as a test of how stable the "
        "ordering is between two scoring functions, which it answers clearly in "
        "the negative.",

        "We did not re-dock with Vina, and say so in Methods 2.6. Its sampling "
        "is parameterised for drug-like ligands, and a published assessment "
        "finds it already unreliable on peptides shorter than those docked "
        "here, so a Vina re-dock of a 32-mer would produce a number we could "
        "not defend. Rescoring fixed geometry avoids that while still comparing "
        "the two functions.",
    ])

    para(d, "", space=4)
    para(d, "Editorial requests", bold=True, size=12, space=4)
    response(d, [
        "The corresponding author's email now appears on the first page. The "
        "asterisk after the corresponding author's name in the submitted "
        "version had no footnote behind it, so the address was missing "
        "entirely. That is corrected.",
        "No external funding was received for this work, which the manuscript "
        "states under Funding Sources.",
    ])
    action(d, "For the corresponding author, in the submission system rather "
              "than in the manuscript: the author-name mismatch the editorial "
              "office raised is in the Publication Center profile, where the "
              "surname appears in the first-name field, and should be "
              "corrected there rather than in the paper; a validated ORCID is "
              "still required from the submitting author; and the no-funding "
              "statement needs mirroring in the submission form.")

    return d


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "ADP_response_to_reviewers_4th_draft.docx")
    build().save(path)
    print(f"{os.path.basename(path)}: written")


if __name__ == "__main__":
    main()
