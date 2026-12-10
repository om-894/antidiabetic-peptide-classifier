"""
Fourth-draft revisions, answering the JCIM reviewer, rendered clean and tracked.

One edit table, two outputs, as for the third draft. Paragraphs are addressed by
index in the SUBMITTED file, which is the copy pulled from Publication Center,
and every target's opening words are asserted before it is touched.

The submitted file carries no revision marks, so the tracked copy generated here
shows this round's changes only, which is what the journal asks be uploaded as
Supporting Information for Review.

Three groups of edits:

  1. Reviewer comment 1. Table 4's role column is relabelled, since it still read
     "+ve control" and "-ve control" while the prose already called the same
     peptides reference inhibitors and rejected peptides. The caption gains the
     two concessions the reviewer asks for, that the three peptides' DPP-IV
     activity is unknown and that selecting on classifier confidence enriched
     them for charge. Six passages that generalised beyond the eight docked
     peptides are narrowed, which also resolves a contradiction between the
     Section 4 preamble and Section 4.2.
  2. Reviewer comment 2. The docked Diprotin A pose is compared against its two
     crystal structures, which the submitted manuscript had no equivalent of.
  3. Reviewer comment 3. The poses are rescored with AutoDock Vina.

New references are appended as 50 to 53 so nothing renumbers.

INPUTS   the submitted .docx body, runs merged
OUTPUTS  the clean and tracked document.xml bodies
"""

import re
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from tracked_render import (tracked_paragraph, inserted_paragraph, Ids,
                            new_tokens, esc)

PARA = re.compile(r'<w:p(?: [^>]*)?>.*?</w:p>|<w:p(?: [^>]*)?/>', re.S)
AUTHOR = "Oliver McQuillan"
DATE = "2026-12-08T00:00:00Z"
BODY_PPR = ('<w:pPr><w:spacing w:line="480" w:lineRule="auto"/>'
            '<w:jc w:val="both"/></w:pPr>')


def ptext(p):
    return "".join(re.findall(r'<w:t(?: [^>]*)?>(.*?)</w:t>', p, re.S))


def _group(tokens):
    out, buf, cur = [], [], None
    for tok, rpr in tokens:
        if rpr != cur and buf:
            out.append((cur, "".join(buf)))
            buf = []
        cur = rpr
        buf.append(tok)
    if buf:
        out.append((cur, "".join(buf)))
    return out


def clean_runs(text):
    return "".join(f'<w:r>{rpr}<w:t xml:space="preserve">{esc(t)}</w:t></w:r>'
                   for rpr, t in _group(new_tokens(text)))


def clean_paragraph(para, text):
    m = re.search(r'<w:pPr>.*?</w:pPr>', para, re.S)
    ppr = m.group(0) if m else ""
    return (f"{re.match(r'<w:p(?: [^>]*)?>', para).group(0)}{ppr}"
            f"{clean_runs(text)}</w:p>")


def clean_inserted(text, ppr):
    return f"<w:p>{ppr}{clean_runs(text)}</w:p>"


# --------------------------------------------------------------------------- #
# REPLACEMENTS: index -> (expected opening words, replacement text)
# --------------------------------------------------------------------------- #

REPLACE = {

# --- title page: the corresponding author's email, which ACS asked for -----
2: ("†Department of Chemistry",
    "†Department of Chemistry, University of York, Heslington, York YO10 5DD, "
    "United Kingdom. ††School of Physics, Engineering and Technology, "
    "University of York, Heslington Lane, York YO10 5DD, United Kingdom"),

# --- intro: the docking claim is about this panel (reviewer comment 1) -----
12: ("We then trace the residual.",
     "We then trace the residual. Length is closed here by construction and "
     "bioactive-database provenance by the hard negatives, but net charge is "
     "not, surfacing in three independent places: the errors of the model "
     "trained here, the feature attributions of its tree counterpart and the "
     "decisions of the published state of the art. It also selects the screen "
     "output. In the eight-peptide panel docked here it moves the "
     "structure-based score the other way, which bounds what a two-method "
     "screen of this shape can confirm."),

13: ("Three recommendations follow, and we state them",
     "Three recommendations follow, and we state them as this work's "
     "transferable output rather than as caveats. A negative class should be "
     "matched on every descriptor that separates its source database from the "
     "positives, not on length alone (Section 4.1). A workflow pairing a "
     "sequence classifier with structure-based scoring should report the "
     "electrostatic share of every docking score, because in the panel docked "
     "here the two stages responded to charge in opposite directions, so their "
     "apparent agreement is partly an artefact of that disagreement "
     "(Section 4.2). And a shortlist drawn from a parameter-efficient fine-tune "
     "should be reported across seeds rather than from a single fit "
     "(Section 4.3)."),

# --- 4 preamble: it claimed all three recommendations generalise -----------
94: ("Three recommendations follow, and each generalises",
     "Three recommendations follow. The first and third follow from how the "
     "data was assembled and scored rather than from the target, so neither is "
     "specific to DPP-IV. The second rests on one panel of eight peptides "
     "against one target and is offered as a caution for screens of this shape "
     "rather than as a measured property of docking."),

# --- 4.2 heading and body: scope to the panel ------------------------------
97: ("4.2. Counter-Directional Charge Bias in Hybrid Workflows",
     "4.2. Counter-Directional Charge Response in This Panel"),

98: ("Charge moves the classifier and the docking",
     "Charge moved the classifier and the docking in opposite directions in "
     "this panel, so on a charged sequence neither checked the other. A screen "
     "that filters on the classifier and ranks on the docking would inherit "
     "both tendencies at once. A cationic peptide is penalised at the first "
     "step while attracting a more favourable score at the second, so clearing "
     "both marks it neutral enough to escape two biases rather than confirmed "
     "by two methods, while a cationic true binder could be rejected before it "
     "ever reaches the docking. The site presents Glu205, Glu206, Asp545 and "
     "Asp663 against two basic residues, so where the enzyme reads that charge "
     "at one atom in one position, HADDOCK's E_elec sums it anywhere across "
     "the interface.^{31,47} Ranking on the raw HADDOCK score would have placed "
     "all three model-rejected comparators above Diprotin A (Section 3.4), so "
     "the total score does not show this. The composition of the score does, "
     "which is why Table 4 reports it beside every entry. What fails here is "
     "the scoring rather than the search: the same protocol placed Diprotin A "
     "within 2.17 Å of its crystallographic pose and still ranked it last of "
     "the eight. This rests on one panel of eight peptides against one target, "
     "in which charge and size cannot be separated, so it is a caution for "
     "screens of this shape rather than a measured property of docking in "
     "general. The practical step is cheap: report the electrostatic share "
     "beside every score, include confidently rejected peptides in the panel "
     "and check the charge distribution of a shortlist against its source pool."),

# --- conclusions: the unhedged main clause ---------------------------------
103: ("Length-matching and GO-filtered proteome fragments",
      "Length-matching and GO-filtered proteome fragments close two shortcuts. "
      "Net charge remains, the same association appearing in the errors of the "
      "model trained here, in the SHAP attributions of its tree counterpart and "
      "in the decisions of the published state of the art, so all three score a "
      "property of the negative class as part of what they call activity. It "
      "also shapes the output: the 412 prioritised candidates average −0.79 in "
      "net charge against −0.11 across the candidates they came from. In the "
      "panel docked here the structure-based score carried the opposite bias, "
      "placing three confidently rejected cationic peptides above Diprotin A on "
      "electrostatics of −236 to −312, so within this panel neither method "
      "checks the other on a charged sequence and a screen using both should "
      "report the electrostatic share of every docking score rather than the "
      "total alone. Under a family-aware partition the measured advantages "
      "shrink, the negative-class AUC gap narrowing from 0.180 to 0.074, while "
      "the gap in deployment error holds at 20.6 points. Part of what an "
      "ordinary split reports is therefore a property of the split. The "
      "behaviour that matters in a screen is the part that survives."),

# --- Table 4 caption: the two concessions the reviewer asks for ------------
220: ("Table 4. Best-Cluster HADDOCK Scores",
     "**Table 4. Best-Cluster HADDOCK Scores and Component Energies for the "
     "Eight Docked Peptides, Ordered from Most to Least Favourable.** The van "
     "der Waals (vdW), electrostatic (Elec), desolvation (Desolv) and "
     "restraint-violation (AIR) energies are unweighted, so the score is "
     "recovered from them as 1.0 E_vdw + 0.2 E_elec + 1.0 E_desolv + 0.1 E_AIR. "
     "Energies are in kcal/mol and a more negative score is better. The HADDOCK "
     "score itself is left unitless by its developers, so it is not read as a "
     "binding affinity. Each energy is the mean over the four models of the "
     "best-scoring cluster and SD is the population standard deviation of those "
     "models' scores. Cluster Z is the best-cluster mean minus the mean of all "
     "cluster means, divided by the population standard deviation, recomputed "
     "here rather than taken from the server. Electrostatic share is the "
     "weighted electrostatic term as a percentage of the weighted terms that "
     "favour binding, so within this panel a high value marks a pose whose "
     "score is dominated by the charge term rather than by shape. E_desolv "
     "scores the water displaced when the two surfaces meet, and a positive "
     "value is unfavourable. Buried surface area is omitted because the "
     "water-refinement function does not include it. The three model-rejected "
     "comparators are peptides the consensus classifier scored below 0.01; "
     "their activity against DPP-IV is unknown and they are not reported as "
     "inactive. Selecting them on classifier confidence also selected for "
     "charge, since they average +2.01 in net charge where the 45 held-out hard "
     "negatives average +0.01, so they are a comparator set rather than an "
     "independent control. Charge and length are not separable across these "
     "eight peptides, which is why the charge reading is supported by the "
     "weight sweep of Figure 6c rather than by the panel alone."),
}

# Table 4 role cells, each its own paragraph
for _idx, _old, _new in [
    (251, "+ve control", "reference inhibitor"),
    (261, "−ve control", "model-rejected comparator"),
    (271, "−ve control", "model-rejected comparator"),
    (291, "−ve control", "model-rejected comparator"),
    (301, "+ve control", "reference inhibitor"),
]:
    REPLACE[_idx] = (_old, _new)


# --------------------------------------------------------------------------- #
# INSERTIONS: index -> list of new paragraphs placed after it
# --------------------------------------------------------------------------- #

INSERT_AFTER = {

# --- title page: ACS asked for the email on page one -----------------------
2: ["*Corresponding author. Manish Chauhan, School of Physics, Engineering and "
    "Technology, University of York, Heslington Lane, York YO10 5DD, United "
    "Kingdom. Email: manish.chauhan@york.ac.uk"],

# --- 3.4 results: the weight sweep, the rescore and the pose control ------
79: [
 "How much of that ordering rests on the electrostatic term alone can be asked "
 "without redocking, because the water-refinement score is a fixed linear "
 "combination of the four energies Table 4 reports unweighted. Sweeping the "
 "electrostatic weight from zero to one while holding the other three at their "
 "published values reorders the panel (Figure S7). With the term switched off "
 "the three model-rejected comparators occupy the last three places, at −4.5 to "
 "−14.7 against −91.8 for the Tier-1 lead. At the published weight of 0.2 they "
 "sit fourth, fifth and seventh. At 0.5 they take the top three. Each crosses "
 "Diprotin A between weights of 0.072 and 0.095, all below the published "
 "default. Each draws level with IPAVF between 0.203 and 0.237, which "
 "straddles it. The ordering of this panel is therefore set by the weight given to one "
 "term rather than being a stable property of the poses.",

 "A scoring function built without that term reads the panel differently but "
 "cannot settle the question. All 252 water-refined models were rescored with "
 "AutoDock Vina, whose function carries no explicit Coulomb contribution "
 "(Section 2.6). The two functions barely agree, at a rank correlation of +0.14 "
 "across the eight peptides (P = 0.74). The ordering moves substantially: "
 "Diprotin A rises from last under HADDOCK to third and both reference "
 "inhibitors enter the top three. That movement cannot be attributed to the "
 "missing Coulomb term, because every Vina quantity available here is "
 "confounded by peptide length. The total correlates with length at Spearman "
 "+0.74 (P = 0.038), longer peptides scoring worse as the torsional penalty on "
 "flexible ligands accumulates, the intermolecular term alone runs the other "
 "way at −0.87 and the per-heavy-atom figure is close to a pure length "
 "surrogate at +0.95. Diprotin A is the shortest peptide in the panel at three "
 "residues, so its rise is consistent with size alone. Across a panel spanning "
 "3 to 32 residues no Vina quantity isolates charge, which is the same "
 "confound that limits the panel under HADDOCK. The rescoring is therefore "
 "reported as a test of how stable the ordering is between two functions, not "
 "as evidence about charge. What tests the electrostatic contribution is the "
 "sweep above, which holds the poses, the peptides and the other three terms "
 "fixed and varies only the weight.",
],

81: [
 "Whether the protocol recovers a pose that is already known can be tested "
 "within this panel, since Diprotin A has been crystallised in complex with "
 "DPP-IV (Section 2.6). Measured against 1WCY, the model the reported score "
 "comes from lies 2.17 Å from the crystallographic peptide in backbone RMSD, "
 "second closest of the 28 output models. It reproduces the recognition "
 "contact: its free α-amino nitrogen sits 3.59 Å from the Glu205 and Glu206 "
 "carboxylates against 2.61 Å in the crystal. The comparison against 1NU8 "
 "agrees at 2.19 Å. No model reaches the 2 Å criterion conventionally applied "
 "to peptide docking and the median across the 28 is 6.6 Å, so the ensemble as "
 "a whole is not near-native and only the scored cluster approaches it "
 "(Figure S8). The protocol therefore located and selected an approximately "
 "correct pose for the one peptide here whose bound structure is known, then "
 "scored it last of the eight. What fails in this panel is the scoring rather "
 "than the search. That also bears on the lead: since the protocol reproduces "
 "the Glu-Glu recognition where it is real, the 6.5 Å separation reported for "
 "FVAPFPEVF in Section 3.5 is a property of that pose rather than of the "
 "restraints.",
],

# --- 2.6 methods: how the two new controls were run ------------------------
47: [
 "Two controls were added in revision. The first asks whether the protocol "
 "recovers a pose that is known. Diprotin A has been crystallised in complex "
 "with human DPP-IV twice, non-covalently in 1WCY at 2.2 Å and trapped as a "
 "tetrahedral intermediate on Ser630 in 1NU8 at 2.50 Å.^{50,51} Since HADDOCK "
 "models no covalency, 1WCY is the comparator and 1NU8 is reported alongside "
 "it. Each output model's own receptor chain was superposed on the crystal "
 "receptor over the CA atoms of the 726 residues they share, that transform "
 "was applied to the docked peptide, then the peptide was compared where it "
 "landed. The peptide itself is never fitted, so the figures reported are "
 "ligand RMSDs in the receptor frame rather than shape comparisons. All 28 "
 "models are reported rather than the closest.",

 "The second control asks whether the panel's ordering survives a scoring "
 "function built without an electrostatic term. All 252 water-refined models "
 "were rescored with AutoDock Vina 1.2.5,^{52} whose function is assembled from "
 "steric, hydrophobic and hydrogen-bonding terms and carries no explicit "
 "Coulomb term. Vina was used to score the existing poses and not to search "
 "for new ones, because its sampling is parameterised for drug-like ligands "
 "and a published assessment finds it already unreliable on peptides shorter "
 "than those docked here.^{53} Receptor and peptide chains were separated from "
 "each model, converted at pH 7.4 with Open Babel and scored with --score_only. "
 "Both the total and a per-heavy-atom figure are reported and neither is read "
 "as a binding affinity. How each depends on peptide length across this panel "
 "is reported in Section 3.4, because that dependence bounds what the "
 "comparison can establish.",
],
}


# new references, appended so nothing renumbers
NEW_REFS = [
 "(50) Hiramatsu, H.; Yamamoto, A.; Kyono, K.; Higashiyama, Y.; Fukushima, C.; "
 "Shima, H.; Sugiyama, S.; Inaka, K.; Shimizu, R. The Crystal Structure of "
 "Human Dipeptidyl Peptidase IV (DPPIV) Complex with Diprotin A. Biol. Chem. "
 "2004, 385, 561–564.",
 "(51) Thoma, R.; Löffler, B.; Stihle, M.; Huber, W.; Ruf, A.; Hennig, M. "
 "Structural Basis of Proline-Specific Exopeptidase Activity as Observed in "
 "Human Dipeptidyl Peptidase-IV. Structure 2003, 11, 947–959.",
 "(52) Eberhardt, J.; Santos-Martins, D.; Tillack, A. F.; Forli, S. AutoDock "
 "Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. "
 "J. Chem. Inf. Model. 2021, 61, 3891–3898.",
 "(53) Rentzsch, R.; Renard, B. Y. Docking Small Peptides Remains a Great "
 "Challenge: An Assessment Using AutoDock Vina. Brief. Bioinform. 2015, 16, "
 "1045–1056.",
]


def apply(x, tracked, ref_index=None):
    """Return a revised document body, clean or tracked."""
    spans = [(m.start(), m.end(), m.group(0)) for m in PARA.finditer(x)]

    fails = []
    for i, (expect, _) in REPLACE.items():
        if i >= len(spans) or not ptext(spans[i][2]).lstrip().startswith(expect):
            got = ptext(spans[i][2])[:70] if i < len(spans) else "<out of range>"
            fails.append(f"para {i}: expected {expect[:45]!r}, found {got!r}")
    if fails:
        print("FAILED:")
        for f in fails:
            print("  " + f)
        sys.exit(1)

    ids = Ids()
    inserts = dict(INSERT_AFTER)
    if ref_index is not None:
        inserts.setdefault(ref_index, []).extend(NEW_REFS)

    touched = sorted(set(REPLACE) | set(inserts))
    edits = []
    for i in touched:
        para = spans[i][2]
        out = para
        if i in REPLACE:
            new = REPLACE[i][1]
            out = (tracked_paragraph(para, new, AUTHOR, DATE, ids) if tracked
                   else clean_paragraph(para, new))
        for text in inserts.get(i, []):
            # match the paragraph being followed, so inserted body text keeps
            # the double spacing and justification of the section around it
            m = re.search(r'<w:pPr>.*?</w:pPr>', para, re.S)
            ppr = m.group(0) if m else BODY_PPR
            out += (inserted_paragraph(text, ppr, AUTHOR, DATE, ids) if tracked
                    else clean_inserted(text, ppr))
        edits.append((spans[i][0], spans[i][1], out))

    for start, end, text in sorted(edits, key=lambda e: -e[0]):
        x = x[:start] + text + x[end:]
    return x
