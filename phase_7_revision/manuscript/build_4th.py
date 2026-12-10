"""
Build the fourth draft, clean and tracked, from the submitted manuscript.

Both come from the one edit table in revise_ms_4th.py, so they cannot drift
apart. The tracked file shows the submitted version against this revision,
which is the marked copy the journal asks be uploaded as Supporting Information
for Review.

The base file is the copy pulled from Publication Center, not either local
third-draft copy: those two differ by a word in the Acknowledgment and only one
of them was submitted.

Usage:  python build_4th.py [submitted.docx] [out_dir]

INPUTS   the submitted .docx
OUTPUTS  ADP_manuscript_JCIM_4th_draft.docx
         ADP_manuscript_JCIM_4th_draft_tracked.docx
"""

import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revise_ms_4th as rev

SKILL = ("/Users/olivermcquillan/Library/Application Support/Claude/"
         "local-agent-mode-sessions/skills-plugin/"
         "8c3daa7b-0fba-4809-855f-18df51b361a2/"
         "2290ba74-5977-4b52-8156-7c3da6ac754b/skills/docx")

SUBMITTED = os.path.expanduser(
    "~/Downloads/7401603_File000001_143913082.docx")


def unpack(src, dst):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    with zipfile.ZipFile(src) as z:
        z.extractall(dst)
    # merge adjacent identically formatted runs, so paragraph text is findable
    subprocess.run([sys.executable, f"{SKILL}/scripts/merge_runs.py", dst],
                   check=True, capture_output=True)


def repack(folder, out):
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, folder))


def last_reference(x):
    """Index of the final numbered reference, which new ones go after."""
    spans = [m.group(0) for m in rev.PARA.finditer(x)]
    hits = [i for i, p in enumerate(spans)
            if re.match(r'\(\d+\)\s', rev.ptext(p).lstrip())]
    if not hits:
        sys.exit("could not find the reference list")
    return hits[-1]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SUBMITTED
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/Downloads")
    work = os.path.join("/private/tmp/claude-501/s/271328015055/scratchpad",
                        "_build4")
    os.makedirs(work, exist_ok=True)
    print(f"base: {src}")

    for tracked in (False, True):
        tag = "tracked" if tracked else "clean"
        folder = os.path.join(work, tag)
        unpack(src, folder)
        doc = os.path.join(folder, "word", "document.xml")
        x = open(doc, encoding="utf-8").read()

        ref_i = last_reference(x)
        if not tracked:
            n_last = rev.ptext([m.group(0) for m in rev.PARA.finditer(x)][ref_i])
            print(f"last reference is paragraph {ref_i}: {n_last[:40]!r}")

        x, n_rep = rev.apply(x, tracked=tracked, ref_index=ref_i)
        open(doc, "w", encoding="utf-8").write(x)

        # the new figure needs its bytes in the package and a relationship to
        # reach them, which the document XML alone cannot carry
        for rid, png, _w, _cap in rev.FIGURE_AFTER.values():
            shutil.copy(png, os.path.join(folder, "word", "media",
                                          os.path.basename(png)))
            rels = os.path.join(folder, "word", "_rels", "document.xml.rels")
            r = open(rels, encoding="utf-8").read()
            if rid not in r:
                r = r.replace("</Relationships>",
                              f'<Relationship Id="{rid}" Type="http://schemas'
                              '.openxmlformats.org/officeDocument/2006/'
                              'relationships/image" '
                              f'Target="media/{os.path.basename(png)}"/>'
                              "</Relationships>")
                open(rels, "w", encoding="utf-8").write(r)

        name = (f"ADP_manuscript_JCIM_4th_draft{'_tracked' if tracked else ''}"
                f".docx")
        repack(folder, os.path.join(out_dir, name))
        n_ins = len(re.findall(r'<w:ins[ >]', x))
        n_del = len(re.findall(r'<w:del[ >]', x))
        n_new = sum(len(v) for v in rev.INSERT_AFTER.values()) + len(rev.NEW_REFS)
        print(f"{name}: {n_rep} paragraphs revised, {n_new} inserted, "
              f"{len(rev.FIGURE_AFTER)} figure(s) added, "
              f"{n_ins} insertion marks, {n_del} deletion marks")


if __name__ == "__main__":
    main()
