#!/usr/bin/env python3
"""Build a sanitised LaTeX submission package for MDPI Remote Sensing.

Source (untouched): paper.tex, lace.bib, figs/, Definitions/
Output:            submission_rs/  (clean tex, pruned bib, .bbl, used figures, class files)
                   submission_rs.zip

Sanitising:
  * full-line comments removed; inline comments cut back to a bare '%'
    (keeps TeX's end-of-line whitespace suppression identical)
  * runs of blank lines collapsed to one
  * lace.bib pruned to cited keys, all %-comments removed
  * only \\includegraphics targets copied
Verification: both versions built with tectonic; pdftotext output must match.

Usage: python3 make_submission.py
"""
import re, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission_rs"
TEX, BIB = ROOT / "paper.tex", ROOT / "lace.bib"
COMMENT = re.compile(r"(?<!\\)%")


def strip_tex(src: str) -> str:
    out = []
    for line in src.split("\n"):
        m = COMMENT.search(line)
        if m:
            code = line[: m.start()]
            if not code.strip():
                continue  # full-line comment: drop line entirely
            # keep bare % if it was glued to code (whitespace suppression), else drop
            line = code + "%" if not code[-1].isspace() else code.rstrip()
        out.append(line.rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def bib_entries(src: str):
    """Yield (key, text) for each @entry, with %-comment lines removed."""
    i = 0
    while (j := src.find("@", i)) != -1:
        if src.startswith("@comment", j) or (j > 0 and src[j - 1] not in "\n"):
            i = j + 1
            continue
        k = src.find("{", j)
        depth, p = 0, k
        while True:
            if src[p] == "{":
                depth += 1
            elif src[p] == "}":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        body = src[j : p + 1]
        key = body[k - j + 1 : body.find(",")].strip()
        lines = [l for l in body.split("\n") if not l.lstrip().startswith("%")]
        yield key, "\n".join(lines)
        i = p + 1


def build(texdir: Path, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["tectonic", "--keep-intermediates", "--keep-logs", "--outdir", str(outdir), "paper.tex"],
        cwd=texdir, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"build failed in {texdir}:\n{r.stderr[-3000:]}")
    return outdir / "paper.pdf"


def pdftext(pdf: Path) -> str:
    return subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout


def main():
    tex = TEX.read_text()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()

    clean = strip_tex(tex)
    (OUT / "paper.tex").write_text(clean)
    shutil.copytree(ROOT / "Definitions", OUT / "Definitions")
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        dst = OUT / fig
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / fig, dst)

    # pass 1 with full bib to learn cited keys
    shutil.copy2(BIB, OUT / "lace.bib")
    with tempfile.TemporaryDirectory() as td:
        build(OUT, Path(td))
        aux = (Path(td) / "paper.aux").read_text()
    cited = set()
    for grp in re.findall(r"\\citation\{([^}]*)\}", aux):
        cited.update(k.strip() for k in grp.split(","))
    entries = dict(bib_entries(BIB.read_text()))
    missing = cited - entries.keys()
    if missing:
        sys.exit(f"cited but not in bib: {sorted(missing)}")
    (OUT / "lace.bib").write_text("\n\n".join(entries[k] for k in entries if k in cited) + "\n")

    # pass 2: clean build, keep .bbl
    with tempfile.TemporaryDirectory() as td:
        pdf_clean = build(OUT, Path(td))
        shutil.copy2(Path(td) / "paper.bbl", OUT / "paper.bbl")
        shutil.copy2(pdf_clean, OUT / "paper.pdf")
        log = (Path(td) / "paper.log").read_text(errors="ignore")
    if re.search(r"undefined", log, re.I):
        sys.exit("undefined citation/reference in clean build")

    # verify against original
    with tempfile.TemporaryDirectory() as td:
        pdf_orig = build(ROOT, Path(td))
        same = pdftext(pdf_orig) == pdftext(OUT / "paper.pdf")
    if not same:
        sys.exit("text of clean PDF differs from original -- inspect before submitting")

    zp = ROOT / "submission_rs.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file() and f.name != "paper.pdf":
                z.write(f, f.relative_to(OUT))
    leftover = [l for l in clean.split("\n") if COMMENT.search(l) and not l.endswith("%")]
    print(f"cited entries: {len(cited)}/{len(entries)}; comment lines removed: "
          f"{tex.count(chr(10)) - clean.count(chr(10))} lines shorter; inline residue: {len(leftover)}")
    print(f"PDF text identical to original: {same}\nzip: {zp}\npdf: {OUT/'paper.pdf'}")


if __name__ == "__main__":
    main()
