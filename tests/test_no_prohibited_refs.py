"""No file outside the vendored veRL names the prohibited model families or the removed logging service."""

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAT = re.compile("|".join(["qw" + "en", "deep" + "seek", "swan" + "lab"]), re.I)
# The design and plan record why these names were removed; this test spells them in pieces.
EXEMPT = {"docs/superpowers/specs/2026-12-17-olmo3-ocseo-h200-design.md",
          "docs/superpowers/plans/2026-12-17-olmo3-ocseo-h200.md"}
BINARY = (".png", ".pdf", ".parquet", ".jpg")


def test_no_prohibited_model_refs_outside_verl():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = []
    for f in files:
        if f.startswith("third_party/") or f in EXEMPT or not (ROOT / f).exists():
            continue
        if PAT.search(f) or (not f.endswith(BINARY) and PAT.search((ROOT / f).read_text(errors="ignore"))):
            hits.append(f)
    assert not hits, hits
