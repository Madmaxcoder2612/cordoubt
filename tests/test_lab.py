"""Copyright and licence guards for the lab, which is the part that may be published on its own."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "lab"


def test_lab_carries_a_copy_of_the_mit_licence_with_the_owner_name():
    lic = (LAB / "LICENSE.txt").read_text(encoding="utf-8")
    assert lic == (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in lic and "Copyright (c) 2026 Abhishek Vijay Potekar" in lic
    html = (LAB / "index.html").read_text(encoding="utf-8")
    assert 'href="LICENSE.txt"' in html  # the page links to it


def test_exporter_imports_and_writes_the_same_header_the_lab_file_has():
    from cordoubt import export_lab

    assert export_lab.HEADER.count("\n") == 1 and export_lab.HEADER.endswith("*/\n")
    assert (LAB / "data.js").read_text(encoding="utf-8").startswith(export_lab.HEADER)


def test_every_lab_source_file_names_its_licence():
    for name in ("index.html", "lab.js", "style.css", "data.js"):
        head = (LAB / name).read_text(encoding="utf-8")[:400]
        assert "SPDX-License-Identifier: MIT" in head, name


def test_lab_contains_no_third_party_assets():
    """No fonts, images, icons or embedded binary data: only hand-written text files."""
    assert sorted(p.name for p in LAB.iterdir()) == ["LICENSE.txt", "data.js", "index.html", "lab.js", "style.css"]
    for name in ("index.html", "lab.js", "style.css"):
        text = (LAB / name).read_text(encoding="utf-8")
        assert not re.search(r"@font-face|<img|<link[^>]*icon|\.woff|\.ttf|\.png|\.jpe?g|\.gif|base64", text, re.I), name
        assert not re.search(r"url\((?!#)", text), name  # only in-page references like url(#clip)


def test_lab_states_its_educational_purpose_and_non_endorsement():
    html = (LAB / "index.html").read_text(encoding="utf-8")
    assert "educational purposes" in html
    assert "not affiliated with or endorsed by" in html
    assert "not a medical device" in html.lower()
