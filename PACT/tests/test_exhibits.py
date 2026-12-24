"""The file map and safety checks also work without the paper archives."""

import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run_script(name, *args):
    return subprocess.run(
        [sys.executable, "-B", SCRIPTS / name, *args],
        text=True,
        capture_output=True,
        check=False,
    )


def test_exhibit_numbers():
    for script, numbers in (
        ("generate_tables.py", "1 2 3 4 5 A1 A2 A3 A4 A5 A6 A7"),
        ("generate_figures.py", "1 2 A1 A2 A3 A4 A5"),
    ):
        result = run_script(script, "--list")
        assert result.returncode == 0, result.stderr
        assert [
            s.partition(":")[0].split()[1] for s in result.stdout.splitlines()
        ] == numbers.split()

    result = run_script("generate_figures.py", "--list", "--only", "a2")
    assert result.returncode == 0
    assert len(result.stdout.splitlines()) == 1
    assert "figA2_five_days.pdf" in result.stdout
    assert "figures/forest.csv" in result.stdout
    result = run_script("generate_figures.py", "--list", "--only", "A5")
    assert result.returncode == 0
    for member in ("figures/figA5.tex", "figA5_diagnostics.pdf", "hits.csv", "violations.csv"):
        assert member in result.stdout
    result = run_script("generate_figures.py", "--list", "--only", "2")
    for stem in ("depth", "bands", "capacity_fraction_30"):
        assert f"figures/{stem}.csv" in result.stdout
    result = run_script("generate_figures.py", "--list", "--only", "A3")
    assert "tool_budget.csv" in result.stdout and "quota_gap.csv" in result.stdout
    result = run_script("generate_tables.py", "--list", "--only", "A7")
    assert "tables/tableA7.tex" in result.stdout and "tables/Table_A7.csv" in result.stdout
    assert "tables/table3.tex" in run_script("generate_tables.py", "--list", "--only", "3").stdout


def test_missing_archive_fails_before_output(tmp_path):
    output = tmp_path / "results"
    result = run_script("generate_tables.py", "--archives", tmp_path, "--output", output)
    assert result.returncode != 0
    assert "Missing" in result.stderr and "--archives" in result.stderr
    assert not output.exists()


def test_shared_csv_and_archive_integrity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _exhibits as exhibits

    name = "fixture.zip"
    path = tmp_path / name
    member = "figures/curves.csv"
    data = b"window,k\r\nA60,10\r\nA5d,10\r\n"
    with ZipFile(path, "w") as z:
        z.writestr(member, data)
        z.writestr("unused.txt", "unrelated content")
    monkeypatch.setitem(
        exhibits.ARCHIVE_HASHES, name, hashlib.sha256(path.read_bytes()).hexdigest()
    )

    selected = {key: [(name, member)] for key in ("A1", "A2")}
    output = tmp_path / "restored"
    exhibits.restore("Figure", selected, tmp_path, output)
    assert (output / member).read_bytes() == data
    assert not (output / "unused.txt").exists()
    with (output / "index.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["exhibit"] for row in rows] == ["Figure A1", "Figure A2"]
    assert all(row["sha256"] == hashlib.sha256(data).hexdigest() for row in rows)

    with pytest.raises(FileExistsError):
        exhibits.restore("Figure", selected, tmp_path, output)
    monkeypatch.setitem(exhibits.ARCHIVE_HASHES, name, "0" * 64)
    with pytest.raises(ValueError, match="checksum mismatch"):
        exhibits.restore("Figure", selected, tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_repository_paper_and_archive_checksums(monkeypatch):
    root = SCRIPTS.parents[1]
    guide = root / "PACT_Reproduction_Guide.md"
    if not guide.exists() and not (root / "PACT_LaTeX.zip").exists():
        pytest.skip("Code-only checkout")

    monkeypatch.syspath_prepend(str(SCRIPTS))
    from _exhibits import ARCHIVE_HASHES

    (paper,) = root.glob("*.pdf")
    content = guide.read_text(encoding="utf-8")
    assert f"]({quote(paper.name)})" in content
    rows = re.findall(r"^\| `([^`]+)` \| `([a-f0-9]{64})` \|$", content, re.MULTILINE)
    expected = {**ARCHIVE_HASHES, paper.name: hashlib.sha256(paper.read_bytes()).hexdigest()}
    assert len(rows) == len(expected)
    assert dict(rows) == expected
    for filename, digest in ARCHIVE_HASHES.items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
