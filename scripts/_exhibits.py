"""Restore selected paper artifacts from the exact companion archives."""

import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

LATEX = "PACT_LaTeX.zip"
DATA = "PACT_Figure_Table_Data.zip"
SOURCES = "PACT_Figure_Sources.zip"

# A different revision could silently pair a plot with numbers from another run.
ARCHIVE_HASHES = {
    LATEX: "4c1be273952815270f44821c8d61f71ec14abd0f47151857dfe2fd9d6a365be0",
    DATA: "460f99a2eae2049e68730b1231ec3c9c1c5d2bfcd08270adc4a0f506d0c59404",
    SOURCES: "eac72027080a6381c136a8f11b09bd10680291873e4e6d0b4698c17b1b3b0ca3",
}

# Paths are declared by the two scripts. Never unpack arbitrary archive entries.
Catalog = dict[str, list[tuple[str, str]]]


def restore(kind: str, selected: Catalog, archives: Path, output: Path) -> None:
    """Verify all inputs before creating a new directory. Keep shared CSVs once."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists. Choose a new directory: {output}")
    files = {}
    requested = {archive for members in selected.values() for archive, _ in members}
    for archive in sorted(requested):
        path = archives / archive
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Pass --archives DIR with the paper ZIP files."
            )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASHES[archive]:
                raise ValueError(
                    f"Archive checksum mismatch: {path}. Use the original paper archive."
                )
            stream.seek(0)
            with ZipFile(stream) as source:
                for members in selected.values():
                    for name, member in members:
                        if name == archive and member not in files:
                            files[member] = source.read(member)

    output.mkdir(parents=True, exist_ok=False)
    for member, data in files.items():
        target = output / member
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    with (output / "index.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("exhibit", "archive", "member", "sha256"))
        for number, members in selected.items():
            for archive, member in members:
                digest = hashlib.sha256(files[member]).hexdigest()
                writer.writerow((f"{kind} {number}", archive, member, digest))


def run(kind: str, catalog: Catalog) -> None:
    parser = argparse.ArgumentParser(
        description=f"Restore final {kind.lower()} files and their data from the paper archives."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--list", action="store_true", help="Show the file map without reading ZIPs."
    )
    action.add_argument("--output", type=Path, help="A new directory for the selected files.")
    parser.add_argument(
        "--only",
        nargs="+",
        type=str.upper,
        choices=tuple(catalog),
        help="Paper numbers to include. Default: all.",
    )
    parser.add_argument(
        "--archives",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Directory with the original ZIPs. Defaults to the project parent.",
    )
    args = parser.parse_args()
    selected = {number: catalog[number] for number in args.only or catalog}
    if args.list:
        for number, members in selected.items():
            print(f"{kind} {number}: " + ", ".join(member for _, member in members))
        return
    try:
        restore(kind, selected, args.archives, args.output)
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))
    print(f"Restored {len(selected)} {kind.lower()}(s). File map: {args.output / 'index.csv'}")
