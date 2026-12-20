"""
Write and check the provenance manifest of the curated data directory.

    python -m phoscrosstalk.data_manifest [--dir data_curated] [--check]

The curated data must not be redistributed, so the manifest holds metadata and
hashes only. Source metadata lives in ``SOURCES``; anything that could not be
established is the string ``"unknown"`` and is listed under ``unknowns``.
Standard library only.
"""

import argparse
import datetime
import gzip
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

MANIFEST_NAME = "MANIFEST.json"
SCHEMA_NAME = "MANIFEST.schema.json"
UNKNOWN = "unknown"
DERIVED = "not-applicable"

_HARMONIZOME = "https://maayanlab.cloud/static/hdfs/harmonizome/data"
_HARMONIZOME_TERMS = "https://maayanlab.cloud/Harmonizome/terms"
_PTMCODE_PAGE = "https://ptmcode.embl.de/data.cgi"
_KEA2 = "http://www.maayanlab.net/KEA2"

_CURATOR = "python -m phoscrosstalk.data_curator"
_KEA_CMD = f"{_CURATOR} --kea"
_PTM_CMD = (
    f"{_CURATOR} --ptmcode data_curated/raw/ptmcode/within.gz "
    "data_curated/raw/ptmcode/between.gz"
)


def _entry(source, url, licence, licence_url, command, note="", derived_from=()):
    return {
        "source": source,
        "download_url": url,
        "licence": licence,
        "licence_url": licence_url,
        "regenerate_command": command,
        "note": note,
        "derived_from": list(derived_from),
    }


def _sources():
    table = {}

    for folder, label in (
        ("kea", "KEA Substrates of Kinases"),
        ("phosphositeplus", "PhosphoSitePlus Substrates of Kinases"),
        ("phosphositeplusdisease", "PhosphoSitePlus Phosphosite-Disease Associations"),
    ):
        for name in (
            "gene_attribute_matrix.txt.gz",
            "gene_attribute_edges.txt.gz",
            "gene_set_library_crisp.gmt.gz",
        ):
            table[f"raw/{folder}/{name}"] = _entry(
                f"Harmonizome: {label}",
                f"{_HARMONIZOME}/{folder}/{name}",
                "CC BY-NC-SA 4.0 (Harmonizome terms; upstream source terms not verified)",
                _HARMONIZOME_TERMS,
                f"{_CURATOR} --download",
                "The curator skips files that already exist.",
            )

    for name, sub in (
        ("kinase_networks.zip", "kinase_networks"),
        ("gsl_database.zip", "gsl"),
    ):
        table[f"raw/kea/{name}"] = _entry(
            "KEA (Ma'ayan Lab); release not established",
            UNKNOWN,
            UNKNOWN,
            UNKNOWN,
            UNKNOWN,
            f"Candidate source {_KEA2}/{sub}/{name}: the size reported by the server "
            "matched the local file, hashes were not compared. The Harmonizome URL "
            "used by the curator returned 403.",
        )

    for name in ("within", "between"):
        table[f"raw/ptmcode/{name}.gz"] = _entry(
            "PTMcode2",
            UNKNOWN,
            "CC BY-NC-SA 3.0",
            _PTMCODE_PAGE,
            UNKNOWN,
            f"Manual download from {_PTMCODE_PAGE}, then renamed. The local file is "
            "much smaller than the published all-species file, so it was reduced by "
            "a step that is not recorded.",
        )

    kea_net = ["raw/kea/kinase_networks.zip"]
    for name in ("unified_kinase_graph.gpickle", "unified_kinase_graph.graphml"):
        table[f"processed/{name}"] = _entry(
            "Derived from KEA kinase networks",
            DERIVED,
            UNKNOWN,
            UNKNOWN,
            _KEA_CMD,
            derived_from=kea_net,
        )
    for name in ("ks_psite_table.tsv", "ks_psite_index.pkl"):
        table[f"processed/{name}"] = _entry(
            "Derived from KEA kinase-substrate database",
            DERIVED,
            UNKNOWN,
            UNKNOWN,
            _KEA_CMD,
            derived_from=["raw/kea/gsl_database.zip"],
        )
    for name, raw in (("ptm_intra.db", "within"), ("ptm_inter.db", "between")):
        table[f"processed/{name}"] = _entry(
            "Derived from PTMcode2",
            DERIVED,
            "CC BY-NC-SA 3.0",
            _PTMCODE_PAGE,
            _PTM_CMD,
            derived_from=[f"raw/ptmcode/{raw}.gz"],
        )
    return table


SOURCES = _sources()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(timestamp: float) -> str:
    utc = datetime.timezone.utc
    return datetime.datetime.fromtimestamp(timestamp, utc).date().isoformat()


def _header_comment_date(path: Path):
    """Date from a leading comment such as ``## Sept 17, 2014; ...``."""
    with gzip.open(path, "rt", errors="replace") as fh:
        first = fh.readline(500)
    match = re.match(r"#+\s*([A-Z][a-z]{2})[a-z]*\.? (\d{1,2}), (\d{4})", first)
    if not match:
        return None
    try:
        parsed = datetime.datetime.strptime(" ".join(match.groups()), "%b %d %Y")
    except ValueError:
        return None
    return parsed.date().isoformat()


def file_date(path: Path):
    """Return ``(date, date_source)`` taken from the file, else its mtime."""
    try:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                stamps = [info.date_time for info in zf.infolist()]
            if stamps:
                date = datetime.date(*max(stamps)[:3]).isoformat()
                return date, "newest zip member timestamp"
        elif path.suffix == ".gz":
            date = _header_comment_date(path)
            if date:
                return date, "header comment in file"
            with open(path, "rb") as fh:
                header = fh.read(8)
            stamp = int.from_bytes(header[4:8], "little")
            if header[:2] == b"\x1f\x8b" and stamp:
                return _iso(stamp), "gzip header"
    except (OSError, EOFError, ValueError, zipfile.BadZipFile):
        pass
    return _iso(path.stat().st_mtime), "file mtime"


def data_files(root: Path) -> list[str]:
    return sorted(
        rel
        for rel in (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        if rel not in (MANIFEST_NAME, SCHEMA_NAME)
    )


def build_manifest(root: Path) -> dict:
    files, unknowns = [], []
    for rel in data_files(root):
        path = root / rel
        meta = SOURCES.get(rel) or _entry(*[UNKNOWN] * 5)
        date, date_source = file_date(path)
        record = {
            "path": rel,
            **meta,
            "date": date,
            "date_source": date_source,
            "file_mtime": _iso(path.stat().st_mtime),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        files.append(record)
        unknowns += [
            {"file": rel, "field": key}
            for key in sorted(record)
            if record[key] == UNKNOWN
        ]
    return {"manifest_version": 1, "files": files, "unknowns": unknowns}


def check_manifest(root: Path) -> list[str]:
    """Return the differences between the manifest and the files on disk."""
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    recorded = {item["path"]: item["sha256"] for item in manifest["files"]}
    present = set(data_files(root))
    problems = [f"missing: {rel}" for rel in sorted(set(recorded) - present)]
    problems += [f"not in manifest: {rel}" for rel in sorted(present - set(recorded))]
    problems += [
        f"hash mismatch: {rel}"
        for rel in sorted(present & set(recorded))
        if sha256_file(root / rel) != recorded[rel]
    ]
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Curated data provenance manifest")
    parser.add_argument("--dir", default="data_curated", help="Curated data directory")
    parser.add_argument(
        "--check", action="store_true", help="Verify files against the manifest"
    )
    args = parser.parse_args(argv)
    root = Path(args.dir)
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2

    if args.check:
        if not (root / MANIFEST_NAME).is_file():
            print(f"no {MANIFEST_NAME} in {root}", file=sys.stderr)
            return 2
        problems = check_manifest(root)
        for problem in problems:
            print(problem, file=sys.stderr)
        if not problems:
            print("all files match the manifest")
        return 1 if problems else 0

    manifest = build_manifest(root)
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {root / MANIFEST_NAME}: {len(manifest['files'])} files, "
        f"{len(manifest['unknowns'])} unknown values"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
