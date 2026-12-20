import gzip
import json
import re
import zipfile
from pathlib import Path

from phoscrosstalk import data_manifest as dm

SCHEMA = Path(__file__).resolve().parents[1] / "data_curated" / dm.SCHEMA_NAME

_TYPES = {"object": dict, "array": list, "string": str, "integer": int}


def _validate(value, schema, where="$"):
    """Check the subset of JSON Schema used by MANIFEST.schema.json."""
    assert isinstance(value, _TYPES[schema["type"]]), where
    if "pattern" in schema:
        assert re.search(schema["pattern"], value), where
    if schema["type"] == "object":
        missing = set(schema.get("required", [])) - set(value)
        assert not missing, f"{where}: missing {missing}"
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(schema["properties"])
            assert not extra, f"{where}: unexpected {extra}"
        for key, item in value.items():
            _validate(item, schema["properties"][key], f"{where}.{key}")
    elif schema["type"] == "array":
        for i, item in enumerate(value):
            _validate(item, schema["items"], f"{where}[{i}]")


def _synthetic_tree(root: Path):
    (root / "raw" / "kea").mkdir(parents=True)
    (root / "raw" / "ptmcode").mkdir()
    with zipfile.ZipFile(root / "raw" / "kea" / "gsl_database.zip", "w") as zf:
        zf.writestr(zipfile.ZipInfo("a.txt", (2001, 2, 3, 4, 5, 6)), "synthetic")
    with gzip.open(root / "raw" / "ptmcode" / "within.gz", "wt") as fh:
        fh.write("## Sept 17, 2014; synthetic\n")
    (root / "extra.bin").write_bytes(b"synthetic")


def test_manifest_is_valid_deterministic_and_lists_unknowns(tmp_path):
    _synthetic_tree(tmp_path)
    assert dm.main(["--dir", str(tmp_path)]) == 0
    out = tmp_path / dm.MANIFEST_NAME
    first = out.read_bytes()
    assert dm.main(["--dir", str(tmp_path)]) == 0
    assert out.read_bytes() == first

    manifest = json.loads(first)
    _validate(manifest, json.loads(SCHEMA.read_text(encoding="utf-8")))
    files = {f["path"]: f for f in manifest["files"]}
    assert list(files) == sorted(files)
    assert files["raw/kea/gsl_database.zip"]["date"] == "2001-02-03"
    assert files["raw/ptmcode/within.gz"]["date"] == "2014-09-17"
    assert files["extra.bin"]["date_source"] == "file mtime"
    unknowns = {(u["file"], u["field"]) for u in manifest["unknowns"]}
    assert ("extra.bin", "download_url") in unknowns
    assert ("raw/ptmcode/within.gz", "regenerate_command") in unknowns


def test_check_detects_changes(tmp_path):
    _synthetic_tree(tmp_path)
    assert dm.main(["--dir", str(tmp_path), "--check"]) == 2
    dm.main(["--dir", str(tmp_path)])
    assert dm.main(["--dir", str(tmp_path), "--check"]) == 0

    (tmp_path / "extra.bin").write_bytes(b"changed")
    (tmp_path / "new.bin").write_bytes(b"new")
    (tmp_path / "raw" / "ptmcode" / "within.gz").unlink()
    assert dm.check_manifest(tmp_path) == [
        "missing: raw/ptmcode/within.gz",
        "not in manifest: new.bin",
        "hash mismatch: extra.bin",
    ]
    assert dm.main(["--dir", str(tmp_path), "--check"]) == 1
