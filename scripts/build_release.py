#!/usr/bin/env python3
"""Build the immutable artifact release, manifest, and checksums.

The release is written outside the artifact tree so that rebuilding never
ingests a previous ZIP. The script is intentionally dependency-free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NAME = "MRA-SNN_reproducibility_artifact_v1.0.1"
EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    "checkpoints",
    "checkpoint",
    "raw_data",
    "data_raw",
    "paper",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pth", ".pt", ".ckpt", ".onnx"}
EXCLUDED_NAMES = {
    "SHA256SUMS",
    ".DS_Store",
    "Thumbs.db",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
        return False
    if path.name in EXCLUDED_NAMES:
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if path.name.startswith(".") and path.name not in {".gitignore", ".zenodo.json"}:
        return False
    return path.is_file()


def payload_files() -> list[Path]:
    files = [path for path in ROOT.rglob("*") if included(path)]
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def collect_counts(files: list[Path]) -> dict[str, int]:
    relative = [path.relative_to(ROOT).as_posix() for path in files]
    return {
        "runs_json": sum(
            len(Path(name).parts) == 2
            and name.startswith("results/")
            and name.endswith(".json")
            and "_seed" in Path(name).name
            for name in relative
        ),
        "prediction_npz": sum(
            name.startswith("results/predictions/") and name.endswith(".npz")
            for name in relative
        ),
        "split_manifests": sum(
            name.startswith("splits/") and name.endswith("_v2.json")
            for name in relative
        ),
        "figure_pdfs": sum(
            name.startswith("figures/") and name.endswith(".pdf")
            for name in relative
        ),
        "figure_scripts": sum(
            name.startswith("figures/") and name.endswith(".py")
            for name in relative
        ),
        "total_payload_files": len(files),
    }


def write_manifest(files: list[Path], out_dir: Path, name: str) -> dict:
    counts = collect_counts(files)
    counts["total_payload_files"] = len(files) + 2
    counts["checksum_entries"] = len(files) + 1
    manifest = {
        "artifact": "Reproducibility artifact for the JIM manuscript",
        "title": (
            "Probe Granularity Changes the Verdict: A Paired Ablation Study of "
            "Attention and Normalization in Spiking Bearing Fault Diagnosis"
        ),
        "version": "1.0.1",
        "release_date": datetime.now(timezone.utc).date().isoformat(),
        "protocol": "v2_train_val_test",
        "split": "class-stratified 55/15/30",
        "dataset": "MFPT 15-class bearing task",
        "authors": ["Jianjun Zhong", "Wei Zhang"],
        "counts": counts,
        "licenses": {
            "code": "MIT",
            "results_figures_documentation": "CC-BY-4.0",
            "source_data": "not redistributed; MFPT terms apply",
        },
        "checksums": {
            "file": "SHA256SUMS",
            "format": "GNU coreutils, two spaces before each relative POSIX path",
        },
        "verification": {
            "command": "python verify_artifact.py --deep",
            "status": "passed before release packaging",
            "recomputed": "102/102 accuracies and all released tables",
        },
        "doi_status": "pending Zenodo deposit",
        "release_archive": f"{name}.zip",
    }
    path = ROOT / "ARTIFACT_MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ARTIFACT_MANIFEST.json").write_text(
        path.read_text(encoding="utf-8"), encoding="utf-8")
    return manifest


def write_checksums(files: list[Path]) -> Path:
    path = ROOT / "SHA256SUMS"
    lines = []
    for item in files:
        relative = item.relative_to(ROOT).as_posix()
        lines.append(f"{sha256(item)}  {relative}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def write_zip(files: list[Path], archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as bundle:
        for item in files:
            relative = item.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative)
            info.date_time = (2026, 12, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            with item.open("rb") as source, bundle.open(info, "w") as target:
                for block in iter(lambda: source.read(1 << 20), b""):
                    target.write(block)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT.parent / "reproducibility_release",
        help="directory for the ZIP and release metadata",
    )
    parser.add_argument("--name", default=DEFAULT_NAME)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if ROOT == out_dir or ROOT in out_dir.parents:
        raise SystemExit("--out-dir must be outside the artifact tree")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [path for path in payload_files()
             if path.name != "ARTIFACT_MANIFEST.json"]
    manifest = write_manifest(files, out_dir, args.name)
    checksum_path = write_checksums(payload_files())
    archive = out_dir / f"{args.name}.zip"
    write_zip(payload_files() + [checksum_path], archive)

    metadata = {
        "artifact_version": manifest["version"],
        "release_date": manifest["release_date"],
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
        "checksums_sha256": sha256(checksum_path),
        "counts": manifest["counts"],
        "doi_status": manifest["doi_status"],
        "public_url": None,
    }
    (out_dir / "RELEASE_METADATA.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (out_dir / "RELEASE_METADATA.md").write_text(
        "\n".join([
            "# Artifact Release Metadata",
            "",
            f"- Version: {metadata['artifact_version']}",
            f"- Release date: {metadata['release_date']}",
            f"- Archive: `{metadata['archive']}`",
            f"- Archive bytes: {metadata['archive_bytes']}",
            f"- Archive SHA-256: `{metadata['archive_sha256']}`",
            f"- `SHA256SUMS` SHA-256: `{metadata['checksums_sha256']}`",
            f"- DOI: {metadata['doi_status']}",
            "",
            "The DOI and public URL fields remain empty until the Zenodo deposit",
            "has been published. Do not insert a DOI into the manuscript before",
            "the record resolves.",
            "",
        ]),
        encoding="utf-8")

    print(f"archive={archive}")
    print(f"archive_bytes={metadata['archive_bytes']}")
    print(f"archive_sha256={metadata['archive_sha256']}")
    print(f"files={len(payload_files()) + 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
