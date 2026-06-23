"""Download AlphaFold DB structures from an ID/accession list.

The RL-DIF-100K paper says the AlphaFold DB training entry IDs were released,
but the public pi-rldif GitHub tree currently contains benchmark/result files,
not the 100K training-ID manifest. This utility is the reusable download path
for that manifest once available.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


AFDB_ID_RE = re.compile(r"(AF-[A-Za-z0-9_.-]+-F\d+)(?:-model_v\d+)?")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", required=True, help="Text/CSV/TSV file containing AFDB IDs or UniProt accessions.")
    parser.add_argument("--out-pdb-dir", required=True)
    parser.add_argument("--out-targets", required=True)
    parser.add_argument("--id-column", default=None, help="Optional CSV/TSV column name. Defaults to first column.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--version", type=int, default=0, help="Specific AFDB model version. 0 tries recent versions.")
    parser.add_argument("--format", choices=["pdb", "cif"], default="pdb")
    parser.add_argument("--sleep", type=float, default=0.02)
    args = parser.parse_args()

    out_dir = Path(args.out_pdb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(dict.fromkeys(_read_ids(Path(args.ids), args.id_column)))
    if args.limit > 0:
        ids = ids[: args.limit]

    rows = []
    failures = []
    suffix = "pdb" if args.format == "pdb" else "cif"
    for idx, raw_id in enumerate(ids, start=1):
        afdb_id = _normalize_afdb_id(raw_id)
        target_id = afdb_id.replace("-", "_")
        out_path = out_dir / f"{afdb_id}.{suffix}"
        urls = _candidate_afdb_urls(afdb_id, args.version, args.format)
        try:
            url = _download_first(urls, out_path)
        except Exception as exc:
            failures.append({"id": raw_id, "afdb_id": afdb_id, "url": ";".join(urls), "error": str(exc)})
            print(f"skip {idx}/{len(ids)} {afdb_id}: {exc}")
            continue
        rows.append(
            {
                "target_id": target_id,
                "pdb_path": out_path.as_posix(),
                "chain_id": "A",
                "split": args.split,
                "afdb_id": afdb_id,
                "source_url": url,
            }
        )
        print(f"{idx}/{len(ids)} {afdb_id}")
        if args.sleep > 0:
            time.sleep(args.sleep)

    _write_csv(Path(args.out_targets), rows)
    if failures:
        _write_csv(Path(args.out_targets).with_suffix(".failures.csv"), failures)
    print(f"Wrote {len(rows)} targets to {args.out_targets}; failures={len(failures)}")


def _read_ids(path: Path, id_column: str | None) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in {".csv", ".tsv"}:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            if reader.fieldnames:
                column = id_column or reader.fieldnames[0]
                return [str(row[column]).strip() for row in reader if str(row.get(column, "")).strip()]
    return [line.strip().split()[0].strip(",") for line in text.splitlines() if line.strip() and not line.startswith("#")]


def _normalize_afdb_id(raw_id: str) -> str:
    raw_id = raw_id.strip()
    match = AFDB_ID_RE.search(raw_id)
    if match:
        return match.group(1)
    accession = raw_id
    if accession.startswith("AF-"):
        accession = accession[3:]
    if "-F" in accession:
        accession = accession.split("-F", 1)[0]
    return f"AF-{accession}-F1"


def _candidate_afdb_urls(afdb_id: str, version: int, fmt: str) -> list[str]:
    versions = [version] if version > 0 else [6, 5, 4, 3, 2, 1]
    return [_afdb_url(afdb_id, candidate, fmt) for candidate in versions]


def _afdb_url(afdb_id: str, version: int, fmt: str) -> str:
    extension = "pdb" if fmt == "pdb" else "cif"
    return f"https://alphafold.ebi.ac.uk/files/{afdb_id}-model_v{version}.{extension}"


def _download_first(urls: list[str], path: Path) -> str:
    if path.exists() and path.stat().st_size > 0:
        return urls[0]
    last_error: Exception | None = None
    for url in urls:
        try:
            _download(url, path)
            return url
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code != 404:
                raise
    raise last_error or ValueError("no candidate URLs")


def _download(url: str, path: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if url.endswith(".gz"):
        data = gzip.decompress(data)
    if len(data) < 100:
        raise ValueError("downloaded file is unexpectedly small")
    path.write_bytes(data)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
