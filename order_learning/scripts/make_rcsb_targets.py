"""Download a real single-chain PDB benchmark from RCSB.

The script queries recent high-quality protein entries and writes a target CSV
compatible with the real ProteinMPNN experiment runner.
"""

from __future__ import annotations

import argparse
import random
import csv
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-targets", default="experiments/rcsb100_targets.csv")
    parser.add_argument("--pdb-dir", default="experiments/rcsb100_pdbs")
    parser.add_argument("--num-targets", type=int, default=100)
    parser.add_argument("--min-length", type=int, default=60)
    parser.add_argument("--max-length", type=int, default=250)
    parser.add_argument("--resolution-max", type=float, default=2.2)
    parser.add_argument("--candidate-multiplier", type=int, default=8)
    parser.add_argument("--shuffle-seed", type=int, default=None)
    parser.add_argument("--max-prefix-count", type=int, default=0)
    parser.add_argument("--dedupe-sequence", action="store_true")
    parser.add_argument("--sleep", type=float, default=0.05)
    args = parser.parse_args()

    out_targets = Path(args.out_targets)
    pdb_dir = Path(args.pdb_dir)
    out_targets.parent.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    candidates = _query_rcsb(
        args.num_targets * args.candidate_multiplier,
        args.min_length,
        args.max_length,
        args.resolution_max,
    )
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(candidates)
    rows = []
    seen = set()
    seen_sequences = set()
    prefix_counts: Counter[str] = Counter()
    for item in candidates:
        entry_id, chain_id = _parse_instance_identifier(item["identifier"])
        target_id = f"{entry_id}_{chain_id}"
        if target_id in seen:
            continue
        prefix = entry_id[:3]
        if args.max_prefix_count > 0 and prefix_counts[prefix] >= args.max_prefix_count:
            continue
        seen.add(target_id)
        pdb_path = pdb_dir / f"{entry_id}.pdb"
        try:
            _download_pdb(entry_id, pdb_path)
        except Exception as exc:
            print(f"skip {target_id}: download failed: {exc}")
            continue
        if args.dedupe_sequence:
            sequence = _atom_sequence(pdb_path, chain_id)
            if not sequence:
                print(f"skip {target_id}: no ATOM sequence for chain {chain_id}")
                continue
            if sequence in seen_sequences:
                print(f"skip {target_id}: duplicate exact sequence")
                continue
            seen_sequences.add(sequence)
        split = _split_for_count(len(rows), args.num_targets)
        rows.append(
            {
                "target_id": target_id,
                "pdb_path": pdb_path.as_posix(),
                "chain_id": chain_id,
                "split": split,
            }
        )
        prefix_counts[prefix] += 1
        print(f"{len(rows):03d}/{args.num_targets}: {target_id} {split}")
        if len(rows) >= args.num_targets:
            break
        time.sleep(args.sleep)

    if len(rows) < args.num_targets:
        raise SystemExit(f"Only collected {len(rows)} targets; requested {args.num_targets}")

    with out_targets.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_id", "pdb_path", "chain_id", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} targets to {out_targets}")


def _split_for_count(index: int, total: int) -> str:
    if index < int(total * 0.70):
        return "train"
    if index < int(total * 0.85):
        return "val"
    return "test"


def _query_rcsb(rows: int, min_length: int, max_length: int, resolution_max: float) -> list[dict]:
    page_size = 1000
    results = []
    for start in range(0, rows, page_size):
        batch = _query_rcsb_page(
            start,
            min(page_size, rows - start),
            min_length,
            max_length,
            resolution_max,
        )
        if not batch:
            break
        results.extend(batch)
        if len(batch) < page_size:
            break
    return results


def _query_rcsb_page(
    start: int,
    rows: int,
    min_length: int,
    max_length: int,
    resolution_max: float,
) -> list[dict]:
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                        "operator": "exact_match",
                        "value": "Protein (only)",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "equals",
                        "value": 1,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": resolution_max,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": min_length, "to": max_length},
                    },
                },
            ],
        },
        "return_type": "polymer_instance",
        "request_options": {
            "paginate": {"start": start, "rows": rows},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
            "results_content_type": ["experimental"],
        },
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("result_set", [])


def _parse_instance_identifier(identifier: str) -> tuple[str, str]:
    if "." in identifier:
        entry_id, chain_id = identifier.split(".", 1)
        return entry_id.upper(), chain_id
    if "_" in identifier:
        entry_id, chain_id = identifier.split("_", 1)
        return entry_id.upper(), chain_id
    raise ValueError(f"Cannot parse polymer-instance identifier: {identifier}")


def _download_pdb(entry_id: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    url = f"https://files.rcsb.org/download/{entry_id}.pdb"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if not data.startswith(b"HEADER") and not data.startswith(b"TITLE") and b"\nATOM" not in data:
        raise ValueError("download does not look like PDB content")
    path.write_bytes(data)


AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}


def _atom_sequence(path: Path, chain_id: str) -> str:
    residues = []
    seen = set()
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            if line[21].strip() != chain_id:
                continue
            residue_key = (line[22:26].strip(), line[26].strip())
            if residue_key in seen:
                continue
            seen.add(residue_key)
            aa = AA3_TO_1.get(line[17:20].strip())
            if aa is not None:
                residues.append(aa)
    return "".join(residues)


if __name__ == "__main__":
    main()
