"""Prepare ProteinInvBench CATH JSONL records for order-learning experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable


AA1_TO_AA3 = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

ATOM_ORDER = ("N", "CA", "C", "O")
SPLIT_ALIASES = {"validation": "val", "valid": "val", "val": "val", "train": "train", "test": "test"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CATH JSONL backbones to target CSV plus PDB files.")
    parser.add_argument("--chain-set", required=True, help="Path to CATH chain_set.jsonl.")
    parser.add_argument("--splits", required=True, help="Path to CATH chain_set_splits.json.")
    parser.add_argument("--out-targets", required=True)
    parser.add_argument("--pdb-dir", required=True)
    parser.add_argument("--split", action="append", default=None, help="Split(s) to export; default all splits.")
    parser.add_argument("--max-per-split", type=int, default=None)
    parser.add_argument("--min-length", type=int, default=1, help="Minimum kept residues after missing-atom filtering.")
    parser.add_argument("--max-length", type=int, default=None, help="Maximum kept residues after filtering.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    split_by_name = load_split_map(args.splits)
    wanted_splits = {normalize_split(s) for s in args.split} if args.split else {"train", "val", "test"}
    pdb_dir = Path(args.pdb_dir)
    pdb_dir.mkdir(parents=True, exist_ok=True)
    out_targets = Path(args.out_targets)
    out_targets.parent.mkdir(parents=True, exist_ok=True)

    counts = {split: 0 for split in wanted_splits}
    skipped = {"not_in_split": 0, "length": 0, "bad_record": 0}
    rows: list[dict[str, str | int]] = []

    with Path(args.chain_set).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                source_name = str(record["name"])
                split = split_by_name.get(source_name)
                if split not in wanted_splits:
                    skipped["not_in_split"] += 1
                    continue
                if args.max_per_split is not None and counts[split] >= args.max_per_split:
                    continue
                kept_seq, kept_coords = filter_complete_backbone(str(record["seq"]), record["coords"])
            except Exception:
                skipped["bad_record"] += 1
                continue
            kept_len = len(kept_seq)
            if kept_len < args.min_length or (args.max_length is not None and kept_len > args.max_length):
                skipped["length"] += 1
                continue

            target_id = sanitize_target_id(source_name)
            pdb_path = pdb_dir / f"{target_id}.pdb"
            if args.overwrite or not pdb_path.exists():
                write_single_chain_pdb(pdb_path, kept_seq, kept_coords, chain_id="A", title=source_name)
            rows.append(
                {
                    "target_id": target_id,
                    "pdb_path": pdb_path.as_posix(),
                    "chain_id": "A",
                    "native_seq": kept_seq,
                    "split": split,
                    "source_name": source_name,
                    "original_length": len(str(record["seq"])),
                    "kept_length": kept_len,
                }
            )
            counts[split] += 1
            if args.max_per_split is not None and all(counts[s] >= args.max_per_split for s in wanted_splits):
                break

    fieldnames = [
        "target_id",
        "pdb_path",
        "chain_id",
        "native_seq",
        "split",
        "source_name",
        "original_length",
        "kept_length",
    ]
    with out_targets.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} targets to {out_targets}")
    print(f"PDB directory: {pdb_dir}")
    print(f"Exported by split: {counts}")
    print(f"Skipped: {skipped}")


def load_split_map(path: str | Path) -> dict[str, str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    split_by_name = {}
    for raw_split, names in payload.items():
        split = normalize_split(raw_split)
        for name in names:
            split_by_name[str(name)] = split
    return split_by_name


def normalize_split(split: str) -> str:
    key = split.strip().lower()
    if key not in SPLIT_ALIASES:
        raise ValueError(f"Unsupported split {split!r}; expected train, validation/val, or test")
    return SPLIT_ALIASES[key]


def filter_complete_backbone(seq: str, coords: dict[str, list[list[float]]]) -> tuple[str, dict[str, list[list[float]]]]:
    kept_seq: list[str] = []
    kept_coords: dict[str, list[list[float]]] = {atom: [] for atom in ATOM_ORDER}
    for idx, aa in enumerate(seq):
        if aa not in AA1_TO_AA3:
            continue
        atom_coords = []
        ok = True
        for atom in ATOM_ORDER:
            xyz = coords[atom][idx]
            if len(xyz) != 3 or not all(is_finite_number(v) for v in xyz):
                ok = False
                break
            atom_coords.append([float(v) for v in xyz])
        if not ok:
            continue
        kept_seq.append(aa)
        for atom, xyz in zip(ATOM_ORDER, atom_coords):
            kept_coords[atom].append(xyz)
    return "".join(kept_seq), kept_coords


def is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def sanitize_target_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).replace(".", "_")


def write_single_chain_pdb(
    path: str | Path,
    seq: str,
    coords: dict[str, list[list[float]]],
    chain_id: str = "A",
    title: str = "CATH",
) -> None:
    path = Path(path)
    lines = [f"HEADER    ORDER-LEARNING CATH TARGET {title[:40]}\n"]
    serial = 1
    for res_idx, aa in enumerate(seq, start=1):
        resname = AA1_TO_AA3[aa]
        for atom in ATOM_ORDER:
            x, y, z = coords[atom][res_idx - 1]
            element = atom[0]
            atom_name = f" {atom:<3}" if len(atom) < 4 else atom[:4]
            lines.append(
                f"ATOM  {serial:5d} {atom_name}{resname:>4} {chain_id:1s}{res_idx:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2s}\n"
            )
            serial += 1
    lines.append("TER\nEND\n")
    path.write_text("".join(lines), encoding="ascii")


if __name__ == "__main__":
    main()
