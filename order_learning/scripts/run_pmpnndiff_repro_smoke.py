"""Run a tiny upstream pmpnndiff purity-sampling reproduction smoke."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from hydra import compose, initialize_config_dir


AA3_TO_AA1 = {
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
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", default="experiments/cath43_debug_targets.csv")
    parser.add_argument("--target-id", default="132l_A")
    parser.add_argument("--out", default="results/pmpnndiff_repro_smoke")
    parser.add_argument("--pmpnndiff-path", default="external/pmpnndiff")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--max-sample-ratio-per-step", type=float, default=0.20)
    parser.add_argument("--prior-weight", type=float, default=2.0)
    args = parser.parse_args()

    repo_root = Path.cwd()
    pmpnndiff_root = (repo_root / args.pmpnndiff_path).resolve()
    if not pmpnndiff_root.exists():
        raise FileNotFoundError(f"Missing pmpnndiff checkout at {pmpnndiff_root}")
    sys.path.insert(0, str(pmpnndiff_root))
    from data.data_objs import PMPNNBatch
    from models.diffusion_lms import UNL_Absorbing_Diff_LM

    row = _find_target(Path(args.targets), args.target_id)
    entry = _entry_from_pdb(repo_root, row)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input.jsonl").write_text(json.dumps(entry) + "\n", encoding="utf-8")

    old_cwd = Path.cwd()
    os.chdir(pmpnndiff_root)
    try:
        with initialize_config_dir(config_dir=str(pmpnndiff_root / "config" / "clean"), version_base=None):
            cfg = compose(
                config_name="inference_diff",
                overrides=[
                    "experiment.ckpt_path=weights/pmpnn_diff.ckpt",
                    "lm.model.ft_path=weights/pmpnn_arm.pt",
                    "dm.batch_size=1000",
                ],
            )
        model = UNL_Absorbing_Diff_LM.load_from_checkpoint(
            cfg=cfg.lm,
            checkpoint_path=cfg.experiment.ckpt_path,
            map_location="cpu",
        ).eval()
    finally:
        os.chdir(old_cwd)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    obj = PMPNNBatch([entry], device)
    start = time.perf_counter()
    with torch.no_grad():
        obj, accuracy = model.purity_sample(
            obj,
            stride=args.stride,
            max_sample_ratio_per_step=args.max_sample_ratio_per_step,
            prior_weight=args.prior_weight,
        )
    elapsed = time.perf_counter() - start
    length = int(obj.mask[0].sum().item())
    sequence = "".join(obj.alphabet[int(x)] for x in obj.x_t[0, :length].detach().cpu().tolist())
    payload = {
        "target_id": entry["name"],
        "length": length,
        "device": str(device),
        "sampling_type": "purity_sample",
        "stride": args.stride,
        "max_sample_ratio_per_step": args.max_sample_ratio_per_step,
        "prior_weight": args.prior_weight,
        "accuracy": float(accuracy),
        "seconds": elapsed,
        "sequence": sequence,
    }
    (out_dir / f"summary_{device.type}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({**payload, "sequence": sequence[:60] + ("..." if len(sequence) > 60 else "")}, indent=2))


def _find_target(path: Path, target_id: str) -> dict:
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["target_id"] == target_id:
                return row
    raise ValueError(f"Target {target_id!r} not found in {path}")


def _entry_from_pdb(repo_root: Path, row: dict) -> dict:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(row["target_id"], str(repo_root / row["pdb_path"]))
    chain = next(structure.get_models())[row.get("chain_id") or "A"]
    seq = []
    coords = {"N_chain_A": [], "CA_chain_A": [], "C_chain_A": [], "O_chain_A": []}
    for residue in chain.get_residues():
        hetflag, _resseq, _icode = residue.id
        resname = residue.get_resname().upper()
        if hetflag.strip() or resname not in AA3_TO_AA1:
            continue
        if not all(atom in residue for atom in ("N", "CA", "C", "O")):
            continue
        seq.append(AA3_TO_AA1[resname])
        for atom in ("N", "CA", "C", "O"):
            coords[f"{atom}_chain_A"].append(np.asarray(residue[atom].coord, dtype=float).tolist())
    sequence = "".join(seq)
    return {
        "name": row["target_id"],
        "seq": sequence,
        "masked_list": ["A"],
        "visible_list": [],
        "num_of_chains": 1,
        "seq_chain_A": sequence,
        "coords_chain_A": coords,
    }


if __name__ == "__main__":
    main()
