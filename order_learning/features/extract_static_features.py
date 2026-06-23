"""Static target feature extraction.

The implementation prefers Biopython for PDB parsing and DSSP, but keeps a
small ATOM-line fallback so dry-runs and tests do not depend on external
structural biology binaries.
"""

from __future__ import annotations

import math
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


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

SS_TO_SS3 = {
    "H": "H",
    "G": "H",
    "I": "H",
    "E": "E",
    "B": "E",
    "T": "C",
    "S": "C",
    "-": "C",
    "C": "C",
}


@dataclass(frozen=True)
class ParsedBackbone:
    coords_ca: np.ndarray
    sequence: str
    residue_ids: list[tuple[str, int, str]]


def parse_ca_coordinates(pdb_path: str | Path, chain_id: str | None = None) -> ParsedBackbone:
    """Parse C-alpha coordinates for one chain.

    Biopython is used when available. A lightweight fallback parses CA records
    directly, which is enough for toy fixtures and CI.
    """

    pdb_path = Path(pdb_path)
    try:
        from Bio.PDB import PDBParser

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_path.stem, str(pdb_path))
        model = next(structure.get_models())
        chain = model[chain_id] if chain_id else next(model.get_chains())
        coords: list[np.ndarray] = []
        seq: list[str] = []
        residue_ids: list[tuple[str, int, str]] = []
        for residue in chain.get_residues():
            hetflag, resseq, icode = residue.id
            if hetflag.strip() or "CA" not in residue:
                continue
            resname = residue.get_resname().upper()
            if resname not in AA3_TO_AA1:
                continue
            coords.append(np.asarray(residue["CA"].coord, dtype=np.float32))
            seq.append(AA3_TO_AA1[resname])
            residue_ids.append((chain.id, int(resseq), str(icode).strip()))
        if coords:
            return ParsedBackbone(np.vstack(coords), "".join(seq), residue_ids)
    except Exception as exc:
        warnings.warn(f"Biopython PDB parsing unavailable or failed ({exc}); using ATOM fallback.")

    coords = []
    seq = []
    residue_ids = []
    seen = set()
    with pdb_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            atom = line[12:16].strip()
            if atom != "CA":
                continue
            chain = line[21].strip() or "_"
            if chain_id and chain != chain_id:
                continue
            resname = line[17:20].strip().upper()
            if resname not in AA3_TO_AA1:
                continue
            resseq = int(line[22:26])
            icode = line[26].strip()
            key = (chain, resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            seq.append(AA3_TO_AA1[resname])
            residue_ids.append(key)
    if not coords:
        raise ValueError(f"No CA coordinates found in {pdb_path} for chain {chain_id!r}")
    return ParsedBackbone(np.asarray(coords, dtype=np.float32), "".join(seq), residue_ids)


def _try_dssp_or_fallback(
    pdb_path: Path,
    chain_id: str | None,
    length: int,
    residue_ids: Iterable[tuple[str, int, str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ss3 one-hot and RSA, falling back to coil/RSA 0.5."""

    try:
        from Bio.PDB import DSSP, PDBParser

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_path.stem, str(pdb_path))
        model = next(structure.get_models())
        dssp = DSSP(model, str(pdb_path), dssp=_dssp_executable())
        ss3 = np.zeros((length, 3), dtype=np.float32)
        rsa = np.full(length, 0.5, dtype=np.float32)
        for idx, (chain, resseq, icode) in enumerate(residue_ids):
            if chain_id and chain != chain_id:
                continue
            key = (chain, (" ", int(resseq), icode if icode else " "))
            if key not in dssp:
                ss3[idx, 2] = 1.0
                continue
            record = dssp[key]
            ss = SS_TO_SS3.get(str(record[2]), "C")
            ss3[idx, {"H": 0, "E": 1, "C": 2}[ss]] = 1.0
            rsa[idx] = float(record[3]) if record[3] != "NA" else 0.5
        return ss3, np.clip(rsa, 0.0, 1.0)
    except Exception as exc:
        warnings.warn(f"DSSP unavailable ({exc}); trying MDTraj secondary-structure/RSA fallback.")

    try:
        import mdtraj as md

        traj = md.load(str(pdb_path))
        dssp = md.compute_dssp(traj, simplified=True)[0]
        sasa = md.shrake_rupley(traj, mode="residue")[0]
        ss3 = np.zeros((length, 3), dtype=np.float32)
        rsa = np.full(length, 0.5, dtype=np.float32)
        for idx in range(min(length, len(dssp))):
            ss = SS_TO_SS3.get(str(dssp[idx]), "C")
            ss3[idx, {"H": 0, "E": 1, "C": 2}[ss]] = 1.0
            rsa[idx] = float(sasa[idx] / (sasa.max() + 1e-8))
        return ss3, np.clip(rsa, 0.0, 1.0)
    except Exception as exc:
        warnings.warn(f"MDTraj DSSP/RSA fallback unavailable ({exc}); using coil/RSA=0.5.")

    ss3 = np.zeros((length, 3), dtype=np.float32)
    ss3[:, 2] = 1.0
    rsa = np.full(length, 0.5, dtype=np.float32)
    return ss3, rsa


def _dssp_executable() -> str:
    for name in ("mkdssp", "dssp"):
        found = shutil.which(name)
        if found:
            return found
    local_wrapper = Path(__file__).resolve().parents[2] / "tools" / "mkdssp.bat"
    if local_wrapper.exists():
        return str(local_wrapper)
    return "mkdssp"


def compute_contact_features(
    coords_ca: np.ndarray,
    contact_threshold: float = 8.0,
    knn_k: int = 8,
) -> dict[str, np.ndarray]:
    coords_ca = np.asarray(coords_ca, dtype=np.float32)
    if coords_ca.ndim != 2 or coords_ca.shape[1] != 3:
        raise ValueError("coords_ca must have shape [L, 3]")
    diff = coords_ca[:, None, :] - coords_ca[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32))
    contact_adj = (dist <= contact_threshold).astype(np.float32)
    np.fill_diagonal(contact_adj, 0.0)
    contact_degree = contact_adj.sum(axis=1).astype(np.float32)
    weights = np.exp(-dist / max(contact_threshold, 1e-6)).astype(np.float32) * contact_adj
    weighted_degree = weights.sum(axis=1).astype(np.float32)
    sorted_dist = np.sort(dist + np.eye(len(coords_ca), dtype=np.float32) * 1e6, axis=1)
    k = min(max(1, knn_k), max(1, len(coords_ca) - 1))
    knn_mean_dist = sorted_dist[:, :k].mean(axis=1).astype(np.float32)
    edge_index = np.asarray(np.nonzero(contact_adj), dtype=np.int64)
    return {
        "dist_ca": dist.astype(np.float32),
        "contact_adj": contact_adj,
        "edge_index": edge_index,
        "contact_degree": contact_degree,
        "weighted_degree": weighted_degree,
        "knn_mean_dist": knn_mean_dist,
    }


def probs_to_uncertainty(probs: np.ndarray | None, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if probs is None:
        warnings.warn("ProteinMPNN unconditional probabilities unavailable; using neutral uncertainty features.")
        return (
            np.zeros(length, dtype=np.float32),
            np.ones(length, dtype=np.float32),
            np.ones(length, dtype=np.float32),
        )
    probs = np.asarray(probs, dtype=np.float32)
    if probs.shape[0] != length:
        raise ValueError(f"Probability length {probs.shape[0]} does not match target length {length}")
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-8)
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-8)), axis=1).astype(np.float32)
    sorted_probs = np.sort(probs, axis=1)
    pmax = sorted_probs[:, -1].astype(np.float32)
    margin = (sorted_probs[:, -1] - sorted_probs[:, -2]).astype(np.float32)
    return entropy, pmax, margin


def build_target_features(
    pdb_path: str | Path,
    chain_id: str | None,
    native_seq: str | None = None,
    contact_threshold: float = 8.0,
    mpnn_probs: np.ndarray | None = None,
) -> dict[str, np.ndarray | str]:
    parsed = parse_ca_coordinates(pdb_path, chain_id)
    seq = native_seq or parsed.sequence
    if len(seq) != len(parsed.coords_ca):
        raise ValueError(
            f"native_seq length {len(seq)} does not match parsed CA length {len(parsed.coords_ca)}"
        )
    length = len(seq)
    contacts = compute_contact_features(parsed.coords_ca, contact_threshold=contact_threshold)
    ss3, rsa = _try_dssp_or_fallback(Path(pdb_path), chain_id, length, parsed.residue_ids)
    burial = (1.0 - rsa).astype(np.float32)
    terminal_dist = (np.minimum(np.arange(length), length - 1 - np.arange(length)) / max(length, 1)).astype(
        np.float32
    )
    entropy, pmax, margin = probs_to_uncertainty(mpnn_probs, length)
    static_features = np.column_stack(
        [
            contacts["contact_degree"],
            contacts["weighted_degree"],
            contacts["knn_mean_dist"],
            rsa,
            burial,
            ss3,
            terminal_dist,
            entropy,
            pmax,
            margin,
        ]
    ).astype(np.float32)
    return {
        "native_seq": seq,
        "coords_ca": parsed.coords_ca.astype(np.float32),
        "contact_adj": contacts["contact_adj"],
        "edge_index": contacts["edge_index"],
        "dist_ca": contacts["dist_ca"],
        "contact_degree": contacts["contact_degree"],
        "weighted_degree": contacts["weighted_degree"],
        "knn_mean_dist": contacts["knn_mean_dist"],
        "rsa": rsa.astype(np.float32),
        "burial": burial,
        "ss3": ss3.astype(np.float32),
        "terminal_dist": terminal_dist,
        "entropy": entropy,
        "pmax": pmax,
        "margin": margin,
        "static_features": static_features,
        "static_feature_names": np.asarray(
            [
                "contact_degree",
                "weighted_degree",
                "knn_mean_dist",
                "rsa",
                "burial",
                "ss_H",
                "ss_E",
                "ss_C",
                "terminal_dist",
                "entropy",
                "pmax",
                "margin",
            ]
        ),
    }


def sequence_from_pdb(pdb_path: str | Path, chain_id: str | None = None) -> str:
    return parse_ca_coordinates(pdb_path, chain_id).sequence
