"""Adapter from upstream pmpnndiff checkpoints to the local sampler interface."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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


class PMPNNDiffBackend:
    """Load one frozen upstream pmpnndiff model and featurize single-chain targets."""

    def __init__(
        self,
        pmpnndiff_path: str | Path = "external/pmpnndiff",
        device: str | None = None,
        checkpoint_path: str = "weights/pmpnn_diff.ckpt",
        arm_path: str = "weights/pmpnn_arm.pt",
    ):
        self.repo_root = Path.cwd()
        self.pmpnndiff_path = (self.repo_root / pmpnndiff_path).resolve()
        if not self.pmpnndiff_path.exists():
            raise FileNotFoundError(f"Missing pmpnndiff checkout at {self.pmpnndiff_path}")
        if str(self.pmpnndiff_path) not in sys.path:
            sys.path.insert(0, str(self.pmpnndiff_path))

        from data.data_objs import PMPNNBatch
        from models.diffusion_lms import UNL_Absorbing_Diff_LM

        self._batch_cls = PMPNNBatch
        old_cwd = Path.cwd()
        os.chdir(self.pmpnndiff_path)
        try:
            with initialize_config_dir(
                config_dir=str(self.pmpnndiff_path / "config" / "clean"),
                version_base=None,
            ):
                cfg = compose(
                    config_name="inference_diff",
                    overrides=[
                        f"experiment.ckpt_path={checkpoint_path}",
                        f"lm.model.ft_path={arm_path}",
                        "dm.batch_size=1000",
                    ],
                )
            self.model = UNL_Absorbing_Diff_LM.load_from_checkpoint(
                cfg=cfg.lm,
                checkpoint_path=cfg.experiment.ckpt_path,
                map_location="cpu",
            ).eval()
        finally:
            os.chdir(old_cwd)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self.model.to(self.device)

    def featurize_target(self, row: dict) -> dict:
        return pmpnndiff_entry_from_pdb(self.repo_root, row)

    def make_denoiser(self, entry: dict) -> "PMPNNDiffDenoiser":
        obj = self._batch_cls([entry], self.device)
        return PMPNNDiffDenoiser(self.model, obj)


class PMPNNDiffDenoiser:
    """Per-target pmpnndiff denoiser with cached structure encoder state."""

    def __init__(self, model, obj):
        self.model = model
        self.obj = obj
        self.device = next(model.parameters()).device
        self.length = int(obj.mask[0].sum().item())
        X, S, mask = obj.X, obj.S, obj.mask
        chain_M, residue_idx, chain_encoding_all = obj.chain_M, obj.residue_idx, obj.chain_encoding_all
        with torch.no_grad():
            self.h_V, self.h_E, self.E_idx = model._denoise_fn.encode(
                X,
                S,
                mask,
                chain_M,
                residue_idx,
                chain_encoding_all,
            )

    @torch.no_grad()
    def predict_proba(
        self,
        current_tokens: np.ndarray,
        *,
        step: int | None = None,
        total_steps: int | None = None,
    ) -> np.ndarray:
        current = np.asarray(current_tokens, dtype=np.int64)
        if current.shape != (self.length,):
            raise ValueError(f"current_tokens must have shape [{self.length}], got {current.shape}")
        x_t = np.where(current < 0, int(self.model.mask_id), current).astype(np.int64)
        self.obj.x_t = torch.as_tensor(x_t[None, :], dtype=torch.long, device=self.device)
        t_value = self._diffusion_timestep(step, total_steps)
        t_tensor = torch.full((self.obj.B,), t_value, device=self.device, dtype=torch.long)
        one_hot_x_t = F.one_hot(self.obj.x_t, self.model.num_classes)
        h_S = self.model._denoise_fn.W_s(self.obj.B, t_tensor, self.obj.N, one_hot_x_t)
        logits = self.model._denoise_fn.decode(
            self.obj.mask,
            self.obj.chain_M,
            self.h_V,
            self.h_E,
            self.E_idx,
            h_S,
        )[0, : self.length, :20]
        probs = torch.softmax(logits, dim=-1)
        return probs.detach().cpu().numpy().astype(np.float32)

    def _diffusion_timestep(self, step: int | None, total_steps: int | None) -> int:
        if step is None or total_steps is None or total_steps <= 1:
            return 1
        progress = (int(step) - 1) / max(int(total_steps) - 1, 1)
        t = round((1.0 - progress) * (self.model.num_timesteps - 1))
        return max(1, min(self.model.num_timesteps - 1, int(t)))


def pmpnndiff_entry_from_pdb(repo_root: Path, row: dict) -> dict:
    parser = PDBParser(QUIET=True)
    pdb_path = repo_root / row["pdb_path"]
    structure = parser.get_structure(row["target_id"], str(pdb_path))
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


def find_target_row(path: str | Path, target_id: str) -> dict:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["target_id"] == target_id:
                return row
    raise ValueError(f"Target {target_id!r} not found in {path}")
