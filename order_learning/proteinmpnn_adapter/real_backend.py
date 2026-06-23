"""Real ProteinMPNN backend integration for single-chain targets."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .order_override import normalize_order


ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


@dataclass
class FeaturizedTarget:
    target_id: str
    native_seq: str
    X: torch.Tensor
    S: torch.Tensor
    mask: torch.Tensor
    chain_M: torch.Tensor
    chain_encoding_all: torch.Tensor
    residue_idx: torch.Tensor
    chain_M_pos: torch.Tensor
    omit_AA_mask: torch.Tensor
    pssm_coef: torch.Tensor
    pssm_bias: torch.Tensor
    pssm_log_odds: torch.Tensor
    bias_by_res: torch.Tensor


class RealProteinMPNNBackend:
    def __init__(
        self,
        repo_path: str | Path = "external/ProteinMPNN",
        weights_path: str | Path = "external/ProteinMPNN/vanilla_model_weights/v_48_020.pt",
        device: str | None = None,
        ca_only: bool = False,
        backbone_noise: float = 0.0,
    ):
        self.repo_path = Path(repo_path).resolve()
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        from protein_mpnn_utils import ProteinMPNN

        self.utils = __import__("protein_mpnn_utils")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(str(weights_path), map_location=self.device)
        self.model = ProteinMPNN(
            ca_only=ca_only,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            augment_eps=backbone_noise,
            k_neighbors=checkpoint["num_edges"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.ca_only = ca_only
        self.weights_path = str(weights_path)

    def featurize_pdb(self, target_id: str, pdb_path: str | Path, chain_id: str = "A") -> FeaturizedTarget:
        pdbs = self.utils.parse_PDB(str(pdb_path), input_chain_list=[chain_id], ca_only=self.ca_only)
        if not pdbs:
            raise ValueError(f"No chain {chain_id!r} parsed from {pdb_path}")
        protein = pdbs[0]
        protein["name"] = target_id
        chain_id_dict = {target_id: ([chain_id], [])}
        with torch.no_grad():
            (
                X,
                S,
                mask,
                _lengths,
                chain_M,
                chain_encoding_all,
                _chain_list_list,
                _visible_list_list,
                _masked_list_list,
                _masked_chain_length_list_list,
                chain_M_pos,
                omit_AA_mask,
                residue_idx,
                _dihedral_mask,
                _tied_pos_list_of_lists_list,
                pssm_coef,
                pssm_bias,
                pssm_log_odds,
                bias_by_res,
                _tied_beta,
            ) = self.utils.tied_featurize(
                [protein],
                self.device,
                chain_id_dict,
                fixed_position_dict=None,
                omit_AA_dict=None,
                tied_positions_dict=None,
                pssm_dict=None,
                bias_by_res_dict=None,
                ca_only=self.ca_only,
            )
        native_seq = self.utils._S_to_seq(S[0], chain_M[0])
        return FeaturizedTarget(
            target_id=target_id,
            native_seq=native_seq,
            X=X,
            S=S,
            mask=mask,
            chain_M=chain_M,
            chain_encoding_all=chain_encoding_all,
            residue_idx=residue_idx,
            chain_M_pos=chain_M_pos,
            omit_AA_mask=omit_AA_mask,
            pssm_coef=pssm_coef,
            pssm_bias=pssm_bias,
            pssm_log_odds=pssm_log_odds,
            bias_by_res=bias_by_res,
        )

    @torch.no_grad()
    def unconditional_probs(self, target: FeaturizedTarget) -> np.ndarray:
        log_probs = self.model.unconditional_probs(
            target.X,
            target.mask,
            target.residue_idx,
            target.chain_encoding_all,
        )
        probs = torch.exp(log_probs[0, : len(target.native_seq), :20])
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encoder_embeddings(self, target: FeaturizedTarget) -> np.ndarray:
        E, E_idx = self.model.features(target.X, target.mask, target.residue_idx, target.chain_encoding_all)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=E.device)
        h_E = self.model.W_e(E)
        mask_attend = self.utils.gather_nodes(target.mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = target.mask.unsqueeze(-1) * mask_attend
        for layer in self.model.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, target.mask, mask_attend)
        return h_V[0, : len(target.native_seq)].detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def score_native_with_order(self, batch, native_seq: str, order, **kwargs) -> dict:
        target = self._target_from_batch(batch)
        order = normalize_order(order, length=len(target.native_seq), design_mask=kwargs.get("design_mask"))
        decoding_order = torch.as_tensor(order, dtype=torch.long, device=self.device)[None, :]
        randn = torch.zeros_like(target.chain_M)
        log_probs = self.model(
            target.X,
            target.S,
            target.mask,
            target.chain_M * target.chain_M_pos,
            target.residue_idx,
            target.chain_encoding_all,
            randn,
            use_input_decoding_order=True,
            decoding_order=decoding_order,
        )
        loss = torch.nn.functional.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]),
            target.S.reshape(-1),
            reduction="none",
        ).reshape_as(target.S)
        mask_for_loss = target.mask * target.chain_M * target.chain_M_pos
        per_residue = loss[0, : len(target.native_seq)].detach().cpu().numpy().astype(np.float32)
        per_residue[mask_for_loss[0, : len(target.native_seq)].detach().cpu().numpy() < 0.5] = np.nan
        mean_nll = float(torch.sum(loss * mask_for_loss) / torch.sum(mask_for_loss).clamp_min(1.0))
        return {"mean_nll": mean_nll, "per_residue_nll": per_residue}

    @torch.no_grad()
    def sample_with_order(
        self,
        batch,
        order,
        temperature: float = 0.1,
        num_samples: int = 1,
        seed: int = 0,
        **kwargs,
    ) -> dict:
        target = self._target_from_batch(batch)
        order = normalize_order(order, length=len(target.native_seq), design_mask=kwargs.get("design_mask"))
        decoding_order = torch.as_tensor(order, dtype=torch.long, device=self.device)[None, :]
        omit_AAs_np = np.zeros(21, dtype=np.float32)
        bias_AAs_np = np.zeros(21, dtype=np.float32)
        pssm_log_odds_mask = torch.ones_like(target.pssm_log_odds)
        sequences = []
        scores = []
        global_scores = []
        sampled_orders = []
        gen = torch.Generator(device=self.device)
        for sample_idx in range(num_samples):
            gen.manual_seed(seed + sample_idx)
            randn = torch.randn(target.chain_M.shape, device=self.device, generator=gen)
            sample_dict = self.model.sample(
                target.X,
                randn,
                target.S,
                target.chain_M,
                target.chain_encoding_all,
                target.residue_idx,
                mask=target.mask,
                temperature=temperature,
                omit_AAs_np=omit_AAs_np,
                bias_AAs_np=bias_AAs_np,
                chain_M_pos=target.chain_M_pos,
                omit_AA_mask=target.omit_AA_mask,
                pssm_coef=target.pssm_coef,
                pssm_bias=target.pssm_bias,
                pssm_multi=0.0,
                pssm_log_odds_flag=False,
                pssm_log_odds_mask=pssm_log_odds_mask,
                pssm_bias_flag=False,
                bias_by_res=target.bias_by_res,
                decoding_order_override=decoding_order,
            )
            S_sample = sample_dict["S"]
            log_probs = self.model(
                target.X,
                S_sample,
                target.mask,
                target.chain_M * target.chain_M_pos,
                target.residue_idx,
                target.chain_encoding_all,
                randn,
                use_input_decoding_order=True,
                decoding_order=sample_dict["decoding_order"],
            )
            mask_for_loss = target.mask * target.chain_M * target.chain_M_pos
            scores.append(float(self.utils._scores(S_sample, log_probs, mask_for_loss).detach().cpu().numpy()[0]))
            global_scores.append(float(self.utils._scores(S_sample, log_probs, target.mask).detach().cpu().numpy()[0]))
            sequences.append(self.utils._S_to_seq(S_sample[0], target.chain_M[0]))
            sampled_orders.append(sample_dict["decoding_order"][0].detach().cpu().numpy().astype(np.int64))
        return {
            "sequences": sequences,
            "scores": scores,
            "global_scores": global_scores,
            "order": np.asarray(order, dtype=np.int64),
            "sampled_orders": sampled_orders,
        }

    def _target_from_batch(self, batch) -> FeaturizedTarget:
        if isinstance(batch, FeaturizedTarget):
            return batch
        if isinstance(batch, dict) and "mpnn_target" in batch:
            return batch["mpnn_target"]
        raise TypeError("RealProteinMPNNBackend expects a FeaturizedTarget or {'mpnn_target': target}")
