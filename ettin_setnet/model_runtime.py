from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    hidden_size: int = 384
    num_backbone_layers: int = 10
    num_heads: int = 6
    backbone_inter_size: int = 576
    vocab_size: int = 50368
    cls_token_id: int = 50281
    sep_token_id: int = 50282
    pad_token_id: int = 50283
    rope_theta: float = 160000.0
    local_window: int = 128
    num_delib_layers: int = 6
    delib_inter_size: int = 1280
    dropout: float = 0.0
    micro_batch_decisions: int = 16
    max_pair_tokens_per_batch: int = 36000


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, inter_dim: int, dropout: float = 0.0):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * inter_dim, bias=False)
        self.down = nn.Linear(inter_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.drop(F.silu(g) * u))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class NeoXRotaryCache(nn.Module):
    def __init__(self, head_dim: int, theta: float = 160000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_cached = 0
        self._cos_table: torch.Tensor = torch.empty(0)
        self._sin_table: torch.Tensor = torch.empty(0)

    def _ensure_table(self, max_pos: int, device: torch.device) -> None:
        if max_pos >= self._max_cached or self._cos_table.device != device:
            cap = max(max_pos + 256, 8192)
            t = torch.arange(cap, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self._cos_table = emb.cos()
            self._sin_table = emb.sin()
            self._max_cached = cap

    def apply_1d(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        T = q.shape[2]
        self._ensure_table(T, q.device)
        cos = self._cos_table[:T].to(q.dtype).view(1, 1, T, -1)
        sin = self._sin_table[:T].to(q.dtype).view(1, 1, T, -1)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    def apply_2d_single(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        max_p = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else 16
        self._ensure_table(max_p, x.device)
        cos = self._cos_table[pos_ids].to(x.dtype).unsqueeze(1)
        sin = self._sin_table[pos_ids].to(x.dtype).unsqueeze(1)
        return (x * cos) + (_rotate_half(x) * sin)


class GeGLU(nn.Module):
    def __init__(self, hidden_size: int = 384, inter_size: int = 576):
        super().__init__()
        self.Wi = nn.Linear(hidden_size, 2 * inter_size, bias=False)
        self.Wo = nn.Linear(inter_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class EncoderLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden_size: int = 384, num_heads: int = 6, inter_size: int = 576, is_sliding: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.is_sliding = is_sliding
        self.attn_norm = nn.Identity() if layer_idx == 0 else nn.LayerNorm(hidden_size, eps=1e-5, bias=False)
        self.Wqkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.Wo = nn.Linear(hidden_size, hidden_size, bias=False)
        self.mlp_norm = nn.LayerNorm(hidden_size, eps=1e-5, bias=False)
        self.mlp = GeGLU(hidden_size, inter_size)

    def forward_shared_prefix(
        self,
        h_pref: torch.Tensor,
        pref_attn_mask: torch.Tensor,
        h_cand: torch.Tensor,
        p_pos_for_cand: torch.Tensor,
        cand_comb_mask: torch.Tensor,
        owner_idx: torch.Tensor,
        rope: NeoXRotaryCache,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        U, L_p, H = h_pref.shape
        C, L_o, _ = h_cand.shape
        nh, hd = self.num_heads, self.head_dim

        pn = self.attn_norm(h_pref)
        qkv_p = self.Wqkv(pn).view(U, L_p, 3, nh, hd).transpose(3, 1)
        qp_raw, kp_raw, vp = qkv_p.unbind(dim=2)
        qp, kp_self = rope.apply_1d(qp_raw, kp_raw)

        out_p = F.scaled_dot_product_attention(qp, kp_self, vp, attn_mask=pref_attn_mask)
        out_p = out_p.transpose(1, 2).contiguous().view(U, L_p, H)
        h_pref_next = h_pref + self.Wo(out_p)
        h_pref_next = h_pref_next + self.mlp(self.mlp_norm(h_pref_next))

        cn = self.attn_norm(h_cand)
        qkv_c = self.Wqkv(cn).view(C, L_o, 3, nh, hd).transpose(3, 1)
        qc_raw, kc_raw, vc = qkv_c.unbind(dim=2)
        qc, kc = rope.apply_1d(qc_raw, kc_raw)

        kp_body_raw = kp_raw[:, :, 1:, :]
        vp_body = vp[:, :, 1:, :]
        tot_kv_len = L_o + max(0, L_p - 1)
        c_step = max(1, 49152 // max(1, tot_kv_len))

        if C <= c_step:
            own = owner_idx
            kp_shifted = rope.apply_2d_single(kp_body_raw[own], p_pos_for_cand)
            k_all = torch.cat([kc, kp_shifted], dim=2)
            v_all = torch.cat([vc, vp_body[own]], dim=2)
            out_c = F.scaled_dot_product_attention(qc, k_all, v_all, attn_mask=cand_comb_mask)
            out_c = out_c.transpose(1, 2).contiguous().view(C, L_o, H)
        else:
            chunks = []
            for s in range(0, C, c_step):
                e = min(C, s + c_step)
                own = owner_idx[s:e]
                kp_shifted = rope.apply_2d_single(kp_body_raw[own], p_pos_for_cand[s:e])
                k_all = torch.cat([kc[s:e], kp_shifted], dim=2)
                v_all = torch.cat([vc[s:e], vp_body[own]], dim=2)
                oc = F.scaled_dot_product_attention(qc[s:e], k_all, v_all, attn_mask=cand_comb_mask[s:e])
                chunks.append(oc.transpose(1, 2).contiguous().view(e - s, L_o, H))
            out_c = torch.cat(chunks, dim=0)

        h_cand_next = h_cand + self.Wo(out_c)
        h_cand_next = h_cand_next + self.mlp(self.mlp_norm(h_cand_next))
        return h_pref_next, h_cand_next


class BackboneEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        H = cfg.hidden_size
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, H, padding_idx=cfg.pad_token_id)
        self.emb_norm = nn.LayerNorm(H, eps=1e-5, bias=False)
        self.rope = NeoXRotaryCache(H // cfg.num_heads, theta=cfg.rope_theta)
        self.layers = nn.ModuleList(
            [
                EncoderLayer(i, H, cfg.num_heads, cfg.backbone_inter_size, is_sliding=(i % 3 != 0))
                for i in range(cfg.num_backbone_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(H, eps=1e-5, bias=False)
        self.half_window = cfg.local_window // 2

    def build_masks(
        self, pref_mask: torch.Tensor, cand_mask: torch.Tensor, owner_idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pref_mask.device
        U, L_p = pref_mask.shape
        C, L_o = cand_mask.shape
        L_pb = max(0, L_p - 1)
        p_idx = torch.arange(L_p, device=device)
        pb_idx = torch.arange(L_pb, device=device)
        o_idx = torch.arange(L_o, device=device)

        eye_p = torch.eye(L_p, dtype=torch.bool, device=device).view(1, 1, L_p, L_p)
        pref_full = pref_mask[:, None, None, :].expand(U, 1, L_p, L_p) | eye_p
        p_dist = (p_idx[:, None] - p_idx[None, :]).abs() <= self.half_window
        pref_slide = (pref_mask[:, None, None, :] & p_dist[None, None, :, :]) | eye_p

        cand_lens = cand_mask.long().sum(dim=-1).clamp(min=1)
        p_pos_for_cand = cand_lens.unsqueeze(1) + pb_idx.unsqueeze(0)

        owner_pref_body = pref_mask[owner_idx, 1:] if L_pb > 0 else torch.zeros((C, 0), dtype=torch.bool, device=device)
        cand_full_1d = torch.cat([cand_mask, owner_pref_body], dim=1)
        all_empty = ~cand_full_1d.any(dim=-1, keepdim=True)
        cand_full_1d[:, 0:1] = cand_full_1d[:, 0:1] | all_empty
        cand_full = cand_full_1d[:, None, None, :].expand(C, 1, L_o, L_o + L_pb)

        co_dist = (o_idx[:, None] - o_idx[None, :]).abs() <= self.half_window
        diag_self = torch.eye(L_o, dtype=torch.bool, device=device).unsqueeze(0)
        cc_slide = (cand_mask.unsqueeze(1) & co_dist.unsqueeze(0)) | diag_self
        if L_pb > 0:
            cp_dist = (o_idx.view(1, L_o, 1) - p_pos_for_cand.unsqueeze(1)).abs() <= self.half_window
            cp_slide = owner_pref_body.unsqueeze(1) & cp_dist
            slide_valid = torch.cat([cc_slide, cp_slide], dim=-1)
        else:
            slide_valid = cc_slide
        cand_slide = slide_valid.unsqueeze(1)
        return pref_full, pref_slide, p_pos_for_cand, cand_full, cand_slide

    def forward(
        self,
        pref_ids: torch.Tensor,
        pref_mask: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        owner_idx: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        pref_full, pref_slide, p_pos_for_cand, cand_full, cand_slide = self.build_masks(pref_mask, cand_mask, owner_idx)
        hp = self.emb_norm(self.tok_embeddings(pref_ids))
        hc = self.emb_norm(self.tok_embeddings(cand_ids))
        pref_states: List[torch.Tensor] = [hp]
        cand_states: List[torch.Tensor] = [hc]
        for idx, layer in enumerate(self.layers):
            pm = pref_slide if layer.is_sliding else pref_full
            cm = cand_slide if layer.is_sliding else cand_full
            hp, hc = layer.forward_shared_prefix(hp, pm, hc, p_pos_for_cand, cm, owner_idx, self.rope)
            if idx == len(self.layers) - 1:
                pref_states.append(self.final_norm(hp))
                cand_states.append(self.final_norm(hc))
            else:
                pref_states.append(hp)
                cand_states.append(hc)
        return pref_states, cand_states


class SetLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, inter_size: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.set_norm = RMSNorm(hidden_size)
        self.set_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.set_post_norm = RMSNorm(hidden_size)
        self.set_o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rubric_dist_weight = nn.Parameter(torch.full((num_heads,), 0.5))
        self.cross_norm = RMSNorm(hidden_size)
        self.cross_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.cross_o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ffn_norm = RMSNorm(hidden_size)
        self.ffn = SwiGLU(hidden_size, inter_size, dropout=dropout)

    def forward(
        self,
        z: torch.Tensor,
        opt_valid_safe: torch.Tensor,
        k_counts: torch.Tensor,
        rubric_dist_mat: torch.Tensor,
        is_score_mask: torch.Tensor,
        pref_kv_state: torch.Tensor,
        pref_mask_safe: torch.Tensor,
    ) -> torch.Tensor:
        U, K, H = z.shape
        nh, hd = self.num_heads, self.head_dim
        L_p = pref_kv_state.shape[1]

        zn = self.set_norm(z)
        q, k, v = self.set_qkv(zn).chunk(3, dim=-1)
        q = q.view(U, K, nh, hd).transpose(1, 2)
        k = k.view(U, K, nh, hd).transpose(1, 2)
        v = v.view(U, K, nh, hd).transpose(1, 2)

        log_k = (k_counts.clamp(min=2.0).log() / math.log(2.0)).clamp(min=1.0).sqrt()
        scale = (log_k / math.sqrt(hd)).view(U, 1, 1, 1).to(q.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        gamma_raw = F.softplus(self.rubric_dist_weight)
        gamma = gamma_raw.view(1, nh, 1, 1) * is_score_mask.float().view(U, 1, 1, 1)
        scores = scores - (gamma * rubric_dist_mat.unsqueeze(1)).to(scores.dtype)
        scores = scores.masked_fill(~opt_valid_safe[:, None, None, :], -1e9)

        attn = torch.softmax(scores.float(), dim=-1).to(z.dtype)
        s_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(U, K, H)
        z = z + self.set_o(self.set_post_norm(s_out))

        zq = self.cross_q(self.cross_norm(z)).view(U, K, nh, hd).transpose(1, 2)
        ck, cv = self.cross_kv(pref_kv_state).chunk(2, dim=-1)
        ck = ck.view(U, L_p, nh, hd).transpose(1, 2)
        cv = cv.view(U, L_p, nh, hd).transpose(1, 2)
        c_out = F.scaled_dot_product_attention(zq, ck, cv, attn_mask=pref_mask_safe[:, None, None, :])
        z = z + self.cross_o(c_out.transpose(1, 2).contiguous().view(U, K, H))
        z = z + self.ffn(self.ffn_norm(z))
        return z


class DecisionNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        S = cfg.num_backbone_layers + 1
        self.backbone = BackboneEncoder(cfg)
        self.cand_tok_attn = nn.Linear(H, 1, bias=False)
        self.cand_state_norms = nn.ModuleList([RMSNorm(H) for _ in range(S)])
        self.cand_gate_proj = nn.Linear(H, S, bias=True)
        self.cand_mix_post_norm = RMSNorm(H)
        self.cand_mix_gate = nn.Parameter(torch.zeros(1))
        self.pref_state_norms = nn.ModuleList([RMSNorm(H) for _ in range(S)])
        self.pref_gate_proj = nn.Linear(H, cfg.num_delib_layers * S, bias=True)
        self.pref_post_norms = nn.ModuleList([RMSNorm(H) for _ in range(cfg.num_delib_layers)])
        self.task_emb = nn.Embedding(3, H)
        self.delib_layers = nn.ModuleList(
            [SetLayer(H, cfg.num_heads, cfg.delib_inter_size, cfg.dropout) for _ in range(cfg.num_delib_layers)]
        )
        self.rerank_dense = nn.Linear(H, H, bias=False)
        self.rerank_ln = nn.LayerNorm(H, eps=1e-5, bias=True)
        self.rerank_out = nn.Linear(H, 1, bias=True)
        self.comp_norm = RMSNorm(H)
        self.comp_head = nn.Linear(H, 1, bias=False)
        self.register_buffer("log_temps", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("noul_true_bias", torch.zeros(1, dtype=torch.float32))

    @staticmethod
    def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
        safe = mask.clone()
        empty = ~safe.any(dim=-1, keepdim=True)
        safe[..., 0:1] = safe[..., 0:1] | empty
        return safe

    @staticmethod
    def _deduplicate_prefixes(
        pref_ids: torch.Tensor, pref_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        U = pref_ids.shape[0]
        if U <= 1:
            return pref_ids, pref_mask, torch.zeros(U, dtype=torch.long, device=pref_ids.device)
        eq = (pref_ids.unsqueeze(1) == pref_ids.unsqueeze(0)).all(dim=-1) & (
            pref_mask.unsqueeze(1) == pref_mask.unsqueeze(0)
        ).all(dim=-1)
        first_idx = eq.int().argmax(dim=1)
        is_rep = first_idx == torch.arange(U, device=pref_ids.device)
        rep_indices = is_rep.nonzero(as_tuple=False).squeeze(-1)
        if rep_indices.numel() == U:
            return pref_ids, pref_mask, torch.arange(U, dtype=torch.long, device=pref_ids.device)
        inv_map = torch.zeros(U, dtype=torch.long, device=pref_ids.device)
        inv_map[rep_indices] = torch.arange(rep_indices.numel(), dtype=torch.long, device=pref_ids.device)
        return pref_ids[rep_indices], pref_mask[rep_indices], inv_map[first_idx]

    @staticmethod
    def compute_rubric_dist_matrix(opt_values: torch.Tensor, opt_valid: torch.Tensor) -> torch.Tensor:
        v_min = opt_values.masked_fill(~opt_valid, 1e9).min(dim=-1, keepdim=True).values
        v_max = opt_values.masked_fill(~opt_valid, -1e9).max(dim=-1, keepdim=True).values
        span = (v_max - v_min).clamp(min=1e-5)
        v_norm = ((opt_values - v_min) / span).clamp(0.0, 1.0) * opt_valid.float()
        return (v_norm.unsqueeze(2) - v_norm.unsqueeze(1)).abs()

    def forward(
        self,
        pref_ids: torch.Tensor,
        pref_mask: torch.Tensor,
        opt_ids: torch.Tensor,
        opt_mask: torch.Tensor,
        opt_valid: torch.Tensor,
        task_types: torch.Tensor,
        opt_values: torch.Tensor,
    ) -> torch.Tensor:
        U, K, L_o = opt_ids.shape
        H = self.cfg.hidden_size
        S = len(self.cand_state_norms)

        uniq_pref_ids, uniq_pref_mask, u_to_uniq = self._deduplicate_prefixes(pref_ids, pref_mask)
        valid_flat = opt_valid.view(-1)
        active_c_idx = valid_flat.nonzero(as_tuple=False).squeeze(-1)
        if active_c_idx.numel() == 0:
            active_c_idx = torch.zeros(1, dtype=torch.long, device=pref_ids.device)

        grid_owners = torch.arange(U, device=pref_ids.device).unsqueeze(1).expand(U, K).reshape(-1)
        uniq_owner_idx = u_to_uniq[grid_owners[active_c_idx]]
        cand_ids_act = opt_ids.view(U * K, L_o)[active_c_idx]
        cand_mask_act = opt_mask.view(U * K, L_o)[active_c_idx]

        uniq_pref_states, cand_states = self.backbone(
            uniq_pref_ids, uniq_pref_mask, cand_ids_act, cand_mask_act, uniq_owner_idx
        )

        cm_safe = self._safe_mask(cand_mask_act)
        tok_scores = self.cand_tok_attn(cand_states[-1]).squeeze(-1).float().masked_fill(~cm_safe, -1e9)
        tok_weights = torch.softmax(tok_scores, dim=-1).to(cand_states[-1].dtype)
        pooled_layers = [
            self.cand_state_norms[s](torch.einsum("cl,clh->ch", tok_weights, cand_states[s])) for s in range(S)
        ]
        stacked_c = torch.stack(pooled_layers, dim=0)

        cand_cls = cand_states[-1][:, 0, :]
        c_alphas = torch.softmax(self.cand_gate_proj(cand_cls).float(), dim=-1).to(cand_cls.dtype)
        c_mix = self.cand_mix_post_norm(torch.einsum("cs,sch->ch", c_alphas, stacked_c))
        u_act = cand_cls + torch.tanh(self.cand_mix_gate).to(cand_cls.dtype) * c_mix

        u_slots_flat = torch.zeros((U * K, H), device=pref_ids.device, dtype=u_act.dtype)
        u_slots_flat[active_c_idx] = u_act
        u_slots = u_slots_flat.view(U, K, H)

        rerank_feat = self.rerank_ln(F.gelu(self.rerank_dense(u_slots)))
        e_abs = -self.rerank_out(rerank_feat).squeeze(-1)

        U_uniq = uniq_pref_ids.shape[0]
        pref_cls = uniq_pref_states[-1][:, 0, :]
        p_logits = self.pref_gate_proj(pref_cls).view(U_uniq, self.cfg.num_delib_layers, S)
        p_alphas = torch.softmax(p_logits.float(), dim=-1).to(pref_cls.dtype)
        normed_p = torch.stack([self.pref_state_norms[s](uniq_pref_states[s]) for s in range(S)], dim=0)
        mixed_p = torch.einsum("uds,sulh->dulh", p_alphas, normed_p)
        pref_kvs = [self.pref_post_norms[d_i](mixed_p[d_i])[u_to_uniq] for d_i in range(self.cfg.num_delib_layers)]

        opt_valid_safe = self._safe_mask(opt_valid)
        k_counts = opt_valid.float().sum(dim=-1).clamp(min=1.0)
        dist_mat = self.compute_rubric_dist_matrix(opt_values, opt_valid)
        is_score = task_types == 2
        pref_mask_safe = self._safe_mask(pref_mask)

        z = u_slots + self.task_emb(task_types).unsqueeze(1)
        for idx, layer in enumerate(self.delib_layers):
            z = layer(z, opt_valid_safe, k_counts, dist_mat, is_score, pref_kvs[idx], pref_mask_safe)

        raw_delta = self.comp_head(self.comp_norm(z)).squeeze(-1)
        vf = opt_valid.to(raw_delta.dtype)
        mean_delta = (raw_delta * vf).sum(dim=-1, keepdim=True) / k_counts.unsqueeze(-1).to(raw_delta.dtype)
        return e_abs + (raw_delta - mean_delta) * vf


@torch.no_grad()
def predict_energies(
    model: DecisionNet,
    decisions: List[Dict[str, Any]],
    cfg: ModelConfig,
    device: torch.device,
) -> List[torch.Tensor]:
    if not decisions:
        return []
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    indexed = sorted(
        enumerate(decisions),
        key=lambda pair: (len(pair[1]["opt_toks"]), len(pair[1]["pref_ids"])),
    )
    eval_budget = max(36000, int(cfg.max_pair_tokens_per_batch * 1.5))
    results: List[Optional[torch.Tensor]] = [None] * len(decisions)
    cursor = 0
    while cursor < len(indexed):
        slice_pairs = []
        mk = mlp = mlo = 0
        while cursor < len(indexed) and len(slice_pairs) < cfg.micro_batch_decisions:
            cp = indexed[cursor]
            dc = cp[1]
            nk = max(mk, len(dc["opt_toks"]))
            nlp = max(mlp, len(dc["pref_ids"]))
            nlo = max(mlo, max(len(ot) for ot in dc["opt_toks"]))
            if slice_pairs and ((len(slice_pairs) + 1) * nk * (nlp + nlo) > eval_budget):
                break
            slice_pairs.append(cp)
            mk, mlp, mlo = nk, nlp, nlo
            cursor += 1

        U = len(slice_pairs)
        max_lp = ((mlp + 7) // 8) * 8
        max_lo = ((mlo + 7) // 8) * 8
        pref_ids = torch.full((U, max_lp), cfg.pad_token_id, dtype=torch.long)
        pref_mask = torch.zeros((U, max_lp), dtype=torch.bool)
        opt_ids = torch.full((U, mk, max_lo), cfg.pad_token_id, dtype=torch.long)
        opt_mask = torch.zeros((U, mk, max_lo), dtype=torch.bool)
        opt_valid = torch.zeros((U, mk), dtype=torch.bool)
        opt_values = torch.zeros((U, mk), dtype=torch.float32)
        task_types = torch.zeros(U, dtype=torch.long)

        for u, (_, it) in enumerate(slice_pairs):
            p = it["pref_ids"]
            pref_ids[u, : len(p)] = torch.tensor(p, dtype=torch.long)
            pref_mask[u, : len(p)] = True
            task_types[u] = int(it["task_type"])
            for k, ot in enumerate(it["opt_toks"]):
                opt_ids[u, k, : len(ot)] = torch.tensor(ot, dtype=torch.long)
                opt_mask[u, k, : len(ot)] = True
                opt_valid[u, k] = True
                opt_values[u, k] = float(it["vals"][k])

        nb = device.type == "cuda"
        with amp_ctx:
            e_out = model(
                pref_ids.to(device, non_blocking=nb),
                pref_mask.to(device, non_blocking=nb),
                opt_ids.to(device, non_blocking=nb),
                opt_mask.to(device, non_blocking=nb),
                opt_valid.to(device, non_blocking=nb),
                task_types.to(device, non_blocking=nb),
                opt_values.to(device, non_blocking=nb),
            )
        e_cpu = e_out.detach().float().cpu()
        for bi, (orig_i, dc) in enumerate(slice_pairs):
            results[orig_i] = e_cpu[bi, : len(dc["opt_toks"])]
    return [r for r in results if r is not None]
