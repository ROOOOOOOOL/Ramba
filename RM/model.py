
import os
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from einops._torch_specific import allow_ops_in_compiled_graph
from torch import nn
# from torch.cuda.amp import autocast  
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from mamba_ssm import Mamba2


allow_ops_in_compiled_graph()
flex_attention = torch.compile(flex_attention)

DEBUG_Ramba = os.environ.get("Ramba_DEBUG", "0") == "1"


class MaskedAttention(nn.Module):
    """Multi-head self-attention with optional block-sparse masking."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, block_mask) -> torch.Tensor:
        """Run scaled dot-product attention with optional block mask."""
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        if block_mask is None:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                x = F.scaled_dot_product_attention(q, k, v)
        else:
            x = flex_attention(q, k, v, block_mask=block_mask)

        x = rearrange(x, "b h s d -> b s (h d)")
        return self.wo(x)


class BidirectionalMamba(nn.Module):
    """Bidirectional wrapper around a Mamba mixer."""

    def __init__(
        self, 
        d_model: int, 
        d_state: int, 
        d_conv: int, 
        expand: int,
        meta_dim: int | None = None,
        inject_dt: bool = True,
        inject_z: bool = True,
        use_mask_query_inject: bool = True,
        meta_rank: int = 32,
        meta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.fwd = Mamba2(
            d_model=d_model, 
            d_state=d_state, 
            d_conv=d_conv, 
            expand=expand,
            meta_dim=meta_dim,
            inject_dt=inject_dt,
            inject_z=inject_z,
            use_mask_query_inject=use_mask_query_inject,
            meta_rank=meta_rank,
            meta_scale=meta_scale,
        )
        self.bwd = Mamba2(
            d_model=d_model, 
            d_state=d_state, 
            d_conv=d_conv, 
            expand=expand,
            meta_dim=meta_dim,
            inject_dt=inject_dt,
            inject_z=inject_z,
            use_mask_query_inject=use_mask_query_inject,
            meta_rank=meta_rank,
            meta_scale=meta_scale,
        )

    def forward(
        self, 
        x: torch.Tensor,
        r: torch.Tensor | None = None,
        mask_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run forward/backward Mamba and sum their outputs.
        
        Args:
            x: (B, L, d_model) 
            r: (B, L, meta_dim) 
            mask_pos: (B, L) 
        """
        # Forward pass
        fwd_out = self.fwd(x, r=r, mask_pos=mask_pos)
        
        # Backward pass: 
        x_flipped = torch.flip(x, dims=[1])
        r_flipped = torch.flip(r, dims=[1]) if r is not None else None
        mask_pos_flipped = torch.flip(mask_pos, dims=[1]) if mask_pos is not None else None
        bwd_out = torch.flip(
            self.bwd(x_flipped, r=r_flipped, mask_pos=mask_pos_flipped), 
            dims=[1]
        )
        return fwd_out + bwd_out


def _run_grouped_mamba(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    mixer: BidirectionalMamba,
    view_name: str,
    r: torch.Tensor | None = None,
    mask_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Run Mamba on the full sequence; masks are ignored for the col view.
    
    Args:
        x: (B, L, d_model) 
        mask
        mixer: BidirectionalMamba
        view_name: str
        r: (B, L, meta_dim) 
        mask_pos: (B, L) 
    """
    debug_enabled = DEBUG_Ramba
    if debug_enabled:
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        t_before = time.perf_counter()

    out = mixer(x, r=r, mask_pos=mask_pos)

    if debug_enabled:
        pass  

    return out


def _make_block_mask(mask, batch_size: int, seq_len: int, device: torch.device):
    """Wrapper converting boolean attention masks into flex-attention block masks."""

    def _mod(b, h, q_idx, kv_idx):
        return mask[b, q_idx, kv_idx]

    return create_block_mask(
        mask_mod=_mod,
        B=batch_size,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=device,
        _compile=True,
    )


class ScaleAdapter(nn.Module):
    """Adapter that separates scale and direction before Mamba layer."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        # scale_mlp: 1 -> d_ff -> d_model
        self.scale_mlp = nn.Sequential(
            nn.Linear(1, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        # proj: 2*d_model -> d_ff -> d_model
        self.proj = nn.Sequential(
            nn.Linear(2 * d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D] input tensor
        Returns:
            x_prime: [B, L, D] processed tensor
        """
        # Step 1: Compute L2 norm (scale scalar) and normalize to get direction vector
        r = torch.norm(x, p=2, dim=-1, keepdim=True)  # [B, L, 1]
        u = x / (r + self.eps)  # [B, L, D] direction vector

        # Step 2: Convert scale scalar to scale vector
        log_r = torch.log(1 + r)  # [B, L, 1]
        z = self.scale_mlp(log_r)  # [B, L, D] scale vector

        # Step 3: Concatenate and project back to d_model
        x_concat = torch.cat([u, z], dim=-1)  # [B, L, 2D]
        x_prime = self.proj(x_concat)  # [B, L, D]

        return x_prime


class RambaBlock(nn.Module):
    """Hybrid block: sparse attention for feat/nbr and Mamba for col."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        d_state: int,
        d_conv: int,
        expand: int,
        meta_dim: int | None = None,
        inject_dt: bool = True,
        inject_z: bool = True,
        use_mask_query_inject: bool = True,
        meta_rank: int = 32,
        meta_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.norms = nn.ModuleDict(
            {l: nn.RMSNorm(d_model) for l in ["feat", "nbr", "col"]}
        )
        self.attn = nn.ModuleDict(
            {l: MaskedAttention(d_model, num_heads) for l in ["feat", "nbr"]}
        )
        self.mambas = nn.ModuleDict(
            {
                l: BidirectionalMamba(
                    d_model, 
                    d_state, 
                    d_conv, 
                    expand,
                    meta_dim=meta_dim,
                    inject_dt=inject_dt,
                    inject_z=inject_z,
                    use_mask_query_inject=use_mask_query_inject,
                    meta_rank=meta_rank,
                    meta_scale=meta_scale,
                )
                for l in ["col"]
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        block_masks: dict[str, torch.Tensor | None],
        attn_masks: dict[str, torch.Tensor | None],
        debug: bool = False,
        r: torch.Tensor | None = None,
        mask_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Sequentially apply col/feat/nbr updates.
        
        Args:
            x: (B, L, d_model)  
            block_masks: dict[str, torch.Tensor | None]
            attn_masks: dict[str, torch.Tensor | None]
            debug: bool
            r: (B, L, meta_dim) 
            mask_pos: (B, L) 
        """
        timings = {}
        for l in ["col", "feat", "nbr"]:
            if debug:
                if x.is_cuda:
                    torch.cuda.synchronize(x.device)
                t_view_start = time.perf_counter()

            x_norm = self.norms[l](x)
            if l in ("feat", "nbr"):
                delta = self.attn[l](x_norm, block_mask=block_masks.get(l))
            else:
                # Mamba layer (no scale adapter, scale is now in embeddings)
                delta = _run_grouped_mamba(
                    x_norm,
                    attn_masks.get(l),
                    self.mambas[l],
                    view_name=l,
                    r=r,
                    mask_pos=mask_pos,
                )
            x = x + delta

            if debug:
                if x.is_cuda:
                    torch.cuda.synchronize(x.device)
                timings[l] = (time.perf_counter() - t_view_start) * 1000

        return x


class Ramba(nn.Module):
    """Relational model mixing attention (feat/nbr) with Mamba (col)."""
    
    _mask_stats_file = None
    _mask_stats_counter = 0
    _mask_stats_file_path = None
    _mask_stats_pending = None  

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        d_text: int,
        num_heads: int,
        d_ff: int,
        d_state: int,
        d_conv: int,
        expand: int,
        meta_dim: int | None = None,  
        inject_dt: bool = True,
        inject_z: bool = True,
        use_mask_query_inject: bool = True,
        meta_rank: int = 32,
        meta_scale: float = 1.0,
        mask_stats_dir: str | None = None,  
    ) -> None:
        super().__init__()
        
        if mask_stats_dir is not None and Ramba._mask_stats_file is None:
            stats_dir = Path(mask_stats_dir).expanduser()
            stats_dir.mkdir(parents=True, exist_ok=True)
            Ramba._mask_stats_file_path = stats_dir / "mask_type_stats.txt"
            Ramba._mask_stats_file = open(Ramba._mask_stats_file_path, "w", encoding="utf-8")
            Ramba._mask_stats_file.write(
                "batch_idx\tbatch_size\ttotal_masks\tnumber\ttext\tdatetime\tboolean\tpadding_masks\t"
                "loss_number\tloss_text\tloss_datetime\tloss_boolean\tloss_total\t"
                "label_zero_number\tlabel_zero_datetime\n"
            )
            Ramba._mask_stats_file.flush()
            print(f"[MASK STATS] Initialized mask type statistics file: {Ramba._mask_stats_file_path}")

        self.enc_dict = nn.ModuleDict(
            {
                "number": nn.Linear(1, d_model, bias=True),
                "text": nn.Linear(d_text, d_model, bias=True),
                "datetime": nn.Linear(1, d_model, bias=True),
                "col_name": nn.Linear(d_text, d_model, bias=True),
                "boolean": nn.Linear(1, d_model, bias=True),
                "scale": nn.Linear(1, d_model, bias=True),
            }
        )
        self.dec_dict = nn.ModuleDict(
            {
                "number": nn.Sequential(
                    nn.RMSNorm(d_model),
                    nn.Linear(d_model, d_ff, bias=True),
                    nn.SiLU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_ff, 1, bias=True),
                ),
                "text": nn.Linear(d_model, d_text, bias=True),
                "datetime": nn.Sequential(
                    nn.RMSNorm(d_model),
                    nn.Linear(d_model, d_ff, bias=True),
                    nn.SiLU(),
                    nn.Dropout(0.1),
                    nn.Linear(d_ff, 1, bias=True),
                ),
                "boolean": nn.Linear(d_model, 1, bias=True),
            }
        )
        self.norm_dict = nn.ModuleDict(
            {
                "number": nn.RMSNorm(d_model),
                "text": nn.RMSNorm(d_model),
                "datetime": nn.RMSNorm(d_model),
                "col_name": nn.RMSNorm(d_model),
                "boolean": nn.RMSNorm(d_model),
                "scale": nn.RMSNorm(d_model),
            }
        )
        self.mask_embs = nn.ParameterDict(
            {
                t: nn.Parameter(torch.randn(d_model))
                for t in ["number", "text", "datetime", "boolean"]
            }
        )
        # Learnable alpha parameter for scale embedding, initialized to 0.1
        self.scale_alpha = nn.Parameter(torch.tensor(0.1))
        self.blocks = nn.ModuleList(
            [
                RambaBlock(
                    d_model, 
                    num_heads, 
                    d_ff, 
                    d_state, 
                    d_conv, 
                    expand,
                    meta_dim=meta_dim,
                    inject_dt=inject_dt,
                    inject_z=inject_z,
                    use_mask_query_inject=use_mask_query_inject,
                    meta_rank=meta_rank,
                    meta_scale=meta_scale,
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.RMSNorm(d_model)
    
    @classmethod
    def close_mask_stats_file(cls):
        if cls._mask_stats_file is not None:
            cls._mask_stats_file.close()
            cls._mask_stats_file = None
            print(f"[MASK STATS] Closed mask type statistics file: {cls._mask_stats_file_path}")

    def forward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Encode a relational mini-batch and output loss alongside predictions.

        Returns:
            loss_out: Scalar loss averaged across supervised entries.
            yhat_out: Dictionary mapping semantic types to model outputs.
        """
        node_idxs = batch["node_idxs"]
        f2p_nbr_idxs = batch["f2p_nbr_idxs"]
        is_padding = batch["is_padding"]

        batch_size, seq_len = node_idxs.shape
        device = node_idxs.device

        pad = (~is_padding[:, :, None]) & (~is_padding[:, None, :])
        same_node = node_idxs[:, :, None] == node_idxs[:, None, :]
        kv_in_f2p = (node_idxs[:, None, :, None] == f2p_nbr_idxs[:, :, None, :]).any(-1)
        q_in_f2p = (node_idxs[:, :, None, None] == f2p_nbr_idxs[:, None, :, :]).any(-1)
        if DEBUG_Ramba:
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_total_start = time.perf_counter()

        if DEBUG_Ramba:
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_mask_start = time.perf_counter()

        attn_masks = {
            "feat": (same_node | kv_in_f2p) & pad,
            "nbr": q_in_f2p & pad,
            "col": None,
        }
        for key in attn_masks:
            if attn_masks[key] is not None:
                attn_masks[key] = attn_masks[key].contiguous()

        make_block_mask = partial(
            _make_block_mask, batch_size=batch_size, seq_len=seq_len, device=device
        )
        block_masks = {
            l: make_block_mask(attn_masks[l]) if l in ("feat", "nbr") else None
            for l in ["feat", "nbr", "col"]
        }

        x = 0
        col_name_emb = (
            self.norm_dict["col_name"](
                self.enc_dict["col_name"](batch["col_name_values"])
            )
            * (~is_padding)[..., None]
        )  # (B, L, d_model)
        x = x + col_name_emb

        # Add scale_values embedding
        # Mask out scale_values for masked positions to prevent data leakage
        scale_values = batch["scale_values"].unsqueeze(-1)  # [B, L] -> [B, L, 1]
        masks = batch["masks"]  # [B, L] boolean tensor for masked positions
        
        scale_values = torch.clamp(scale_values, min=-1.1, max=1.1)
        scale_values = torch.nan_to_num(scale_values, nan=0.0, posinf=1.0, neginf=-1.0)
        
        with torch.no_grad():
            if torch.isnan(self.scale_alpha) or torch.isinf(self.scale_alpha):
                self.scale_alpha.data = torch.tensor(0.1, device=self.scale_alpha.device, dtype=self.scale_alpha.dtype)
            self.scale_alpha.data = torch.clamp(self.scale_alpha.data, min=-1.0, max=1.0)
        
        
        # Compute scale embedding
        scale_encoded = self.enc_dict["scale"](scale_values)
        
        scale_encoded = torch.nan_to_num(scale_encoded, nan=0.0, posinf=1.0, neginf=-1.0)
        
        scale_emb = self.scale_alpha * torch.tanh(scale_encoded)
        
        scale_emb = torch.nan_to_num(scale_emb, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Apply mask to prevent data leakage
        x = x + scale_emb * (~masks & ~is_padding)[..., None]

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            values = batch[t + "_values"]
            values = torch.nan_to_num(values, nan=0.0, posinf=1e6, neginf=-1e6)
            
            x = x + (
                self.norm_dict[t](self.enc_dict[t](values))
                * ((batch["sem_types"] == i) & ~batch["masks"] & ~is_padding)[..., None]
            )
            x = x + (
                self.mask_embs[t]
                * ((batch["sem_types"] == i) & batch["masks"] & ~is_padding)[..., None]
            )

            x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        use_meta_inject = (
            len(self.blocks) > 0 and 
            hasattr(self.blocks[0].mambas["col"].fwd, 'meta_dim') and
            self.blocks[0].mambas["col"].fwd.meta_dim is not None
        )
        
        r = col_name_emb if use_meta_inject else None  # (B, L, d_model) 或 None

        mask_pos = masks.bool() if masks is not None else None  # (B, L)

        for block_idx, block in enumerate(self.blocks):
            x = block(x, block_masks, attn_masks, debug=False, r=r, mask_pos=mask_pos)
            
            x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        x = self.norm_out(x)
        
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)

        loss_out = x.new_zeros(())
        yhat_out = {"number": None, "text": None, "datetime": None, "boolean": None}
        
        sem_types = batch["sem_types"]
        masks = batch["masks"].bool()

        for i, t in enumerate(["number", "text", "datetime", "boolean"]):
            x_decoder = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
            x_decoder = torch.clamp(x_decoder, min=-1e6, max=1e6)
            
            yhat = self.dec_dict[t](x_decoder)
            y = batch[f"{t}_values"]
            
            yhat = torch.nan_to_num(yhat, nan=0.0, posinf=1e6, neginf=-1e6)
            y = torch.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)
            
            sem_type_mask = (sem_types == i) & masks

            if not sem_type_mask.any():
                if t in yhat_out:
                    loss_out = loss_out + (yhat.sum() * 0.0)
                    yhat_out[t] = yhat
                continue

            if t in ("number", "datetime"):
                yhat_clamped = torch.clamp(yhat, min=-100.0, max=100.0)
                y_clamped = torch.clamp(y, min=-100.0, max=100.0)
                loss_t = F.huber_loss(yhat_clamped, y_clamped, reduction="none").mean(-1)
                
            elif t == "boolean":
                yhat_clamped = torch.clamp(yhat, min=-88.0, max=88.0)
                y_target = (y > 0).float()
                loss_t = F.binary_cross_entropy_with_logits(
                    yhat_clamped, y_target, reduction="none"
                ).mean(-1)
            elif t == "text":
                raise ValueError("masking text not supported")

            loss_weight = 2.0 if t == "number" else 1.0
            loss_t = torch.nan_to_num(loss_t, nan=0.0, posinf=1e6, neginf=-1e6)
            loss_t = torch.clamp(loss_t, min=0.0, max=1e6)
            loss_contribution = (loss_t * sem_type_mask * loss_weight).sum()
            if torch.isnan(loss_contribution) or torch.isinf(loss_contribution):
                loss_contribution = torch.tensor(0.0, device=loss_out.device, dtype=loss_out.dtype, requires_grad=True)
            loss_out = loss_out + loss_contribution

            if t in yhat_out:
                yhat_out[t] = yhat

        # Protect against division by zero
        masks_sum = masks.sum()
        if masks_sum == 0:
            masks_sum = torch.tensor(1.0, device=loss_out.device, dtype=loss_out.dtype)
        loss_out = loss_out / masks_sum
        
        if torch.isnan(loss_out) or torch.isinf(loss_out):
            loss_out = torch.tensor(0.0, device=loss_out.device, dtype=loss_out.dtype, requires_grad=True)
        
        loss_out = loss_out + (self.scale_alpha * 0.0)

        return loss_out, yhat_out
