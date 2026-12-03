"""Gloss → 自然语言 轻量 Transformer（开题报告 §6.2 的落地实现）。

相对标准 Transformer 的改动只有三处，其余保持"教科书结构"，方便写进论文：
  1) 输入端在 token embedding 上**相加**两个标量特征：置信度 conf、持续时间 dur。
     对应报告 §6.2 的"不确定性嵌入"。
  2) 位置编码用正弦式（固定），句子最长 128，学不到也没必要学。
  3) 输出层与目标 embedding **权重共享**（tie_output）。这是报告里"共享词表降低参数"
     的正确解释：真正省参数的是 output projection 与 embedding 绑定，而不是
     把 gloss 词表和汉字词表硬塞进同一个 Embedding（两者不是同一个符号空间）。

参数量账本（d=384, 4+4 层, FFN=1536，可用 python -m g2t.model 打印）：
  每层自注意力 4d² = 0.59M；每层 FFN 2·d·1536 = 1.18M
  编码器 4 × (0.59 + 1.18 + norms) ≈ 7.1M
  解码器 4 × (0.59 + 0.59 + 1.18 + norms) ≈ 9.4M
  gloss 词表 2.0k × 384 ≈ 0.77M；汉字表 ~5k × 384 ≈ 1.92M
  合计 ≈ 19M —— 报告写"约 23M"是按 16k 共享词表估的，答辩时按实际数字讲。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ModelCfg:
    src_vocab: int
    tgt_vocab: int
    d_model: int = 384
    nhead: int = 6
    enc_layers: int = 4
    dec_layers: int = 4
    ffn: int = 1536
    dropout: float = 0.2
    attn_dropout: float = 0.1
    max_len: int = 128
    use_conf: bool = True
    use_dur: bool = True
    share_src_tgt_emb: bool = False   # src 用字级切分时可以和 tgt 共表
    tie_output: bool = True
    src_pad: int = 0
    tgt_pad: int = 0


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)].to(dtype=x.dtype)


class GlossTextTransformer(nn.Module):
    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.src_emb = nn.Embedding(cfg.src_vocab, d, padding_idx=cfg.src_pad)
        if cfg.share_src_tgt_emb:
            if cfg.src_vocab != cfg.tgt_vocab:
                raise ValueError("share_src_tgt_emb 要求 src/tgt 词表大小一致（字级共享词表）")
            self.tgt_emb = self.src_emb
        else:
            self.tgt_emb = nn.Embedding(cfg.tgt_vocab, d, padding_idx=cfg.tgt_pad)

        self.conf_proj = nn.Linear(1, d) if cfg.use_conf else None
        self.dur_proj = nn.Linear(1, d) if cfg.use_dur else None
        self.emb_norm = nn.LayerNorm(d)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.src_pe = SinusoidalPE(d, cfg.max_len + 8)
        self.tgt_pe = SinusoidalPE(d, cfg.max_len + 8)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.ffn,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers,
                                             enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.ffn,
            dropout=cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)
        self.generator = nn.Linear(d, cfg.tgt_vocab, bias=False)
        if cfg.tie_output:
            self.generator.weight = self.tgt_emb.weight

        self.apply(self._init_weights)
        # embedding 单独初始化（xavier 对 embedding 不合适）
        tables = [self.src_emb] if self.tgt_emb is self.src_emb else [self.src_emb, self.tgt_emb]
        for m in tables:
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                m.weight[int(m.padding_idx or 0)].zero_()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ 编码
    def encode(self, src: torch.Tensor, src_len: torch.Tensor,
               conf: torch.Tensor | None = None, dur: torch.Tensor | None = None):
        pad_mask = src.eq(self.cfg.src_pad)          # [B, T] True = 忽略
        x = self.src_emb(src)
        if self.conf_proj is not None and conf is not None:
            x = x + self.conf_proj(conf.unsqueeze(-1))
        if self.dur_proj is not None and dur is not None:
            x = x + self.dur_proj(dur.unsqueeze(-1))
        x = self.emb_drop(self.emb_norm(self.src_pe(x)))
        memory = self.encoder(x, src_key_padding_mask=pad_mask)
        return memory, pad_mask

    # ------------------------------------------------------------------ 解码
    def decode(self, memory: torch.Tensor, pad_mask: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        t = tgt_in.size(1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        pad_mask = pad_mask.to(dtype=torch.bool)
        x = self.emb_drop(self.tgt_pe(self.tgt_emb(tgt_in)))
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tgt_in.eq(self.cfg.tgt_pad),
                         memory_key_padding_mask=pad_mask)
        return self.generator(h)

    def forward(self, src, src_len, conf, dur, tgt_in) -> torch.Tensor:
        memory, pad_mask = self.encode(src, src_len, conf, dur)
        return self.decode(memory, pad_mask, tgt_in)


# ---------------------------------------------------------------- 参数量账本
def param_report(cfg: ModelCfg) -> dict[str, float]:
    d, f = cfg.d_model, cfg.ffn
    enc = cfg.enc_layers * (4 * d * d + 2 * d * f + 6 * d)
    dec = cfg.dec_layers * (8 * d * d + 2 * d * f + 6 * d)
    emb = cfg.src_vocab * d
    if not cfg.share_src_tgt_emb:
        emb += cfg.tgt_vocab * d
    out = 0 if cfg.tie_output else cfg.tgt_vocab * d
    extra = 2 * (d + 1) * (int(cfg.use_conf) + int(cfg.use_dur)) + 2 * d
    total = enc + dec + emb + out + extra
    return {"encoder_M": enc / 1e6, "decoder_M": dec / 1e6, "embeddings_M": emb / 1e6,
            "output_head_M": out / 1e6, "total_M": total / 1e6, "total": total}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)




if __name__ == "__main__":  # 打印账本，写进论文表 6-1
    cfg = ModelCfg(src_vocab=2001, tgt_vocab=5002, d_model=384, enc_layers=4, dec_layers=4, ffn=1536)
    for k, v in param_report(cfg).items():
        print(f"{k:>14}: {v:.3f}" if isinstance(v, float) else f"{k:>14}: {v}")

