# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import math
from typing import Any, ClassVar, Self

import torch
from numpy import ndarray
from torch import Tensor, nn
from torch.nn import Transformer

try:
    from ..Language import PAD_ID, Language
    from .BaseModel import BaseModel, InvalidConfigError
except ImportError:
    from vers_models.Language import PAD_ID, Language
    from vers_models.models.BaseModel import BaseModel, InvalidConfigError


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for batch_first tensors [batch, seq_len, d_model]."""

    pe: Tensor

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        if d_model % 2 != 0:
            raise InvalidConfigError(f"embed_size (d_model) must be even for PositionalEncoding, got {d_model}")
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer(
            "pe",
            self._build_pe(max_len, d_model, torch.device("cpu"), torch.float32),
            persistent=False,
        )

    @staticmethod
    def _build_pe(max_len: int, d_model: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        position = torch.arange(max_len, device=device, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model, device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe.to(dtype=dtype)

    def ensure_max_len(self, max_len: int) -> None:
        if max_len > self.pe.size(1):
            self.pe = self._build_pe(max_len, self.d_model, self.pe.device, self.pe.dtype)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            self.pe = self._build_pe(seq_len, self.d_model, x.device, x.dtype)
        return self.dropout(x + self.pe[:, :seq_len])


class Transfo(BaseModel):
    """Encoder-decoder Transformer for sequence-to-sequence tasks."""

    ALLOWED_KEYS: ClassVar[set[str]] = {
        "input_size",
        "output_size",
        "max_input_length",
        "max_output_length",
        "embed_size",
        "dropout",
        "num_heads",
        "num_encoder_layers",
        "num_decoder_layers",
        "ff_dim",
        "lr",
        "max_grad_norm",
        "use_scheduler",
        "warmup_steps",
    }

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)

        self.embed_size: int = int(self.params["embed_size"])
        self.input_size: int = int(self.params["input_size"])
        self.output_size: int = int(self.params["output_size"])
        self.max_input_length: int = int(self.params["max_input_length"])
        self.max_output_length: int = int(self.params["max_output_length"])
        self.dropout: float = float(self.params["dropout"])
        self.num_heads: int = int(self.params["num_heads"])
        self.num_encoder_layers: int = int(self.params["num_encoder_layers"])
        self.num_decoder_layers: int = int(self.params["num_decoder_layers"])
        self.ff_dim: int = int(self.params["ff_dim"])
        self.lr: float = float(self.params["lr"])

        if self.embed_size % 2 != 0:
            raise InvalidConfigError(f"embed_size must be even, got {self.embed_size}")
        if self.embed_size % self.num_heads != 0:
            raise InvalidConfigError(
                f"embed_size ({self.embed_size}) must be divisible by num_heads ({self.num_heads})"
            )

        self.src_tok_embed = nn.Embedding(self.input_size, self.embed_size, padding_idx=PAD_ID)
        self.tgt_tok_embed = nn.Embedding(self.output_size, self.embed_size, padding_idx=PAD_ID)
        self.embed_scale = math.sqrt(self.embed_size)
        # Saved Language arrays include SOS and EOS, so max sequence length is max_length + 2.
        pe_max_len = max(self.max_input_length, self.max_output_length) + 2
        self.pos_encoder = PositionalEncoding(self.embed_size, self.dropout, pe_max_len)

        self.transformer = Transformer(
            d_model=self.embed_size,
            nhead=self.num_heads,
            num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout,
            batch_first=True,
        )
        self.fc_out = nn.Linear(self.embed_size, self.output_size)
        self.src_pad_idx = PAD_ID

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    def _rebuild_optimizer(self) -> None:
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    def _on_lengths_updated(self) -> None:
        self.pos_encoder.ensure_max_len(max(self.max_input_length, self.max_output_length) + 2)

    def make_src_key_padding_mask(self, src: Tensor) -> Tensor:
        mask = src == self.src_pad_idx
        all_pad = mask.all(dim=1)
        if all_pad.any():
            mask = mask.clone()
            mask[all_pad, 0] = False
        return mask

    def make_tgt_mask(self, tgt: Tensor) -> Tensor:
        """Generate boolean causal mask where True blocks attention to future positions."""
        seq_len = tgt.size(1)
        return torch.triu(torch.ones(seq_len, seq_len, device=tgt.device, dtype=torch.bool), diagonal=1)

    def partial_forward(self, src: Tensor) -> Tensor:
        self.eval()
        src = self._process_batch_input(src)
        with torch.inference_mode():
            src_mask = self.make_src_key_padding_mask(src)
            embed_src = self.pos_encoder(self.src_tok_embed(src) * self.embed_scale)
            memory = self.transformer.encoder(embed_src, src_key_padding_mask=src_mask)
        return memory

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        src_mask = self.make_src_key_padding_mask(src)
        tgt_mask = self.make_src_key_padding_mask(tgt)
        subsequent_mask = self.make_tgt_mask(tgt)

        embed_src = self.pos_encoder(self.src_tok_embed(src) * self.embed_scale)
        embed_tgt = self.pos_encoder(self.tgt_tok_embed(tgt) * self.embed_scale)

        out = self.transformer(
            src=embed_src,
            tgt=embed_tgt,
            src_key_padding_mask=src_mask,
            tgt_key_padding_mask=tgt_mask,
            memory_key_padding_mask=src_mask,
            tgt_mask=subsequent_mask,
            tgt_is_causal=True,
        )
        return self.fc_out(out)

    def _compute_loss(self, src: Tensor, trg: Tensor) -> Tensor:
        assert self.criterion is not None
        decoder_input = trg[:, :-1]
        target = trg[:, 1:]
        output = self(src, decoder_input)
        return self.criterion(output.reshape(-1, output.shape[-1]), target.reshape(-1))

    def _predict_single(self, src: Tensor, lang_output: Language) -> list[str]:
        self.eval()
        src = self.to_tensor(src)
        if src.dim() == 1:
            src = src.unsqueeze(0)

        with torch.inference_mode():
            src_mask = self.make_src_key_padding_mask(src)
            embed_src = self.pos_encoder(self.src_tok_embed(src) * self.embed_scale)
            memory = self.transformer.encoder(embed_src, src_key_padding_mask=src_mask)

            outputs = [lang_output.SOS_ID]
            for _ in range(self.max_output_length):
                tgt = torch.tensor(outputs, dtype=torch.long, device=self.device).unsqueeze(0)
                tgt_mask = self.make_tgt_mask(tgt)
                embed_tgt = self.pos_encoder(self.tgt_tok_embed(tgt) * self.embed_scale)
                dec = self.transformer.decoder(
                    embed_tgt,
                    memory,
                    tgt_mask=tgt_mask,
                    memory_key_padding_mask=src_mask,
                    tgt_is_causal=True,
                )
                logits = self.fc_out(dec)
                next_token = int(logits[0, -1].argmax().item())
                outputs.append(next_token)
                if next_token == lang_output.EOS_ID:
                    break

        return [lang_output.itoken(idx) for idx in outputs]

    def _predict_batch(
        self,
        src: list | ndarray | Tensor,
        lang_output: Language,
    ) -> list[list[str]]:
        self.eval()
        src_tensor = self._process_batch_input(src)
        batch_size = src_tensor.size(0)

        with torch.inference_mode():
            src_mask = self.make_src_key_padding_mask(src_tensor)
            embed_src = self.pos_encoder(self.src_tok_embed(src_tensor) * self.embed_scale)
            memory = self.transformer.encoder(embed_src, src_key_padding_mask=src_mask)

            tgt_batch = torch.full(
                (batch_size, self.max_output_length + 1),
                PAD_ID,
                dtype=torch.long,
                device=self.device,
            )
            tgt_batch[:, 0] = lang_output.SOS_ID
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)
            seq_lens = torch.ones(batch_size, dtype=torch.long, device=self.device)

            for step in range(self.max_output_length):
                if not active_mask.any():
                    break

                current_tgt_batch = tgt_batch[:, : step + 1]
                tgt_mask = self.make_tgt_mask(current_tgt_batch)
                embed_tgt = self.pos_encoder(self.tgt_tok_embed(current_tgt_batch) * self.embed_scale)

                decoder_output = self.transformer.decoder(
                    embed_tgt,
                    memory,
                    tgt_mask=tgt_mask,
                    memory_key_padding_mask=src_mask,
                    tgt_is_causal=True,
                )
                logits = self.fc_out(decoder_output)
                next_tokens = logits[:, step, :].argmax(dim=1)

                tgt_batch[active_mask, step + 1] = next_tokens[active_mask]
                seq_lens[active_mask] = step + 2
                active_mask = active_mask & (next_tokens != lang_output.EOS_ID)

            gen_rows = tgt_batch.cpu().tolist()
            lens = seq_lens.cpu().tolist()
            return [[lang_output.itoken(idx) for idx in row[:length]] for row, length in zip(gen_rows, lens, strict=True)]

    def expand_vocabulary(
        self,
        new_input_size: int | None = None,
        new_output_size: int | None = None,
        input_mapping: dict[int, int] | None = None,
        output_mapping: dict[int, int] | None = None,
        preserve_weights: bool = True,
        init_std: float = 0.1,
    ) -> Self:
        if new_input_size is not None and new_input_size != self.input_size:
            if not preserve_weights:
                self.src_tok_embed = nn.Embedding(
                    new_input_size, self.embed_size, padding_idx=PAD_ID
                ).to(self.device)
                self.input_size = new_input_size
            elif new_input_size > self.input_size:
                mapping = input_mapping or {i: i for i in range(self.input_size)}
                self.src_tok_embed = self._resize_embedding_layer(
                    self.src_tok_embed, new_input_size, mapping, init_std
                )
                self.input_size = new_input_size
            self.params["input_size"] = self.input_size

        if new_output_size is not None and new_output_size != self.output_size:
            if not preserve_weights:
                self.tgt_tok_embed = nn.Embedding(
                    new_output_size, self.embed_size, padding_idx=PAD_ID
                ).to(self.device)
                self.fc_out = nn.Linear(self.embed_size, new_output_size).to(self.device)
                self.output_size = new_output_size
            elif new_output_size > self.output_size:
                mapping = output_mapping or {i: i for i in range(self.output_size)}
                self.tgt_tok_embed = self._resize_embedding_layer(
                    self.tgt_tok_embed, new_output_size, mapping, init_std
                )
                self.fc_out = self._resize_linear_layer(
                    self.fc_out, new_output_size, mapping, init_std
                )
                self.output_size = new_output_size
            self.params["output_size"] = self.output_size

        self._rebuild_optimizer()
        return self
