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

from collections.abc import Iterable
from typing import List, Optional, Union
from torch.utils.data import DataLoader
from tqdm import trange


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
    def _predict_single(self, src: Tensor, lang_output: Language) -> Iterable[str]:
        self.eval()
        src = self.to_tensor(src)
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
                    memory_key_padding_mask=src_mask
                )
                logits = self.fc_out(dec)
                next_token = logits[0, -1].argmax().item()
                outputs.append(next_token)
                if next_token == lang_output.EOS_ID:
                    break

            return [lang_output.index2token[idx] for idx in outputs]
    def _predict_batch(self, src: Union[list, ndarray, Tensor], lang_output: Language) -> List[List[str]]:
        """Optimized batch prediction processing all sequences simultaneously."""
        src = self._process_batch_input(src)
        batch_size = src.size(0)

        with torch.inference_mode():
            src_mask = self.make_src_key_padding_mask(src)
            embed_src = self.pos_encoder(self.src_tok_embed(src) * self.embed_scale)
            memory = self.transformer.encoder(embed_src, src_key_padding_mask=src_mask)

            batch_outputs = [[lang_output.SOS_ID] for _ in range(batch_size)]

            active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)

            for step in range(self.max_output_length):
                if not active_mask.any():
                    break

                max_tgt_len = max(len(seq) for seq in batch_outputs)

                tgt_batch = torch.full(
                    (batch_size, max_tgt_len),
                    PAD_ID,
                    dtype=torch.long,
                    device=self.device
                )

                for i, seq in enumerate(batch_outputs):
                    tgt_batch[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)

                tgt_mask = self.make_tgt_mask(tgt_batch)
                tgt_key_padding_mask = self.make_src_key_padding_mask(tgt_batch)

                embed_tgt = self.pos_encoder(self.tgt_tok_embed(tgt_batch) * self.embed_scale)

                decoder_output = self.transformer.decoder(
                    embed_tgt,
                    memory,
                    tgt_mask=tgt_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=src_mask
                )

                logits = self.fc_out(decoder_output)

                next_tokens = []
                for i in range(batch_size):
                    if active_mask[i]:
                        last_pos = len(batch_outputs[i]) - 1
                        next_token = logits[i, last_pos].argmax().item()
                        next_tokens.append(next_token)
                        batch_outputs[i].append(next_token)

                        if next_token == lang_output.EOS_ID:
                            active_mask[i] = False

            all_results = []
            for sequence_tokens in batch_outputs:
                result = [lang_output.index2token[idx] for idx in sequence_tokens]
                all_results.append(result)

            return all_results
    def do_train(
            self,
            device:torch.device,
            dataloader:DataLoader,
            num_epochs:int = 10,
            eval_every: Optional[int] = None,
            eval_fn: Optional[callable] = None,
            eval_args: Optional[dict] = None,
            from_epoch: int = 0,
            **kwargs,
    ):
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
        self.train()

        losses = []
        evals = []

        pbar = trange(1 + from_epoch, num_epochs + 1 + from_epoch, desc="Epochs", unit="epoch")
        for epoch in pbar:
            epoch_loss = 0

            for src, trg in dataloader:
                src, trg = src.to(device), trg.to(device)

                self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(enabled=scaler is not None, device_type="cuda"):
                    output = self(src, trg)
                    output_dim = output.shape[-1]
                    out = output[:, 1:].reshape(-1, output_dim)
                    target = trg[:, 1:].reshape(-1)
                    loss = self.criterion(out, target)

                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                epoch_loss += loss.item()

            losses.append(epoch_loss / len(dataloader))
            pbar.set_postfix({"loss": losses[-1]})

            if eval_every and eval_fn and eval_args:
                if epoch % eval_every == 0:
                    evals.append(eval_fn(self, **eval_args))

        return self, losses, evals
    def finetune(
            self,
            new_input_lang: Language,
            new_output_lang: Language,
            preserve_weights: bool = True,
            init_std: float = 0.1
    ):
        """Fine-tune the model for new languages by adjusting layer sizes and preserving weights."""
        if not preserve_weights:
            self.input_size = new_input_lang.n_tokens
            self.output_size = new_output_lang.n_tokens
            self.params["input_size"] = self.input_size
            self.params["output_size"] = self.output_size
            
            self.src_tok_embed = nn.Embedding(self.input_size, self.embed_size).to(self.device)
            self.tgt_tok_embed = nn.Embedding(self.output_size, self.embed_size).to(self.device)
            self.fc_out = nn.Linear(self.embed_size, self.output_size).to(self.device)
            return self
        
        merged_input_lang = new_input_lang
        merged_output_lang = new_output_lang
        
        if hasattr(self, '_current_input_lang') and self._current_input_lang is not None:
            merged_input_lang = self._merge_vocabularies(self._current_input_lang, new_input_lang)
        
        if hasattr(self, '_current_output_lang') and self._current_output_lang is not None:
            merged_output_lang = self._merge_vocabularies(self._current_output_lang, new_output_lang)
        
        if hasattr(self, '_current_input_lang') and self._current_input_lang is not None:
            input_mapping = self._create_vocab_mapping(self._current_input_lang, merged_input_lang)
        else:
            min_size = min(self.input_size, merged_input_lang.n_tokens)
            input_mapping = {i: i for i in range(min_size)}
        
        if hasattr(self, '_current_output_lang') and self._current_output_lang is not None:
            output_mapping = self._create_vocab_mapping(self._current_output_lang, merged_output_lang)
        else:
            min_size = min(self.output_size, merged_output_lang.n_tokens)
            output_mapping = {i: i for i in range(min_size)}
        
        old_input_size = self.input_size
        old_output_size = self.output_size
        new_input_size = merged_input_lang.n_tokens
        new_output_size = merged_output_lang.n_tokens
        
        if new_input_size > old_input_size:
            self.src_tok_embed = self._resize_embedding_layer(
                self.src_tok_embed, new_input_size, input_mapping, init_std
            )
            self.input_size = new_input_size
            self.params["input_size"] = self.input_size
        
        if new_output_size > old_output_size:
            self.tgt_tok_embed = self._resize_embedding_layer(
                self.tgt_tok_embed, new_output_size, output_mapping, init_std
            )
            
            self.fc_out = self._resize_linear_layer(
                self.fc_out, new_output_size, output_mapping, init_std
            )
            self.output_size = new_output_size
            self.params["output_size"] = self.output_size
        
        self.set_current_languages(merged_input_lang, merged_output_lang)
        
        return self
