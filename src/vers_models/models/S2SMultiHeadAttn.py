# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from typing import Any, ClassVar, Self

import torch
from numpy import ndarray
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

try:
    from ..Language import PAD_ID, Language
    from .BaseModel import BaseModel, InvalidConfigError
except ImportError:
    from vers_models.Language import PAD_ID, Language
    from vers_models.models.BaseModel import BaseModel, InvalidConfigError


class S2SMultiHeadAttn(BaseModel):
    """Bidirectional LSTM encoder + LSTM decoder with multi-head cross-attention."""

    ALLOWED_KEYS: ClassVar[set[str]] = {
        "input_size",
        "output_size",
        "max_input_length",
        "max_output_length",
        "embed_size",
        "hidden_size",
        "num_layers",
        "lr",
        "teacher_forcing_ratio",
        "num_heads",
        "max_grad_norm",
        "use_scheduler",
        "warmup_steps",
    }

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)

        self.input_size: int = int(self.params["input_size"])
        self.output_size: int = int(self.params["output_size"])
        self.embed_size: int = int(self.params["embed_size"])
        self.hidden_size: int = int(self.params["hidden_size"])
        self.num_layers: int = int(self.params["num_layers"])
        self.lr: float = float(self.params["lr"])
        self.teacher_forcing_ratio: float = float(self.params["teacher_forcing_ratio"])
        self.num_heads: int = int(self.params["num_heads"])
        self.max_input_length: int = int(self.params["max_input_length"])
        self.max_output_length: int = int(self.params["max_output_length"])

        if (self.hidden_size * 2) % self.num_heads != 0:
            raise InvalidConfigError(
                f"hidden_size * 2 ({self.hidden_size * 2}) must be divisible by num_heads ({self.num_heads})"
            )

        self.encoder_embedding = nn.Embedding(self.input_size, self.embed_size, padding_idx=PAD_ID)
        self.encoder_lstm = nn.LSTM(
            self.embed_size,
            self.hidden_size,
            num_layers=self.num_layers,
            bidirectional=True,
            batch_first=True,
        )

        self.decoder_embedding = nn.Embedding(self.output_size, self.embed_size, padding_idx=PAD_ID)
        self.decoder_lstm = nn.LSTM(
            self.embed_size,
            self.hidden_size * 2,
            num_layers=self.num_layers,
            batch_first=True,
        )
        self.multihead_attn = nn.MultiheadAttention(self.hidden_size * 2, self.num_heads, batch_first=True)

        # Concatenation of decoder output (hidden_size * 2) + attention context (hidden_size * 2).
        self.fc_out = nn.Linear(self.hidden_size * 4, self.output_size)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    def _rebuild_optimizer(self) -> None:
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    @staticmethod
    def _make_src_key_padding_mask(src: Tensor) -> Tensor:
        mask = src == PAD_ID
        all_pad = mask.all(dim=1)
        if all_pad.any():
            mask = mask.clone()
            mask[all_pad, 0] = False
        return mask

    def _encode(self, src: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size, src_len = src.shape
        embedded_src = self.encoder_embedding(src)
        lengths = (src != PAD_ID).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(embedded_src, lengths, batch_first=True, enforce_sorted=False)
        packed_outputs, (hidden, cell) = self.encoder_lstm(packed)
        encoder_outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=src_len)

        hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_size)
        hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
        cell = cell.view(self.num_layers, 2, batch_size, self.hidden_size)
        cell = torch.cat([cell[:, 0, :, :], cell[:, 1, :, :]], dim=2)
        src_key_padding_mask = self._make_src_key_padding_mask(src)
        return encoder_outputs, hidden, cell, src_key_padding_mask

    def partial_forward(self, src: Tensor) -> Tensor:
        self.eval()
        src = self._process_batch_input(src)
        with torch.inference_mode():
            encoder_outputs, _, _, _ = self._encode(src)
        return encoder_outputs

    def forward(self, src: Tensor, trg: Tensor, use_teacher_forcing: bool | None = None) -> Tensor:
        if use_teacher_forcing is None:
            use_teacher_forcing = self.training

        batch_size, trg_len = trg.size()
        trg_vocab_size = self.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size, device=src.device)

        encoder_outputs, hidden, cell, src_key_padding_mask = self._encode(src)
        input_ = trg[:, 0]

        for t in range(1, trg_len):
            embedded_trg = self.decoder_embedding(input_).unsqueeze(1)
            output, (hidden, cell) = self.decoder_lstm(embedded_trg, (hidden, cell))
            attn_output, _ = self.multihead_attn(
                output,
                encoder_outputs,
                encoder_outputs,
                key_padding_mask=src_key_padding_mask,
            )
            combined = torch.cat((output.squeeze(1), attn_output.squeeze(1)), dim=1)
            prediction = self.fc_out(combined)
            outputs[:, t, :] = prediction

            teacher_force = use_teacher_forcing and (torch.rand(1).item() < self.teacher_forcing_ratio)
            input_ = trg[:, t] if teacher_force else prediction.argmax(1)

        return outputs

    def _compute_loss(self, src: Tensor, trg: Tensor) -> Tensor:
        assert self.criterion is not None
        output = self(src, trg)
        output_dim = output.shape[-1]
        return self.criterion(output[:, 1:].reshape(-1, output_dim), trg[:, 1:].reshape(-1))

    def _predict_single(self, src: Tensor, lang_output: Language) -> list[str]:
        self.eval()
        src = self.to_tensor(src)
        if src.dim() == 1:
            src = src.unsqueeze(0)

        with torch.inference_mode():
            encoder_outputs, hidden, cell, src_key_padding_mask = self._encode(src)

            input_ = torch.tensor([lang_output.SOS_ID], dtype=torch.long, device=self.device)
            outputs = [lang_output.SOS_ID]
            for _ in range(self.max_output_length):
                embedded_trg = self.decoder_embedding(input_).unsqueeze(1)
                output, (hidden, cell) = self.decoder_lstm(embedded_trg, (hidden, cell))
                attn_output, _ = self.multihead_attn(
                    output,
                    encoder_outputs,
                    encoder_outputs,
                    key_padding_mask=src_key_padding_mask,
                )
                combined = torch.cat((output.squeeze(1), attn_output.squeeze(1)), dim=1)
                prediction = self.fc_out(combined)
                predicted_token = int(prediction.argmax(1).item())
                outputs.append(predicted_token)
                if predicted_token == lang_output.EOS_ID:
                    break
                input_[0] = predicted_token

        return [lang_output.itoken(token) for token in outputs]

    def _predict_batch(
        self,
        src: list | ndarray | Tensor,
        lang_output: Language,
    ) -> list[list[str]]:
        self.eval()
        src_tensor = self._process_batch_input(src)
        batch_size = src_tensor.size(0)

        with torch.inference_mode():
            encoder_outputs, hidden, cell, src_key_padding_mask = self._encode(src_tensor)

            generated = torch.full(
                (batch_size, self.max_output_length + 1),
                lang_output.PAD_ID,
                dtype=torch.long,
                device=self.device,
            )
            generated[:, 0] = lang_output.SOS_ID
            input_tokens = torch.full((batch_size,), lang_output.SOS_ID, device=self.device, dtype=torch.long)
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)
            seq_lens = torch.ones(batch_size, dtype=torch.long, device=self.device)

            for step in range(1, self.max_output_length + 1):
                if not active_mask.any():
                    break

                embedded_input = self.decoder_embedding(input_tokens).unsqueeze(1)
                decoder_output, (hidden, cell) = self.decoder_lstm(embedded_input, (hidden, cell))
                attn_output, _ = self.multihead_attn(
                    decoder_output,
                    encoder_outputs,
                    encoder_outputs,
                    key_padding_mask=src_key_padding_mask,
                )
                combined = torch.cat((decoder_output.squeeze(1), attn_output.squeeze(1)), dim=1)
                predicted_tokens = self.fc_out(combined).argmax(dim=1)

                generated[active_mask, step] = predicted_tokens[active_mask]
                seq_lens[active_mask] = step + 1
                active_mask = active_mask & (predicted_tokens != lang_output.EOS_ID)
                input_tokens = predicted_tokens

            gen_rows = generated.cpu().tolist()
            lens = seq_lens.cpu().tolist()
            return [[lang_output.itoken(tok) for tok in row[:length]] for row, length in zip(gen_rows, lens, strict=True)]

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
                self.encoder_embedding = nn.Embedding(
                    new_input_size, self.embed_size, padding_idx=PAD_ID
                ).to(self.device)
                self.input_size = new_input_size
            elif new_input_size > self.input_size:
                mapping = input_mapping or {i: i for i in range(self.input_size)}
                self.encoder_embedding = self._resize_embedding_layer(
                    self.encoder_embedding, new_input_size, mapping, init_std
                )
                self.input_size = new_input_size
            self.params["input_size"] = self.input_size

        if new_output_size is not None and new_output_size != self.output_size:
            if not preserve_weights:
                self.decoder_embedding = nn.Embedding(
                    new_output_size, self.embed_size, padding_idx=PAD_ID
                ).to(self.device)
                self.fc_out = nn.Linear(self.hidden_size * 4, new_output_size).to(self.device)
                self.output_size = new_output_size
            elif new_output_size > self.output_size:
                mapping = output_mapping or {i: i for i in range(self.output_size)}
                self.decoder_embedding = self._resize_embedding_layer(
                    self.decoder_embedding, new_output_size, mapping, init_std
                )
                self.fc_out = self._resize_linear_layer(
                    self.fc_out, new_output_size, mapping, init_std
                )
                self.output_size = new_output_size
            self.params["output_size"] = self.output_size

        self._rebuild_optimizer()
        return self
