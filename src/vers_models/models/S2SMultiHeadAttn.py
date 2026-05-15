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


from collections.abc import Iterable
from typing import Optional, Union
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import trange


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
    def _predict_single(self, src: Tensor, lang_output: Language) -> Iterable[str]:
        self.eval()
        src = self.to_tensor(src)

        with torch.inference_mode():
            embedded_src = self.encoder_embedding(src.unsqueeze(0))
            encoder_outputs, (hidden, cell) = self.encoder_lstm(embedded_src)

            if len(hidden.shape) != 3:
                raise ValueError("Hidden shape is not 3D")

            hidden = hidden.view(self.num_layers, 2, 1, self.hidden_size)
            hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
            cell = cell.view(self.num_layers, 2, 1, self.hidden_size)
            cell = torch.cat([cell[:, 0, :, :], cell[:, 1, :, :]], dim=2)

            input_ = torch.tensor([lang_output.SOS_ID], device=self.device)
            input_.fill_(lang_output.SOS_ID)

            outputs = [lang_output.SOS_ID]
            for _ in range(self.max_output_length):
                embedded_trg = self.decoder_embedding(input_).unsqueeze(1)
                output, (hidden, cell) = self.decoder_lstm(embedded_trg, (hidden, cell))
                attn_output, _ = self.multihead_attn(output, encoder_outputs, encoder_outputs)
                combined = torch.cat((output.squeeze(1), attn_output.squeeze(1)), dim=1)
                prediction = self.fc_out(combined)
                predicted_token = prediction.argmax(1).item()

                outputs.append(predicted_token)

                if predicted_token == lang_output.EOS_ID:
                    break

                input_.fill_(predicted_token)

        return [lang_output.index2token[token] for token in outputs]
    def _predict_batch(self, src: Union[list, ndarray, Tensor], lang_output: Language) -> Iterable[Iterable[str]]:
        src = self._process_batch_input(src)
        batch_size = src.size(0)

        with torch.inference_mode():
            embedded_src = self.encoder_embedding(src)
            encoder_outputs, (hidden, cell) = self.encoder_lstm(embedded_src)

            if len(hidden.shape) != 3:
                raise ValueError("Hidden shape is not 3D")

            hidden = hidden.view(self.num_layers, 2, batch_size, self.hidden_size)
            hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
            cell = cell.view(self.num_layers, 2, batch_size, self.hidden_size)
            cell = torch.cat([cell[:, 0, :, :], cell[:, 1, :, :]], dim=2)

            input_tokens = torch.full((batch_size,), lang_output.SOS_ID, device=self.device, dtype=torch.long)
            active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)

            batch_outputs = [[] for _ in range(batch_size)]

            for i in range(batch_size):
                batch_outputs[i].append(lang_output.SOS_ID)

            for step in range(self.max_output_length):
                if not active_mask.any():
                    break

                embedded_input = self.decoder_embedding(input_tokens.unsqueeze(1))
                decoder_output, (hidden, cell) = self.decoder_lstm(embedded_input, (hidden, cell))
                attn_output, _ = self.multihead_attn(decoder_output, encoder_outputs, encoder_outputs)

                combined = torch.cat((decoder_output.squeeze(1), attn_output.squeeze(1)), dim=1)
                predictions = self.fc_out(combined)
                predicted_tokens = predictions.argmax(1)

                for i in range(batch_size):
                    if active_mask[i]:
                        token_id = predicted_tokens[i].item()
                        batch_outputs[i].append(token_id)

                        if token_id == lang_output.EOS_ID:
                            active_mask[i] = False

                input_tokens = predicted_tokens

            all_results = []
            for sequence_tokens in batch_outputs:
                result = [lang_output.index2token[token] for token in sequence_tokens]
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

                    loss = F.cross_entropy(output[:, 1:].reshape(-1, output.shape[2]), trg[:, 1:].reshape(-1), ignore_index=PAD_ID)

                epoch_loss += loss.item()

                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

            losses.append(epoch_loss / len(dataloader))

            if eval_every and eval_fn and eval_args:
                if epoch % eval_every == 0:
                    evals.append(eval_fn(**eval_args))
                    pbar.set_postfix({"loss": losses[-1], "eval": evals[-1]})
            else:
                pbar.set_postfix({"loss": losses[-1]})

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
            
            self.encoder_embedding = nn.Embedding(self.input_size, self.embed_size).to(self.device)
            self.decoder_embedding = nn.Embedding(self.output_size, self.embed_size).to(self.device)
            self.fc_out = nn.Linear(self.hidden_size * 4, self.output_size).to(self.device)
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
            self.encoder_embedding = self._resize_embedding_layer(
                self.encoder_embedding, new_input_size, input_mapping, init_std
            )
            self.input_size = new_input_size
            self.params["input_size"] = self.input_size
        
        if new_output_size > old_output_size:
            self.decoder_embedding = self._resize_embedding_layer(
                self.decoder_embedding, new_output_size, output_mapping, init_std
            )
            
            self.fc_out = self._resize_linear_layer(
                self.fc_out, new_output_size, output_mapping, init_std
            )
            self.output_size = new_output_size
            self.params["output_size"] = self.output_size
        
        self.set_current_languages(merged_input_lang, merged_output_lang)
        
        return self
