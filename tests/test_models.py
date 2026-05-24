# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from vers_models.Language import EOS_ID, PAD_ID, SOS_ID, Language
from vers_models.models import BaseModel, InvalidConfigError, S2SMultiHeadAttn, S2SNoAttn, Transfo
from vers_models.models.Transfo import PositionalEncoding


def _make_lang(name: str, tokens: list[str], max_length: int = 8) -> Language:
    lang = Language(name, sep=" ")
    lang.add_tokens(tokens)
    lang.max_length = max_length
    return lang


def _base_config(model_cls: type[BaseModel], work_dir: Path, vocab_size: int = 20) -> dict[str, Any]:
    common: dict[str, Any] = {
        "lang_name": "toy",
        "device": torch.device("cpu"),
        "work_dir": work_dir,
        "input_size": vocab_size,
        "output_size": vocab_size,
        "max_input_length": 8,
        "max_output_length": 8,
        "embed_size": 16,
        "lr": 0.005,
        "max_grad_norm": 1.0,
        "use_scheduler": False,
        "warmup_steps": 0,
        "create_dirs": False,
    }
    if model_cls is S2SNoAttn:
        common.update({"hidden_size": 8, "num_layers": 2, "teacher_forcing_ratio": 0.5})
    elif model_cls is S2SMultiHeadAttn:
        common.update({"hidden_size": 8, "num_layers": 2, "teacher_forcing_ratio": 0.5, "num_heads": 4})
    elif model_cls is Transfo:
        common.update(
            {
                "dropout": 0.0,
                "num_heads": 4,
                "num_encoder_layers": 2,
                "num_decoder_layers": 2,
                "ff_dim": 32,
                "use_scheduler": True,
                "warmup_steps": 2,
            }
        )
    return common


@pytest.mark.parametrize("model_cls", [S2SNoAttn, S2SMultiHeadAttn, Transfo])
def test_padding_invariance_and_loss(model_cls: type[BaseModel], tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = model_cls(**_base_config(model_cls, tmp_path))
    assert model.criterion is not None
    assert model.criterion.ignore_index == PAD_ID

    src_a = torch.tensor([[SOS_ID, 4, 5, EOS_ID, PAD_ID, PAD_ID], [SOS_ID, 6, EOS_ID, PAD_ID, PAD_ID, PAD_ID]])
    trg = torch.tensor([[SOS_ID, 4, 5, EOS_ID, PAD_ID], [SOS_ID, 6, 7, EOS_ID, PAD_ID]])

    model.train()
    loss = model._compute_loss(src_a, trg)
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert not torch.isnan(param.grad).any()
            assert not torch.isinf(param.grad).any()

    model.eval()
    src_short = torch.tensor([[SOS_ID, 4, 5, EOS_ID]])
    src_padded = torch.tensor([[SOS_ID, 4, 5, EOS_ID, PAD_ID, PAD_ID]])
    trg_eval = torch.tensor([[SOS_ID, 4, 5]])

    with torch.inference_mode():
        enc_short = model.partial_forward(src_short)
        enc_padded = model.partial_forward(src_padded)[:, :4]
        assert torch.allclose(enc_short, enc_padded, atol=1e-5)

        out_short = model(src_short, trg_eval)
        out_padded = model(src_padded, trg_eval)
        assert torch.allclose(out_short, out_padded, atol=1e-5)


@pytest.mark.parametrize("model_cls", [S2SNoAttn, S2SMultiHeadAttn, Transfo])
def test_predict_single_and_batch_agree(model_cls: type[BaseModel], tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = model_cls(**_base_config(model_cls, tmp_path))
    lang_out = _make_lang("out", [f"w{i}" for i in range(16)], max_length=8)

    src = torch.tensor([[SOS_ID, 4, 5, EOS_ID, PAD_ID], [SOS_ID, 6, 7, 8, EOS_ID]])
    single_0 = model.predict(src[0], lang_out, batch_mode=False)
    single_1 = model.predict(src[1], lang_out, batch_mode=False)
    batched = model.predict(src, lang_out, batch_mode=True)

    assert batched == [single_0, single_1]

    loader = DataLoader(TensorDataset(src), batch_size=1)
    from_loader = model.predict(loader, lang_out)
    assert from_loader == batched


def test_transfo_no_target_leakage_and_learns_copy(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _base_config(Transfo, tmp_path, vocab_size=12)
    cfg["lr"] = 0.01
    cfg["use_scheduler"] = False
    model = Transfo(**cfg)
    model.eval()

    src = torch.tensor([[SOS_ID, 4, 5, 6, EOS_ID]])
    trg1 = torch.tensor([[SOS_ID, 4, 5, 6]])
    trg2 = torch.tensor([[SOS_ID, 4, 9, 6]])

    with torch.inference_mode():
        out1 = model(src, trg1)
        out2 = model(src, trg2)
    assert torch.allclose(out1[:, :2], out2[:, :2], atol=1e-6)

    seqs = torch.tensor(
        [
            [SOS_ID, 4, 5, 6, EOS_ID, PAD_ID],
            [SOS_ID, 7, 8, 9, EOS_ID, PAD_ID],
            [SOS_ID, 5, 4, 7, EOS_ID, PAD_ID],
            [SOS_ID, 9, 6, 4, EOS_ID, PAD_ID],
        ]
    )
    loader = DataLoader(TensorDataset(seqs, seqs), batch_size=4, shuffle=False)
    _, losses, _ = model.do_train(torch.device("cpu"), loader, num_epochs=45)
    assert losses[-1] < losses[0] * 0.25

    lang_out = _make_lang("out", [str(i) for i in range(4, 12)], max_length=6)
    preds = model.predict(seqs[:2], lang_out, batch_mode=True)
    assert preds[0][:5] == [lang_out.itoken(int(t)) for t in seqs[0, :5].tolist()]


def test_positional_encoding_growth() -> None:
    pe = PositionalEncoding(d_model=8, dropout=0.0, max_len=5)
    x = torch.zeros(2, 12, 8)
    out = pe(x)
    assert out.shape == (2, 12, 8)
    assert pe.pe.size(1) == 12

    with pytest.raises(InvalidConfigError):
        PositionalEncoding(d_model=7, dropout=0.0, max_len=5)


@pytest.mark.parametrize("model_cls", [S2SNoAttn, S2SMultiHeadAttn, Transfo])
def test_train_and_checkpoint_roundtrip(model_cls: type[BaseModel], tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = model_cls(**_base_config(model_cls, tmp_path))

    seen_eval_modes: list[bool] = []

    def fake_eval(**kwargs: Any) -> float:
        m = kwargs["model"]
        m.eval()
        seen_eval_modes.append(m.training)
        return 0.5

    x = torch.tensor([[SOS_ID, 4, 5, EOS_ID]] * 6)
    loader = DataLoader(TensorDataset(x, x), batch_size=2)
    _, losses, evals = model.do_train(
        torch.device("cpu"),
        loader,
        num_epochs=2,
        eval_every=1,
        eval_fn=fake_eval,
        eval_args={"model": model},
        gradient_accumulation_steps=2,
    )
    assert len(losses) == 2
    assert len(evals) == 2
    assert seen_eval_modes == [False, False]
    assert model.training is True

    _, empty_losses, empty_evals = model.do_train(torch.device("cpu"), loader, num_epochs=0)
    assert empty_losses == [] and empty_evals == []

    model_path, _ = model.save()
    models_root = model_path.parent.parent
    existing_dirs = {p.name for p in models_root.iterdir()}

    loaded, _, loaded_dir = model_cls.load("toy", device="cpu", work_dir=tmp_path)
    assert loaded_dir == model_path.parent
    assert {p.name for p in models_root.iterdir()} == existing_dirs
    assert loaded is not model
    assert loaded != model

    bad_cfg = _base_config(model_cls, tmp_path)
    bad_cfg["not_a_real_param"] = 123
    with pytest.raises(InvalidConfigError, match="Unknown parameter"):
        model_cls(**bad_cfg)


@pytest.mark.parametrize("model_cls", [S2SNoAttn, S2SMultiHeadAttn, Transfo])
def test_finetune_expands_vocab(model_cls: type[BaseModel], tmp_path: Path) -> None:
    torch.manual_seed(9)
    old_in = _make_lang("in", ["a", "b", "c"], max_length=4)
    old_out = _make_lang("out", ["x", "y"], max_length=4)

    cfg = _base_config(model_cls, tmp_path)
    cfg["input_size"] = old_in.n_tokens
    cfg["output_size"] = old_out.n_tokens
    cfg["max_input_length"] = old_in.max_length
    cfg["max_output_length"] = old_out.max_length

    model = model_cls(**cfg)
    model.set_current_languages(old_in, old_out)

    if isinstance(model, Transfo):
        old_in_w = model.src_tok_embed.weight[: old_in.n_tokens].detach().clone()
        old_out_w = model.tgt_tok_embed.weight[: old_out.n_tokens].detach().clone()
        old_head_w = model.fc_out.weight[: old_out.n_tokens].detach().clone()
    elif isinstance(model, S2SMultiHeadAttn):
        old_in_w = model.encoder_embedding.weight[: old_in.n_tokens].detach().clone()
        old_out_w = model.decoder_embedding.weight[: old_out.n_tokens].detach().clone()
        old_head_w = model.fc_out.weight[: old_out.n_tokens].detach().clone()
    else:
        old_in_w = model.encoder_embedding.weight[: old_in.n_tokens].detach().clone()
        old_out_w = model.decoder_embedding.weight[: old_out.n_tokens].detach().clone()
        old_head_w = model.fc.weight[: old_out.n_tokens].detach().clone()

    new_in = _make_lang("in", ["b", "d", "e"], max_length=12)
    new_out = _make_lang("out", ["z", "w"], max_length=14)
    model.finetune(new_in, new_out, preserve_weights=True)

    assert model.input_size == 9
    assert model.output_size == 8
    assert model.max_input_length == 12
    assert model.max_output_length == 14

    if isinstance(model, Transfo):
        assert torch.allclose(model.src_tok_embed.weight[: old_in.n_tokens], old_in_w)
        assert torch.allclose(model.tgt_tok_embed.weight[: old_out.n_tokens], old_out_w)
        assert torch.allclose(model.fc_out.weight[: old_out.n_tokens], old_head_w)
        assert model.pos_encoder.pe.size(1) >= 16
        new_head_before = model.fc_out.weight.detach().clone()
    elif isinstance(model, S2SMultiHeadAttn):
        assert torch.allclose(model.encoder_embedding.weight[: old_in.n_tokens], old_in_w)
        assert torch.allclose(model.decoder_embedding.weight[: old_out.n_tokens], old_out_w)
        assert torch.allclose(model.fc_out.weight[: old_out.n_tokens], old_head_w)
        new_head_before = model.fc_out.weight.detach().clone()
    else:
        assert torch.allclose(model.encoder_embedding.weight[: old_in.n_tokens], old_in_w)
        assert torch.allclose(model.decoder_embedding.weight[: old_out.n_tokens], old_out_w)
        assert torch.allclose(model.fc.weight[: old_out.n_tokens], old_head_w)
        new_head_before = model.fc.weight.detach().clone()

    src = torch.tensor([[SOS_ID, 4, 5, EOS_ID]])
    trg = torch.tensor([[SOS_ID, 6, 7, EOS_ID]])
    loader = DataLoader(TensorDataset(src, trg), batch_size=1)
    model.do_train(torch.device("cpu"), loader, num_epochs=1)

    if isinstance(model, (Transfo, S2SMultiHeadAttn)):
        assert not torch.allclose(model.fc_out.weight, new_head_before)
    else:
        assert not torch.allclose(model.fc.weight, new_head_before)


def test_get_root_dir_fails_cleanly_outside_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated = tmp_path / "nowhere"
    isolated.mkdir()
    monkeypatch.delenv("VERS_ROOT", raising=False)
    monkeypatch.chdir(isolated)
    with pytest.raises(FileNotFoundError, match="Could not locate a VERS workspace"):
        BaseModel.get_root_dir()


def test_packaged_configs_and_model_help() -> None:
    for cls in (S2SNoAttn, S2SMultiHeadAttn, Transfo):
        cfg = cls.default_config()
        assert cfg["input_size"] == "TO SPECIFY"
        help_txt = cls.format_model_help()
        assert cls.__name__ in help_txt
