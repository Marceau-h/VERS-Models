# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from vers_models.eval import (
    align_words,
    do_full_eval,
    do_one_sent,
    eval_numbers,
    evaluate,
    get_partial_output,
    predict,
    random_predict,
)
from vers_models.Language import EOS_ID, SOS_ID, UNK_ID, Language
from vers_models.models import S2SMultiHeadAttn, S2SNoAttn, Transfo
from vers_models.train import auto_train, expand_model_vocabulary, find_best_batch_size


def _setup_workspace(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray, Language, Language]:
    lang_dir = tmp_path / "langs" / "toy"
    in_lang = Language("1", sep=" ")
    out_lang = Language("2", sep=[" | ", "-"])
    pairs = [("a b", "1 | 2"), ("b c", "3-4"), ("a c", "5 | 6"), ("c a", "2-1")] * 4
    for p_in, p_out in pairs:
        in_lang.add_sentence(p_in)
        out_lang.add_sentence(p_out)
    X = np.array([in_lang.indices_from_sentence(p_in) for p_in, _ in pairs], dtype=np.int64)
    y = np.array([out_lang.indices_from_sentence(p_out) for _, p_out in pairs], dtype=np.int64)
    Language.save_data(X, y, in_lang, out_lang, lang_dir)
    return lang_dir, X, y, in_lang, out_lang


def test_find_best_batch_size_and_auto_train(tmp_path: Path) -> None:
    lang_dir, _, _, _, _ = _setup_workspace(tmp_path)
    model_args = {
        "lang_name": "toy",
        "embed_size": 8,
        "hidden_size": 8,
        "num_layers": 1,
        "lr": 0.01,
        "teacher_forcing_ratio": 0.5,
    }
    _, in_l, out_l, losses, _, splits, resolved_bs = auto_train(
        model_class=S2SNoAttn,
        model_args=model_args,
        num_epochs=2,
        lang_dir=lang_dir,
        batch_size=None,
        min_batch_size=2,
        max_batch_size=100,
        work_dir=tmp_path,
    )
    assert resolved_bs >= 2
    assert len(losses) == 2
    assert len(splits) == 6

    bs_str = find_best_batch_size(
        S2SNoAttn,
        {
            **model_args,
            "input_size": in_l.n_tokens,
            "output_size": out_l.n_tokens,
            "max_input_length": in_l.max_length,
            "max_output_length": out_l.max_length,
            "work_dir": tmp_path,
        },
        lang_dir,
        min_batch_size=2,
        max_batch_size=4,
        device="cpu",
    )
    assert 2 <= bs_str <= 4


@pytest.mark.parametrize("model_cls", [S2SNoAttn, S2SMultiHeadAttn, Transfo])
def test_expand_model_vocabulary_wrapper(model_cls: type, tmp_path: Path) -> None:
    extra = (
        {"hidden_size": 8, "num_layers": 1, "teacher_forcing_ratio": 0.5}
        if model_cls is S2SNoAttn
        else {"hidden_size": 8, "num_layers": 1, "teacher_forcing_ratio": 0.5, "num_heads": 4}
        if model_cls is S2SMultiHeadAttn
        else {"dropout": 0.0, "num_heads": 4, "num_encoder_layers": 1, "num_decoder_layers": 1, "ff_dim": 16}
    )
    m = model_cls(
        lang_name="toy",
        device="cpu",
        work_dir=tmp_path,
        input_size=10,
        output_size=10,
        max_input_length=5,
        max_output_length=5,
        embed_size=16,
        lr=0.001,
        **extra,
    )
    expand_model_vocabulary(m, new_src_vocab_size=15, new_trg_vocab_size=18, device="cpu")
    assert m.input_size == 15
    assert m.output_size == 18


def test_eval_helpers_and_do_full_eval(tmp_path: Path) -> None:
    _, X, y, in_lang, out_lang = _setup_workspace(tmp_path)
    model = S2SNoAttn(
        lang_name="toy",
        device="cpu",
        work_dir=tmp_path,
        input_size=in_lang.n_tokens,
        output_size=out_lang.n_tokens,
        max_input_length=in_lang.max_length,
        max_output_length=out_lang.max_length,
        embed_size=8,
        hidden_size=8,
        num_layers=1,
        lr=0.005,
        teacher_forcing_ratio=0.5,
    )

    raw = torch.tensor([[-1, 0, 999, EOS_ID]])
    cleaned = model.handle_unknown_tokens(raw, in_lang)
    assert raw[0, 0] == -1
    assert cleaned[0, 0] == UNK_ID
    assert cleaned[0, 2] == UNK_ID

    inp_lsts, pred_lsts = predict(model, [[SOS_ID, 4, EOS_ID], [SOS_ID, 4, 5, 999, EOS_ID]], in_lang, out_lang)
    assert len(inp_lsts) == 2 and len(pred_lsts) == 2

    s_in, s_out = do_one_sent(model, "unseen_tok a", in_lang, out_lang)
    assert len(s_in) >= 3 and len(s_out) >= 1

    aligned, wer = align_words(["1", "2"], ["1", "3"])
    assert aligned is not None and "\n" in aligned and wer == 0.5

    assert eval_numbers([out_lang.SOS_TOKEN, "5", "6"], [out_lang.SOS_TOKEN, "5", "4"], out_lang) == (
        2,
        0,
        1.0,
        False,
        False,
    )
    assert eval_numbers([out_lang.SOS_TOKEN, out_lang.EOS_TOKEN], [out_lang.SOS_TOKEN], out_lang) == (
        None,
        None,
        None,
        None,
        None,
    )

    rp = random_predict(X[:4], y[:4], in_lang, out_lang, model, batch_size=2, print_output=True, nb_predictions=2)
    assert len(rp) == 2

    _, acc, _, _ = evaluate(X[:4], y[:4], in_lang, out_lang, model, batch_size=2, do_print=True)
    assert 0.0 <= acc <= 1.0
    df = do_full_eval(X[:4], y[:4], in_lang, out_lang, model, batch_size=None)
    assert isinstance(df, pl.DataFrame)
    assert model.eval_path.with_suffix(".parquet").exists()
    assert not model.eval_path.with_suffix(".csv").exists()

    latent_path = get_partial_output(model, X[:4], y[:4], batch_size=None, convenience=True)
    assert latent_path.exists()
    assert (latent_path.parent / f"{latent_path.stem}_X.npy").exists()
