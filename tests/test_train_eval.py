# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
import numpy as np
import pytest
from vers_models.Language import Language
from vers_models.models import S2SMultiHeadAttn, S2SNoAttn, Transfo
from vers_models.train import expand_model_vocabulary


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
