# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
from vers_models.Language import Language
from vers_models.main import predict_one
from vers_models.models import S2SNoAttn


def test_predict_one_preserves_multichar_separator(tmp_path: Path) -> None:
    from vers_models.models import S2SNoAttn

    lang_in = Language("1", sep=None)
    lang_out = Language("2", sep=" | ")
    lang_in.add_tokens(["a", "b"])
    lang_out.add_tokens(["x", "y"])

    model = S2SNoAttn(
        lang_name="toy",
        device="cpu",
        work_dir=tmp_path,
        input_size=lang_in.n_tokens,
        output_size=lang_out.n_tokens,
        max_input_length=4,
        max_output_length=4,
        embed_size=8,
        hidden_size=8,
        num_layers=1,
        lr=0.001,
        teacher_forcing_ratio=0.5,
    )
    res = predict_one("ab", lang_in, lang_out, model)
    assert isinstance(res, str)
    if len(res) > 1:
        assert " | " in res or res in {"x", "y"}
