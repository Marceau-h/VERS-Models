# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path
import pytest
from vers_models.Language import Language
from vers_models.cli import TYPES_N_FUNC, infer_output_type, parse_model_args, read_vocab_from_file
from vers_models.main import predict_one
from vers_models.models import S2SNoAttn


def test_types_n_func_and_output_inference(tmp_path: Path) -> None:
    assert TYPES_N_FUNC.CSV == "csv"
    assert TYPES_N_FUNC.CSV == ".csv"
    assert TYPES_N_FUNC.UNKNOWN != TYPES_N_FUNC.CSV
    assert TYPES_N_FUNC.UNKNOWN == TYPES_N_FUNC.UNKNOWN
    assert len({TYPES_N_FUNC.CSV, TYPES_N_FUNC.JSON}) == 2

    assert infer_output_type(tmp_path / "out.csv", fallback=TYPES_N_FUNC.PARQUET) == TYPES_N_FUNC.CSV
    assert infer_output_type(tmp_path / "out_no_ext", fallback=TYPES_N_FUNC.JSON) == TYPES_N_FUNC.JSON
    with pytest.raises(ValueError, match="Unsupported output file extension"):
        infer_output_type(tmp_path / "out.xyz")


def test_parse_model_args_and_vocab_files(tmp_path: Path) -> None:
    parsed = parse_model_args(["--embed_size=32", "--lr", "0.005", "--use_scheduler=false", "--max_grad_norm", "none"])
    assert parsed == {
        "embed_size": 32,
        "lr": 0.005,
        "use_scheduler": False,
        "max_grad_norm": None,
    }
    with pytest.raises(ValueError, match="Missing value"):
        parse_model_args(["--embed_size"])

    txt_vocab = tmp_path / "vocab.txt"
    txt_vocab.write_text("alpha\nbeta\n\ngamma\n", encoding="utf-8")
    assert read_vocab_from_file(txt_vocab, "l1") == ["alpha", "beta", "gamma"]

    json_vocab = tmp_path / "vocab.json"
    json_vocab.write_text(json.dumps({"l2": ["x", "y"]}), encoding="utf-8")
    assert read_vocab_from_file(json_vocab, "l2") == ["x", "y"]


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
