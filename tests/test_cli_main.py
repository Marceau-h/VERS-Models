# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path

import polars as pl
import pytest

from vers_models.cli import (
    TYPES_N_FUNC,
    build_parser,
    cli,
    infer_output_type,
    parse_model_args,
    read_vocab_from_file,
)
from vers_models.Language import Language
from vers_models.main import predict_one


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


def test_parser_defaults_and_model_help(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    parser = build_parser()
    ns = parser.parse_args(["--lang_name", "x", "--model_class", "no_attn", "--no-default_to_latest"])
    assert ns.default_to_latest is False

    cli(["--model_help", "transfo"])
    out = capsys.readouterr().out
    assert "Model parameters for Transfo" in out

    pairs = tmp_path / "pairs.txt"
    pairs.write_text("ab\t1|2\ncd\t3|4\n", encoding="utf-8")
    cli(["--work_dir", str(tmp_path), "--make_lang", "--lang_input", str(pairs), "--lang_name", "only_lang", "--l2_sep", "|"])
    assert (tmp_path / "langs" / "only_lang" / "lang.json").exists()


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


def test_cli_end_to_end_pipeline(tmp_path: Path) -> None:
    data_txt = tmp_path / "pairs.txt"
    lines = [f"ab{i % 4}\tx|y|{i % 4}" for i in range(16)]
    data_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cli(
        [
            "--work_dir",
            str(tmp_path),
            "--make_lang",
            "--lang_input",
            str(data_txt),
            "--lang_name",
            "base_toy",
            "--l2_sep",
            "|",
            "--train",
            "--num_epochs",
            "1",
            "--batch_size",
            "4",
            "--model_class",
            "no_attn",
            "--full_eval",
            "--eval_split",
            "test",
            "--eval_formats",
            "parquet",
            "csv",
            "--embed_size",
            "8",
            "--hidden_size",
            "8",
        ]
    )
    eval_dir = tmp_path / "evals"
    assert list(eval_dir.glob("*.parquet"))
    assert list(eval_dir.glob("*.csv"))

    (tmp_path / "langs" / "base_toy" / "X.npy").unlink()
    (tmp_path / "langs" / "base_toy" / "y.npy").unlink()
    out_csv = tmp_path / "preds.csv"
    cli(
        [
            "--work_dir",
            str(tmp_path),
            "--lang_name",
            "base_toy",
            "--model_class",
            "no_attn",
            "--input",
            "ab0",
            "--input",
            "ab1",
            "--input_file_col",
            "verse",
            "--output_file",
            str(out_csv),
            "--output_file_col",
            "pred",
        ]
    )
    df = pl.read_csv(out_csv)
    assert df.columns == ["verse", "pred"]
    assert df.height == 2

    ext_txt = tmp_path / "ext.txt"
    ext_txt.write_text("\n".join([f"abz{i % 3}\tx|y|z|{i % 3}" for i in range(12)]) + "\n", encoding="utf-8")
    cli(
        [
            "--work_dir",
            str(tmp_path),
            "--make_lang",
            "--lang_input",
            str(ext_txt),
            "--lang_name",
            "ext_toy",
            "--from_lang",
            "base_toy",
            "--l2_sep",
            "|",
            "--finetune",
            "--num_epochs",
            "1",
            "--batch_size",
            "4",
            "--model_class",
            "no_attn",
        ]
    )
    assert len(list((tmp_path / "models" / "S2SNoAttn").iterdir())) >= 2
