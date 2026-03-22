# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from pathlib import Path

import numpy as np
import pytest

from vers_models import (
    DEV_PART,
    DEV_TEST_RATIO,
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SOS_ID,
    SOS_TOKEN,
    TEST_PART,
    UNK_ID,
    UNK_TOKEN,
    Language,
    extract_test_data,
    extract_test_data_1_lang,
    read_data,
    read_data_1_lang,
)
from vers_models.Language import CustomDict


def test_special_tokens_and_add_token_safe() -> None:
    assert (SOS_ID, SOS_TOKEN) == (0, "<SOS>")
    assert (EOS_ID, EOS_TOKEN) == (1, "<EOS>")
    assert (PAD_ID, PAD_TOKEN) == (2, "<PAD>")
    assert (UNK_ID, UNK_TOKEN) == (3, "<UNK>")

    lang = Language("test")
    lang.add_token(SOS_TOKEN)
    lang.add_token(PAD_TOKEN)
    assert lang.token2count[SOS_TOKEN] == 1
    assert lang.token2count[PAD_TOKEN] == 1
    assert lang.n_tokens == 4


def test_custom_dict_coercion_and_copy() -> None:
    cd = CustomDict({"1": "a", 2: "b"}, key_type=int, value_type=str)
    assert cd[1] == "a"
    assert cd["2"] == "b"
    assert cd.setdefault("3", 99) == "99"
    copied = cd.copy()
    assert isinstance(copied, CustomDict)
    assert copied.key_type is int
    assert copied.value_type is str
    assert copied["3"] == "99"


def test_list_separator_roundtrip_and_nfkc_normalization(tmp_path: Path) -> None:
    txt_file = tmp_path / "pairs.txt"
    txt_file.write_text("cafe\u0301\ta|b-c\ncaf\u00e9\ta-b|c\n", encoding="utf-8")

    X, y, l1, l2 = Language.read_data_from_txt(txt_file, max_length=20, l1_sep=None, l2_sep=["|", "-"])
    assert X.shape == (2, 6)
    assert y.shape == (2, 5)
    assert np.array_equal(X[0], X[1])

    out_dir = tmp_path / "lang_dir"
    Language.save_data(X, y, l1, l2, out_dir)
    assert isinstance(l1.special_tokens, set)
    assert isinstance(l2.special_ids, set)

    l1_loaded, l2_loaded = Language.load_languages(out_dir)
    assert l2_loaded.sent_iter("a|b-c") == ["a", "b", "c"]
    assert l1_loaded.sent_iter("cafe\u0301") == ["c", "a", "f", "\u00e9"]

    l2_loaded.sep = "/"
    assert l2_loaded.sent_iter("a|b/c") == ["a|b", "c"]


def test_save_and_load_1_lang_and_extract_test_data(tmp_path: Path) -> None:
    json_file = tmp_path / "data.json"
    rows = [{"input": f"ab{i}", "output": f"x|y{i}"} for i in range(12)]
    json_file.write_text(json.dumps(rows), encoding="utf-8")

    X, l1 = Language.read_data_from_json_1_lang(json_file, max_length=10, l_sep=None)
    lang_dir = tmp_path / "lang1"
    Language.save_data_1_lang(X, l1, str(lang_dir), overwrite=False)

    X_train, X_dev, X_test, restored = read_data_1_lang(str(lang_dir))
    assert len(X_train) + len(X_dev) + len(X_test) == 12
    assert isinstance(restored.special_tokens, set)

    exported = extract_test_data_1_lang(str(lang_dir))
    assert exported is not None
    assert len(exported.strip().splitlines()) == len(X_test)

    X2, y2, in_l, out_l = Language.read_data_from_json(json_file, max_length=10, l1_sep=None, l2_sep="|")
    lang_dir_2 = tmp_path / "lang2"
    Language.save_data(X2, y2, in_l, out_l, str(lang_dir_2))
    X_tr, X_dv, X_te, _, _, _, _, _ = read_data(str(lang_dir_2))
    assert len(X_tr) + len(X_dv) + len(X_te) == 12

    out_txt = tmp_path / "test_export.txt"
    assert extract_test_data(str(lang_dir_2), str(out_txt)) is None
    assert len(out_txt.read_text(encoding="utf-8").strip().splitlines()) == len(X_te)


def test_split_ratio_and_invalid_inputs(tmp_path: Path) -> None:
    assert pytest.approx(TEST_PART / (DEV_PART + TEST_PART)) == DEV_TEST_RATIO

    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_text("only_one_col\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 2 fields"):
        Language.read_data_from_txt(bad_txt)

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid pairs"):
        Language.read_data_from_json(empty_json)
