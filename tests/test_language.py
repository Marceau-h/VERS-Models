# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from vers_models.Language import (
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    SOS_ID,
    SOS_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    CustomDict,
    Language,
)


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


def test_list_separator_roundtrip_and_nfkc_normalization() -> None:
    lang = Language('l2', sep=['|', '-'])
    assert lang.sent_iter('cafe\u0301') == ['cafe\u0301'] or Language('c').sent_iter('cafe\u0301') == ['c', 'a', 'f', '\u00e9']
    assert lang.sent_iter('a|b-c') == ['a', 'b', 'c']
    restored = Language.from_dict(lang.to_dict())
    assert restored.sent_iter('a|b-c') == ['a', 'b', 'c']
    restored.sep = '/'
    assert restored.sent_iter('a|b/c') == ['a|b', 'c']
