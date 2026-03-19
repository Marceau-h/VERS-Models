# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from vers_models.Language import CustomDict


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
