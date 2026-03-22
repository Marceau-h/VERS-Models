# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import logging
from collections.abc import Collection, Iterable
from io import StringIO
from pathlib import Path
from re import Pattern, compile, escape
from typing import Any
from unicodedata import normalize

import numpy as np
import torch
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TRAIN_DEV_TEST_SPLIT = (0.7, 0.15, 0.15)
SHUFFLE = True

SOS_ID = 0
SOS_TOKEN = "<SOS>"
EOS_ID = 1
EOS_TOKEN = "<EOS>"
PAD_ID = 2
PAD_TOKEN = "<PAD>"
UNK_ID = 3
UNK_TOKEN = "<UNK>"

assert 0.999 < sum(TRAIN_DEV_TEST_SPLIT) < 1.001, (
    f"TRAIN_DEV_TEST_SPLIT must sum to 1, got {sum(TRAIN_DEV_TEST_SPLIT)}"
)
TRAIN_PART = TRAIN_DEV_TEST_SPLIT[0]
DEV_PART = TRAIN_DEV_TEST_SPLIT[1]
TEST_PART = TRAIN_DEV_TEST_SPLIT[2]
DEV_TEST_RATIO = TEST_PART / (DEV_PART + TEST_PART)


class CustomDict(dict[Any, Any]):
    """Dictionary that coerces keys and values to declared types."""

    def __init__(self, *args: Any, key_type: type, value_type: type, **kwargs: Any):
        self.key_type = key_type
        self.value_type = value_type
        super().__init__()
        if args or kwargs:
            self.update(*args, **kwargs)

    def _coerce_key(self, key: Any) -> Any:
        if isinstance(key, self.key_type):
            return key
        try:
            return self.key_type(key)
        except Exception as e:
            raise TypeError(f"Key must be of type {self.key_type}, got {type(key)}") from e

    def _coerce_value(self, value: Any) -> Any:
        if isinstance(value, self.value_type):
            return value
        try:
            return self.value_type(value)
        except Exception as e:
            raise TypeError(f"Value must be of type {self.value_type}, got {type(value)}") from e

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(self._coerce_key(key))

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(self._coerce_key(key), self._coerce_value(value))

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(self._coerce_key(key))

    def __contains__(self, key: object) -> bool:
        try:
            coerced = self._coerce_key(key)
        except TypeError:
            return False
        return super().__contains__(coerced)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            coerced = self._coerce_key(key)
        except TypeError:
            return default
        return super().get(coerced, default)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        coerced_key = self._coerce_key(key)
        if coerced_key in self:
            return super().__getitem__(coerced_key)
        coerced_val = self._coerce_value(default)
        super().__setitem__(coerced_key, coerced_val)
        return coerced_val

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(f"update expected at most 1 arguments, got {len(args)}")
        if args:
            other = args[0]
            items = other.items() if hasattr(other, "items") else other
            for k, v in items:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v

    def copy(self) -> "CustomDict":
        return CustomDict(self, key_type=self.key_type, value_type=self.value_type)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}<{self.key_type.__name__}, {self.value_type.__name__}>({super().__repr__()})"


class Language:
    """Vocabulary, tokenization, and sequence encoding utilities for a language."""

    SOS_ID = SOS_ID
    SOS_TOKEN = SOS_TOKEN
    EOS_ID = EOS_ID
    EOS_TOKEN = EOS_TOKEN
    PAD_ID = PAD_ID
    PAD_TOKEN = PAD_TOKEN
    UNK_ID = UNK_ID
    UNK_TOKEN = UNK_TOKEN

    def __init__(self, name: str, sep: str | list[str] | None = None) -> None:
        self.name: str = name
        self.token2index: CustomDict = CustomDict(
            {
                self.SOS_TOKEN: self.SOS_ID,
                self.EOS_TOKEN: self.EOS_ID,
                self.PAD_TOKEN: self.PAD_ID,
                self.UNK_TOKEN: self.UNK_ID,
            },
            key_type=str,
            value_type=int,
        )
        self.token2count: CustomDict = CustomDict(
            {
                self.SOS_TOKEN: 0,
                self.EOS_TOKEN: 0,
                self.PAD_TOKEN: 0,
                self.UNK_TOKEN: 0,
            },
            key_type=str,
            value_type=int,
        )
        self.index2token: CustomDict = CustomDict(
            {
                self.SOS_ID: self.SOS_TOKEN,
                self.EOS_ID: self.EOS_TOKEN,
                self.PAD_ID: self.PAD_TOKEN,
                self.UNK_ID: self.UNK_TOKEN,
            },
            key_type=int,
            value_type=str,
        )

        self._special_tokens: set[str] = {
            self.SOS_TOKEN,
            self.EOS_TOKEN,
            self.PAD_TOKEN,
            self.UNK_TOKEN,
        }
        self._special_ids: set[int] = {
            self.SOS_ID,
            self.EOS_ID,
            self.PAD_ID,
            self.UNK_ID,
        }

        self.n_tokens: int = 4
        self.max_length: int = 0
        self._sep: str | list[str] | None = None
        self.re_sep: str | None = None
        self.re_sep_compiled: Pattern[str] | None = None
        self.sep = sep

    @property
    def sep(self) -> str | list[str] | None:
        return self._sep

    @sep.setter
    def sep(self, value: str | list[str] | None) -> None:
        if value is None or isinstance(value, str):
            self._sep = value
            self.re_sep = None
            self.re_sep_compiled = None
        elif isinstance(value, list):
            if not value or not all(isinstance(s, str) and s for s in value):
                raise ValueError("sep list must be a non-empty list of non-empty strings")
            self._sep = list(value)
            self.re_sep = "|".join(f"(?:{escape(s)})" for s in self._sep)
            self.re_sep_compiled = compile(self.re_sep)
        else:
            raise ValueError("sep must be None, a string, or a list of strings")

    @property
    def special_tokens(self) -> set[str]:
        return self._special_tokens

    @property
    def special_ids(self) -> set[int]:
        return self._special_ids

    def itoken(self, index: int) -> str:
        return self.index2token.get(index, self.UNK_TOKEN)

    def tindex(self, token: str) -> int:
        return self.token2index.get(token, self.UNK_ID)

    @staticmethod
    def normalize(s: str) -> str:
        """Normalize to NFKC so composed and decomposed forms share the same codepoints."""
        return normalize("NFKC", s)

    def sent_iter(self, sentence: str) -> list[str]:
        normalized = self.normalize(sentence)
        if self._sep is None:
            return list(normalized)
        if isinstance(self._sep, str):
            return normalized.split(self._sep)
        if isinstance(self._sep, list):
            if self.re_sep_compiled is None:
                if self.re_sep is None:
                    self.re_sep = "|".join(f"(?:{escape(s)})" for s in self._sep)
                self.re_sep_compiled = compile(self.re_sep)
            return self.re_sep_compiled.split(normalized)
        raise ValueError("sep must be None, a string, or a list of strings")

    def sent_uniter(self, sentence: Collection[str]) -> str:
        if self._sep is None:
            return "".join(sentence)
        if isinstance(self._sep, str):
            return self._sep.join(sentence)
        if isinstance(self._sep, list):
            return self._sep[0].join(sentence)
        raise ValueError("sep must be None, a string, or a list of strings")

    def sent_len(self, sentence: str) -> int:
        return len(self.sent_iter(sentence))

    def add_sentence(self, sentence: str) -> None:
        tokens = self.sent_iter(sentence)
        for token in tokens:
            self.add_token(token)
        self.max_length = max(self.max_length, len(tokens))

    def add_token(self, token: str) -> None:
        if token not in self.token2index:
            self.token2index[token] = self.n_tokens
            self.token2count[token] = 1
            self.index2token[self.n_tokens] = token
            self.n_tokens += 1
        else:
            self.token2count[token] = self.token2count.get(token, 0) + 1

    def add_tokens(self, tokens: Iterable[str]) -> None:
        for token in tokens:
            self.add_token(token)

    def encode_sentence(self, sentence: str, max_length: int | None = None) -> list[int]:
        """Encode a sentence as [SOS_ID, ..., EOS_ID] without trailing padding."""
        tokens = self.sent_iter(sentence)
        if max_length is not None:
            tokens = tokens[:max_length]
        return [self.SOS_ID] + [self.tindex(token) for token in tokens] + [self.EOS_ID]

    def indices_from_sentence(self, sentence: str, truncate: bool = False) -> list[int]:
        """Encode a sentence with SOS, EOS, and right-padding up to max_length."""
        tokens = self.sent_iter(sentence)
        if truncate and self.max_length > 0:
            tokens = tokens[: self.max_length]
        pad_count = max(0, self.max_length - len(tokens))
        return (
            [self.SOS_ID]
            + [self.tindex(token) for token in tokens]
            + [self.EOS_ID]
            + [self.PAD_ID] * pad_count
        )

    def sentence_from_indices(self, indices: Iterable[int]) -> str:
        """Decode a sequence of token IDs into a string, omitting SOS/EOS/PAD."""
        skip = {self.SOS_ID, self.EOS_ID, self.PAD_ID}
        return self.sent_uniter([self.itoken(int(index)) for index in indices if int(index) not in skip])

    def index2token_sent(self, indices_batch: np.ndarray | torch.Tensor | list[list[int]]) -> list[list[str]]:
        """Convert a batch of index sequences to token lists, removing PAD tokens."""
        if isinstance(indices_batch, torch.Tensor):
            indices = indices_batch.detach().cpu().numpy()
        elif isinstance(indices_batch, np.ndarray):
            indices = indices_batch
        else:
            indices = np.asarray(indices_batch)

        if indices.ndim == 1:
            indices = indices[np.newaxis, :]

        return [
            [self.itoken(int(idx)) for idx in row if int(idx) != self.PAD_ID]
            for row in indices
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize Language state without mutating self."""
        return {
            "name": self.name,
            "token2index": dict(self.token2index),
            "token2count": dict(self.token2count),
            "index2token": {str(k): v for k, v in self.index2token.items()},
            "special_tokens": sorted(self._special_tokens),
            "special_ids": sorted(self._special_ids),
            "n_tokens": self.n_tokens,
            "max_length": self.max_length,
            "sep": list(self._sep) if isinstance(self._sep, list) else self._sep,
            "re_sep": self.re_sep,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Language":
        lang = cls(data.get("name", "1"))
        lang.restore_lang(data)
        return lang

    def reintify_lang(self) -> None:
        self.token2index = CustomDict(
            {k: int(v) for k, v in self.token2index.items()},
            key_type=str,
            value_type=int,
        )
        self.index2token = CustomDict(
            {int(k): v for k, v in self.index2token.items()},
            key_type=int,
            value_type=str,
        )

    def restore_lang(self, lang: dict[str, Any]) -> None:
        self.name = str(lang.get("name", self.name))
        self.token2index = CustomDict(
            {str(k): int(v) for k, v in lang["token2index"].items()},
            key_type=str,
            value_type=int,
        )
        self.index2token = CustomDict(
            {int(k): str(v) for k, v in lang["index2token"].items()},
            key_type=int,
            value_type=str,
        )
        self.token2count = CustomDict(
            {str(k): int(v) for k, v in lang.get("token2count", {}).items()},
            key_type=str,
            value_type=int,
        )

        raw_special_tokens = lang.get("special_tokens", lang.get("_special_tokens", []))
        raw_special_ids = lang.get("special_ids", lang.get("_special_ids", []))
        self._special_tokens = set(raw_special_tokens) if raw_special_tokens else {
            self.SOS_TOKEN,
            self.EOS_TOKEN,
            self.PAD_TOKEN,
            self.UNK_TOKEN,
        }
        self._special_ids = {int(i) for i in raw_special_ids} if raw_special_ids else {
            self.SOS_ID,
            self.EOS_ID,
            self.PAD_ID,
            self.UNK_ID,
        }
        for tok in self._special_tokens:
            self.token2count.setdefault(tok, 0)

        self.n_tokens = int(lang.get("n_tokens", len(self.token2index)))
        self.max_length = int(lang.get("max_length", 0))

        sep_val = lang.get("sep", lang.get("_sep"))
        self.sep = sep_val
        if isinstance(self._sep, list) and self.re_sep_compiled is None and lang.get("re_sep"):
            self.re_sep = lang["re_sep"]
            self.re_sep_compiled = compile(self.re_sep)

    @staticmethod
    def _init_languages_pair(
        cls_ref: type["Language"],
        l1_sep: str | list[str] | None,
        l2_sep: str | list[str] | None,
        from_lang: str | Path | None,
        extra_vocab: Iterable[Iterable[str]] | None,
    ) -> tuple["Language", "Language"]:
        if from_lang is None:
            l1 = cls_ref("1", sep=l1_sep)
            l2 = cls_ref("2", sep=l2_sep)
        else:
            from_path = Path(from_lang)
            if not from_path.exists():
                raise FileNotFoundError(f"from_lang path {from_path} does not exist")
            with from_path.open("r", encoding="utf-8") as f:
                lang = json.load(f)
            l1 = cls_ref.from_dict(lang["1"])
            l2 = cls_ref.from_dict(lang["2"])
            if l1_sep is not None:
                l1.sep = l1_sep
            if l2_sep is not None:
                l2.sep = l2_sep

        if extra_vocab is not None:
            extra_l1, extra_l2 = tuple(extra_vocab)
            l1.add_tokens(extra_l1)
            l2.add_tokens(extra_l2)

        return l1, l2

    @classmethod
    def read_data_from_txt(
        cls,
        data_path: str | Path,
        max_length: int = 75,
        l1_sep: str | list[str] | None = None,
        l2_sep: str | list[str] | None = " | ",
        pairs_sep: str = "\t",
        instance_sep: str = "\n",
        from_lang: str | Path | None = None,
        extra_vocab: Iterable[Iterable[str]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, "Language", "Language"]:
        """Read parallel text pairs from a delimited text file and encode into arrays."""
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path {data_path} does not exist")

        with data_path.open("r", encoding="utf-8") as f:
            iterable = f if instance_sep == "\n" else f.read().split(instance_sep)
            raw_pairs = []
            for idx, elem in enumerate(iterable, start=1):
                stripped = cls.normalize(elem.strip())
                if not stripped:
                    continue
                parts = stripped.split(pairs_sep)
                if len(parts) != 2:
                    raise ValueError(
                        f"Expected 2 fields separated by {pairs_sep!r} at record {idx} in {data_path}, "
                        f"got {len(parts)}"
                    )
                raw_pairs.append((parts[0].strip(), parts[1].strip()))

        l1, l2 = cls._init_languages_pair(cls, l1_sep, l2_sep, from_lang, extra_vocab)

        pairs = [
            (p0, p1)
            for p0, p1 in raw_pairs
            if 0 < l1.sent_len(p0) <= max_length and 0 < l2.sent_len(p1) <= max_length
        ]
        if not pairs:
            raise ValueError(f"No valid pairs found in {data_path} with max_length={max_length}")

        for p0, p1 in pairs:
            l1.add_sentence(p0)
            l2.add_sentence(p1)

        X = np.array([l1.indices_from_sentence(p0) for p0, _ in pairs], dtype=np.int64)
        y = np.array([l2.indices_from_sentence(p1) for _, p1 in pairs], dtype=np.int64)

        logger.info("Loaded %d pairs from %s (X=%s, y=%s)", len(pairs), data_path, X.shape, y.shape)
        return X, y, l1, l2

    @classmethod
    def read_data_from_json(
        cls,
        data_path: str | Path,
        max_length: int = 1000,
        l1_sep: str | list[str] | None = None,
        l2_sep: str | list[str] | None = None,
        from_lang: str | Path | None = None,
        extra_vocab: Iterable[Collection[str]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, "Language", "Language"]:
        """Read parallel text pairs from a JSON dict or list of {input, output} objects."""
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path {data_path} does not exist")

        with data_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)

        l1, l2 = cls._init_languages_pair(cls, l1_sep, l2_sep, from_lang, extra_vocab)

        if isinstance(raw_data, dict):
            candidates = [(cls.normalize(e.strip()), cls.normalize(k.strip())) for k, v in raw_data.items() for e in v]
        elif isinstance(raw_data, list):
            candidates = [
                (cls.normalize(e["input"].strip()), cls.normalize(e["output"].strip()))
                for e in raw_data
            ]
        else:
            raise ValueError(f"JSON data must be a dict or a list of dicts, got {type(raw_data).__name__}")

        pairs = [
            (e1, e2)
            for e1, e2 in candidates
            if e1 and e2 and 0 < l1.sent_len(e1) <= max_length and 0 < l2.sent_len(e2) <= max_length
        ]
        if not pairs:
            raise ValueError(f"No valid pairs found in {data_path} with max_length={max_length}")

        for p0, p1 in pairs:
            l1.add_sentence(p0)
            l2.add_sentence(p1)

        X = np.array([l1.indices_from_sentence(p0) for p0, _ in pairs], dtype=np.int64)
        y = np.array([l2.indices_from_sentence(p1) for _, p1 in pairs], dtype=np.int64)

        logger.info("Loaded %d JSON pairs from %s (X=%s, y=%s)", len(pairs), data_path, X.shape, y.shape)
        return X, y, l1, l2

    @classmethod
    def read_data_from_json_1_lang(
        cls,
        data_path: str | Path,
        max_length: int = 1000,
        l_sep: str | list[str] | None = None,
        which_lang: int | None = None,
        from_lang: str | Path | None = None,
        extra_vocab: Collection[str] | None = None,
    ) -> tuple[np.ndarray, "Language"]:
        """Read single-language sequences from JSON for autoencoder training."""
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data path {data_path} does not exist")

        with data_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)

        if from_lang is None:
            lang = cls("1", sep=l_sep)
        else:
            from_path = Path(from_lang)
            if not from_path.exists():
                raise FileNotFoundError(f"from_lang path {from_path} does not exist")
            with from_path.open("r", encoding="utf-8") as f:
                saved = json.load(f)
            lang = cls.from_dict(saved["1"])
            if l_sep is not None:
                lang.sep = l_sep

        if extra_vocab is not None:
            lang.add_tokens(extra_vocab)

        if which_lang is not None and which_lang not in {1, 2}:
            raise ValueError("which_lang must be 1, 2, or None")

        use_second = which_lang == 2
        if isinstance(raw_data, dict):
            candidates = [
                cls.normalize((k if use_second else e).strip())
                for k, v in raw_data.items()
                for e in v
            ]
        elif isinstance(raw_data, list):
            key = "output" if use_second else "input"
            candidates = [cls.normalize(e[key].strip()) for e in raw_data]
        else:
            raise ValueError(f"JSON data must be a dict or a list of dicts, got {type(raw_data).__name__}")

        single = [s for s in candidates if s and 0 < lang.sent_len(s) <= max_length]
        if not single:
            raise ValueError(f"No valid sequences found in {data_path} with max_length={max_length}")

        for sentence in single:
            lang.add_sentence(sentence)

        X = np.array([lang.indices_from_sentence(sentence) for sentence in single], dtype=np.int64)
        logger.info("Loaded %d single-language sequences from %s (X=%s)", len(single), data_path, X.shape)
        return X, lang

    @classmethod
    def load_languages(cls, lang_path: str | Path) -> tuple["Language", "Language"]:
        """Load only the input and output Language objects from lang.json."""
        path = Path(lang_path)
        lang_file = path / "lang.json" if path.is_dir() else path
        if not lang_file.exists():
            raise FileNotFoundError(f"Language path {lang_file} does not exist")

        with lang_file.open("r", encoding="utf-8") as f:
            lang = json.load(f)

        return cls.from_dict(lang["1"]), cls.from_dict(lang["2"])

    @classmethod
    def load_language_1_lang(cls, lang_path: str | Path) -> "Language":
        """Load only the single Language object from lang.json."""
        path = Path(lang_path)
        lang_file = path / "lang.json" if path.is_dir() else path
        if not lang_file.exists():
            raise FileNotFoundError(f"Language path {lang_file} does not exist")

        with lang_file.open("r", encoding="utf-8") as f:
            lang = json.load(f)

        return cls.from_dict(lang["1"])

    @classmethod
    def load_data(
        cls,
        X_path: str | Path,
        y_path: str | Path,
        lang_path: str | Path,
    ) -> tuple[np.ndarray, np.ndarray, "Language", "Language"]:
        x_p = Path(X_path)
        y_p = Path(y_path)
        l_p = Path(lang_path)

        if not x_p.exists():
            raise FileNotFoundError(f"X path {x_p} does not exist")
        if not y_p.exists():
            raise FileNotFoundError(f"y path {y_p} does not exist")

        X, y = np.load(x_p), np.load(y_p)
        l1, l2 = cls.load_languages(l_p)
        return X, y, l1, l2

    @classmethod
    def load_data_1_lang(
        cls,
        X_path: str | Path,
        lang_path: str | Path,
    ) -> tuple[np.ndarray, "Language"]:
        x_p = Path(X_path)
        l_p = Path(lang_path)

        if not x_p.exists():
            raise FileNotFoundError(f"X path {x_p} does not exist")

        X = np.load(x_p)
        l1 = cls.load_language_1_lang(l_p)
        return X, l1

    @staticmethod
    def clear_pattern_field_only(obj: object) -> None:
        if isinstance(obj, Pattern):
            return
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    @classmethod
    def save_data(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        l1: "Language",
        l2: "Language",
        lang_path: str | Path,
        overwrite: bool = False,
    ) -> None:
        target = Path(lang_path)
        try:
            target.mkdir(parents=True, exist_ok=overwrite)
        except FileExistsError as e:
            if not overwrite:
                raise FileExistsError(
                    f"Directory {target} already exists; provide a different path or set overwrite=True"
                ) from e

        np.save(target / "X.npy", X)
        np.save(target / "y.npy", y)
        with (target / "lang.json").open("w", encoding="utf-8") as f:
            json.dump({"1": l1.to_dict(), "2": l2.to_dict()}, f, ensure_ascii=False, indent=4)

    @classmethod
    def save_data_1_lang(
        cls,
        X: np.ndarray,
        l1: "Language",
        lang_path: str | Path,
        overwrite: bool = False,
    ) -> None:
        target = Path(lang_path)
        try:
            target.mkdir(parents=True, exist_ok=overwrite)
        except FileExistsError as e:
            if not overwrite:
                raise FileExistsError(
                    f"Directory {target} already exists; provide a different path or set overwrite=True"
                ) from e

        np.save(target / "X.npy", X)
        with (target / "lang.json").open("w", encoding="utf-8") as f:
            json.dump({"1": l1.to_dict()}, f, ensure_ascii=False, indent=4)


def read_data(
    lang_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Language, Language]:
    """Load parallel dataset and deterministically split into train/dev/test."""
    assert 0.999 < sum(TRAIN_DEV_TEST_SPLIT) < 1.001, (
        f"TRAIN_DEV_TEST_SPLIT must sum to 1, got {sum(TRAIN_DEV_TEST_SPLIT)}"
    )

    path = Path(lang_path)
    if not path.exists():
        raise FileNotFoundError(f"Language path {path} does not exist")

    X, y, lang_input, lang_output = Language.load_data(path / "X.npy", path / "y.npy", path / "lang.json")
    X_train, X_dev_test, y_train, y_dev_test = train_test_split(
        X,
        y,
        test_size=1 - TRAIN_PART,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE,
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_dev_test,
        y_dev_test,
        test_size=DEV_TEST_RATIO,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE,
    )

    return X_train, X_dev, X_test, y_train, y_dev, y_test, lang_input, lang_output


def read_data_1_lang(
    lang_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Language]:
    """Load single-language dataset and deterministically split into train/dev/test."""
    path = Path(lang_path)
    if not path.exists():
        raise FileNotFoundError(f"Language path {path} does not exist")

    X, lang_input = Language.load_data_1_lang(path / "X.npy", path / "lang.json")
    X_train, X_dev_test = train_test_split(
        X,
        test_size=1 - TRAIN_PART,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE,
    )
    X_dev, X_test = train_test_split(
        X_dev_test,
        test_size=DEV_TEST_RATIO,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE,
    )

    return X_train, X_dev, X_test, lang_input


def extract_test_data(
    lang_path: str | Path = ".",
    test_save_path: str | Path | None = None,
) -> str | None:
    """Export the test split of a parallel language directory to a tab-separated file or string."""
    _, _, X_test, _, _, y_test, lang_input, lang_output = read_data(lang_path)

    if test_save_path is not None:
        save_path = Path(test_save_path)
        with save_path.open(mode="w", encoding="utf-8") as out_file:
            for i in range(len(X_test)):
                out_file.write(
                    f"{lang_input.sentence_from_indices(X_test[i])}\t"
                    f"{lang_output.sentence_from_indices(y_test[i])}\n"
                )
        return None

    out_buf = StringIO()
    for i in range(len(X_test)):
        out_buf.write(
            f"{lang_input.sentence_from_indices(X_test[i])}\t"
            f"{lang_output.sentence_from_indices(y_test[i])}\n"
        )
    return out_buf.getvalue()


def extract_test_data_1_lang(
    lang_path: str | Path = ".",
    test_save_path: str | Path | None = None,
) -> str | None:
    """Export the test split of a single-language directory to a text file or string."""
    _, _, X_test, lang_input = read_data_1_lang(lang_path)

    if test_save_path is not None:
        save_path = Path(test_save_path)
        with save_path.open(mode="w", encoding="utf-8") as out_file:
            for i in range(len(X_test)):
                out_file.write(f"{lang_input.sentence_from_indices(X_test[i])}\n")
        return None

    out_buf = StringIO()
    for i in range(len(X_test)):
        out_buf.write(f"{lang_input.sentence_from_indices(X_test[i])}\n")
    return out_buf.getvalue()
