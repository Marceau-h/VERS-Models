# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
from collections.abc import Collection, MutableMapping
from io import StringIO
from pathlib import Path
from re import Pattern, compile, escape
from typing import Any, Tuple, Optional, List, Union, Iterable, Set
from unicodedata import normalize

import numpy as np
import torch
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TRAIN_DEV_TEST_SPLIT = (.7, .15, .15)
SHUFFLE = True

SOS_ID = 0
SOS_TOKEN = 'SOS'
EOS_ID = 1
EOS_TOKEN = 'EOS'
PAD_ID = 2
PAD_TOKEN = 'PAD'
UNK_ID = 3
UNK_TOKEN = 'UNK'

assert .999 < sum(TRAIN_DEV_TEST_SPLIT) < 1.001, f"TRAIN_DEV_TEST_SPLIT must sum to 1, got {sum(TRAIN_DEV_TEST_SPLIT)}"
TRAIN_PART = TRAIN_DEV_TEST_SPLIT[0]
DEV_PART = TRAIN_DEV_TEST_SPLIT[1]
TEST_PART = TRAIN_DEV_TEST_SPLIT[2]
DEV_TEST_RATIO = DEV_PART / (DEV_PART + TEST_PART)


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
    SOS_ID = SOS_ID
    SOS_TOKEN = SOS_TOKEN
    EOS_ID = EOS_ID
    EOS_TOKEN = EOS_TOKEN
    PAD_ID = PAD_ID
    PAD_TOKEN = PAD_TOKEN
    UNK_ID = UNK_ID
    UNK_TOKEN = UNK_TOKEN

    def __init__(self, name: str, sep: Optional[Union[str, List[str]]] = None) -> None:
        self.name: str = name
        self.token2index: CustomDict[str, int] = CustomDict(
            {
                self.SOS_TOKEN: self.SOS_ID,
                self.EOS_TOKEN: self.EOS_ID,
                self.PAD_TOKEN: self.PAD_ID,
                self.UNK_TOKEN: self.UNK_ID
            },
            key_type=str,
            value_type=int
        )
        self.token2count: CustomDict[str, int] = CustomDict(
            {},
            key_type=str,
            value_type=int
        )
        self.index2token: CustomDict[int, str] = CustomDict(
            {
                self.SOS_ID: self.SOS_TOKEN,
                self.EOS_ID: self.EOS_TOKEN,
                self.PAD_ID: self.PAD_TOKEN,
                self.UNK_ID: self.UNK_TOKEN
            },
            key_type=int,
            value_type=str
        )

        self._special_tokens = { # Mangled as it shouldn't be edited
            self.SOS_TOKEN,
            self.EOS_TOKEN,
            self.PAD_TOKEN,
            self.UNK_TOKEN
        }

        self._special_ids = { # Mangled as it shouldn't be edited
            self.SOS_ID,
            self.EOS_ID,
            self.PAD_ID,
            self.UNK_ID
        }

        self.n_tokens: int = 4
        self.max_length: int = 0
        self.sep: Optional[Union[str, List[str]]] = sep
        self.re_sep: Optional[str] = None
        self.re_sep_compiled: Optional[Pattern] = None
    @property
    def special_tokens(self) -> Set[str]:
        return self._special_tokens
    @property
    def special_ids(self) -> Set[int]:
        return self._special_ids
    def itoken(self, index: int) -> str:
        """Function to get the token from the index"""
        return self.index2token.get(index, self.UNK_TOKEN)
    def tindex(self, token: str) -> int:
        """Function to get the index from the token"""
        return self.token2index.get(token, self.UNK_ID)
    @staticmethod
    def normalize(s: str) -> str:
        """Normalize a string to NFKC form."""
        return normalize('NFKC', s)
    def sent_iter(self, sentence: str) -> Collection[str]:
        """Function to iterate over the tokens of a sentence"""
        if self.sep is None:
            return sentence

        if self.re_sep is None:
            if self.re_sep is not None:
                self.re_sep_compiled = compile(self.re_sep)
                return self.re_sep_compiled.split(sentence)
            elif isinstance(self.sep, list):
                self.re_sep = '|'.join(f"(?:{escape(s)})" for s in self.sep)
                self.re_sep_compiled = compile(self.re_sep)
                return self.re_sep_compiled.split(sentence)
            elif isinstance(self.sep, str):
                return sentence.split(self.sep)
            else:
                raise ValueError("sep must be a string or a list of strings")
        elif isinstance(self.re_sep_compiled, Pattern):
            return self.re_sep_compiled.split(sentence)
        else:
            raise ValueError("re_sep must be a Pattern object (if defined)")
    def sent_uniter(self, sentence: Collection[str]) -> str:
        """Function to unite the tokens of a sentence"""
        if self.sep is None:
            return "".join(sentence)

        if isinstance(self.sep, str):
            return self.sep.join(sentence)

        if isinstance(self.sep, list):
            return self.sep[0].join(sentence)

        raise ValueError(
            "sep must be a string or a list of strings, "
            "can't concatenate back the sentence with the given sep"
            )
    def sent_len(self, sentence: str) -> int:
        """Function to get the length of a sentence"""
        return len(self.sent_iter(sentence))
    def add_sentence(self, sentence: str) -> None:
        """Function to add a sentence to the language"""
        sentence = self.normalize(sentence)
        iterator_ = self.sent_iter(sentence)

        for token in iterator_:
            self.add_token(token)

        self.max_length = max(self.max_length, len(iterator_))
    def add_token(self, token: str) -> None:
        """Function to add a token to the language (if it is not already in it)"""
        if token not in self.token2index:
            self.token2index[token] = self.n_tokens
            self.token2count[token] = 1
            self.index2token[self.n_tokens] = token
            self.n_tokens += 1
        else:
            self.token2count[token] += 1
    def add_tokens(self, tokens: Iterable[str]) -> None:
        """Takes a list of tokens and adds the ones that were not in the language"""
        _ = [
            self.add_token(token)
            for token in tokens
        ]
    def indices_from_sentence(self, sentence: str) -> List[int]:
        """Function to get the indices from a sentence"""
        return (
                [self.SOS_ID]
                + [self.tindex(token) for token in self.sent_iter(sentence)]
                + [self.EOS_ID]
                + [self.PAD_ID] * (self.max_length - self.sent_len(sentence))
        )
    def sentence_from_indices(self, indices: List[int]) -> str:
        """Function to get the sentence from the indices"""
        return self.sent_uniter(
            [self.itoken(index)
             for index in indices
             if index not in [self.SOS_ID, self.EOS_ID, self.PAD_ID]]
        )
    def index2token_sent(self, indices_batch) -> List[List[str]]:
        """Convert a batch of index sequences to token lists, removing special tokens."""
        if isinstance(indices_batch, torch.Tensor):
            indices = indices_batch.cpu().numpy()
        else:
            indices = indices_batch
        if isinstance(indices, np.ndarray) and indices.ndim == 1:
            indices = indices[np.newaxis, :]

        temp = [
            [
                self.itoken(idx)
                for idx in row
                if idx not in {self.PAD_ID}
            ]
            for row in indices
        ]


        return temp
    @classmethod
    def read_data_from_txt(
            cls,
            data_path: Union[str, Path],
            max_length=75,
            l1_sep: Optional[str] = None,
            l2_sep: Optional[str] = " | ",
            pairs_sep: str = "\t",
            instance_sep: str = "\n",
            from_lang: Optional[Path] = None,
            extra_vocab: Optional[Iterable[Iterable[str]]] = None,
    ) -> Tuple[np.array, np.array, "Language", "Language"]:
        """Function to read data from a txt file"""
        if isinstance(data_path, str):
            data_path = Path(data_path)
        elif not isinstance(data_path, Path):
            raise ValueError("data_path must be a string or a Path object")

        assert data_path.exists(), f"Data path {data_path} does not exist"

        with data_path.open("r") as f:
            iterable = f if instance_sep == "\n" else f.read().split(instance_sep)
            pairs = [cls.normalize(elem.strip()).split(pairs_sep) for elem in iterable if elem.strip()]

        pairs = [
            (
                p0, p1
            )
            for p0, p1 in pairs
            if 0 < len(p0) <= max_length
               and 0 < len(p1) <= max_length
        ]

        if from_lang is None:
            l1 = cls('1', sep=l1_sep)
            l2 = cls('2', sep=l2_sep)
        else:
            with open(from_lang, 'r') as f:
                lang = json.load(f)

            l1 = cls('1')
            l2 = cls('2')

            l1.restore_lang(lang['1'])
            l2.restore_lang(lang['2'])

            l1.sep = l1_sep
            l2.sep = l2_sep

        if extra_vocab is not None:
            l1.add_tokens(extra_vocab[0])
            l2.add_tokens(extra_vocab[1])

        for pair in pairs:
            l1.add_sentence(pair[0])
            l2.add_sentence(pair[1])

        X, y = zip(
            *[
                (
                    [cls.SOS_ID] +
                    [
                        l1.token2index[token] for token in l1.sent_iter(pair0)
                    ] + [cls.EOS_ID] + [cls.PAD_ID] * (l1.max_length - l1.sent_len(pair0)),
                    [cls.SOS_ID] +
                    [
                        l2.token2index[token] for token in l2.sent_iter(pair1)
                    ] + [cls.EOS_ID] + [cls.PAD_ID] * (l2.max_length - l2.sent_len(pair1))
                )
                for pair0, pair1 in pairs
            ]
        )

        print(len(X), len(y))
        print(X[0], y[0])
        print(len(X[0]), len(y[0]))

        X = np.array(X)
        y = np.array(y)
        return X, y, l1, l2
    @classmethod
    def read_data_from_json(
            cls,
            data_path: Union[str, Path],
            max_length=1000,
            l1_sep=None,
            l2_sep=None,
            from_lang: Optional[Path] = None,
            extra_vocab: Optional[Iterable[Collection[str]]] = None,
    ) -> Tuple[np.array, np.array, "Language", "Language"]:
        """Function to read data from a json file"""
        if isinstance(data_path, str):
            data_path = Path(data_path)
        elif not isinstance(data_path, Path):
            raise ValueError("data_path must be a string or a Path object")

        assert data_path.exists(), f"Data path {data_path} does not exist"

        with data_path.open("r") as f:
            pairs = json.load(f)

        if from_lang is None:
            l1 = cls('1', sep=l1_sep)
            l2 = cls('2', sep=l2_sep)
        else:
            with open(from_lang, 'r') as f:
                lang = json.load(f)

            l1 = cls('1')
            l2 = cls('2')

            l1.restore_lang(lang['1'])
            l2.restore_lang(lang['2'])

            l1.sep = l1_sep
            l2.sep = l2_sep

        if extra_vocab is not None:
            for token in extra_vocab[0]:
                l1.add_token(token)

            for token in extra_vocab[1]:
                l2.add_token(token)

        if isinstance(pairs, dict):
            pairs = [
                (
                    e.strip(), k.strip()
                )
                for k, v in pairs.items()
                for e in v
                if 0 < l2.sent_len(k) <= max_length
                and 0 < l1.sent_len(e) <= max_length
            ]
        elif isinstance(pairs, list):
            pairs = [
                (
                    e["input"].strip(), e["output"].strip()
                )
                for e in pairs
                if 0 < l1.sent_len(e["input"]) <= max_length
                and 0 < l2.sent_len(e["output"]) <= max_length
            ]

        pairs = [
            (
                e_1, e_2
            )
            for e_1, e_2 in pairs
            if e_1 and e_2
        ]

        lens = [l1.sent_len(pair[0]) for pair in pairs]
        print(len(lens), min(lens), max(lens), sum(lens) / len(lens))
        lens2 = [l2.sent_len(pair[1]) for pair in pairs]
        print(len(lens2), min(lens2), max(lens2), sum(lens2) / len(lens2))

        for pair in pairs:
            l1.add_sentence(pair[0])
            l2.add_sentence(pair[1])

        print("L1", l1.token2index)
        print("L2", l2.token2index)

        X, y = zip(
            *[
                (
                    [cls.SOS_ID] +
                    [
                        l1.token2index[token] for token in l1.sent_iter(pair0)
                    ] + [cls.EOS_ID] + [cls.PAD_ID] * (l1.max_length - l1.sent_len(pair0)),
                    [cls.SOS_ID] +
                    [
                        l2.token2index[token] for token in l2.sent_iter(pair1)
                    ] + [cls.EOS_ID] + [cls.PAD_ID] * (l2.max_length - l2.sent_len(pair1))
                )
                for pair0, pair1 in pairs
            ]
        )

        print(len(X), len(y))
        print(X[0], y[0])
        print(len(X[0]), len(y[0]))

        X = np.array(X)
        y = np.array(y)
        return X, y, l1, l2
    @classmethod
    def read_data_from_json_1_lang(
            cls,
            data_path: Union[str, Path],
            max_length: int = 1000,
            l_sep: Optional[str] = None,
            which_lang: Optional[int] = None,
            from_lang: Optional[Path] = None,
            extra_vocab: Optional[Collection[str]] = None,
    ) -> Tuple[np.array, "Language"]:
        """Function to read data from a json file for an autoencoder"""
        if isinstance(data_path, str):
            data_path = Path(data_path)
        elif not isinstance(data_path, Path):
            raise ValueError("data_path must be a string or a Path object")

        assert data_path.exists(), f"Data path {data_path} does not exist"

        with data_path.open("r") as f:
            pairs = json.load(f)

        if from_lang is None:
            l = cls('1', sep=l_sep)
        else:
            with open(from_lang, 'r') as f:
                lang = json.load(f)

            l = cls('1')
            l.restore_lang(lang['1'])
            l.sep = l_sep

        if extra_vocab is not None:
            for token in extra_vocab:
                l.add_token(token)

        if which_lang is not None:
            assert which_lang in {1, 2}, "which_lang must be 1 or 2"
            if isinstance(pairs, dict):
                single = [
                    (
                        e.strip() if which_lang == 1 else k.strip()
                    )
                    for k, v in pairs.items()
                    for e in v
                    if 0 < l.sent_len(e if which_lang == 1 else k) <= max_length
                ]
            elif isinstance(pairs, list):
                single = [
                    (
                        e["input"].strip() if which_lang == 1 else e["output"].strip()
                    )
                    for e in pairs
                    if 0 < l.sent_len(e["input"] if which_lang == 1 else e["output"]) <= max_length
                ]
            else:
                raise ValueError("pairs must be a dict or a list of dicts")
        else:
            if isinstance(pairs, dict):
                single = [
                    e.strip() for k, v in pairs.items() for e in v
                    if 0 < l.sent_len(e) <= max_length
                ]
            elif isinstance(pairs, list):
                single = [
                    e["input"].strip() for e in pairs
                    if 0 < l.sent_len(e["input"]) <= max_length
                ]
            else:
                raise ValueError("pairs must be a dict or a list of dicts")
        single = [
            e for e in single
            if e and 0 < l.sent_len(e) <= max_length
        ]

        for sentence in single:
            l.add_sentence(sentence)

        print("L", l.token2index)
        print("count", l.token2count)
        print("Max length", l.max_length)


        X = np.array(
            [
                [cls.SOS_ID] +
                [
                    l.token2index[token] for token in l.sent_iter(sentence)
                ] + [cls.EOS_ID] + [cls.PAD_ID] * (l.max_length - l.sent_len(sentence))

                for sentence in single
            ]

        )
        print(len(X), X[0], len(X[0]))
        return X, l
    @classmethod
    def load_data(
            cls,
            X_path: Union[str, Path],
            y_path: Union[str, Path],
            lang_path: Union[str, Path],
    ) -> Tuple[np.array, np.array, "Language", "Language"]:
        """Loads back the data from the files"""
        if isinstance(X_path, str):
            X_path = Path(X_path)
        elif not isinstance(X_path, Path):
            raise ValueError("X_path must be a string or a Path object")

        if isinstance(y_path, str):
            y_path = Path(y_path)
        elif not isinstance(y_path, Path):
            raise ValueError("y_path must be a string or a Path object")

        if isinstance(lang_path, str):
            lang_path = Path(lang_path)
        elif not isinstance(lang_path, Path):
            raise ValueError("lang_path must be a string or a Path object")

        assert X_path.exists(), f"X path {X_path} does not exist"
        assert y_path.exists(), f"y path {y_path} does not exist"
        assert lang_path.exists(), f"Language path {lang_path} does not exist"

        X, y = np.load(X_path), np.load(y_path)

        with open(lang_path, 'r') as f:
            lang = json.load(f)

        l1 = cls('1')
        l2 = cls('2')

        l1.restore_lang(lang['1'])
        l2.restore_lang(lang['2'])

        return X, y, l1, l2
    @classmethod
    def load_data_1_lang(
            cls,
            X_path: Union[str, Path],
            lang_path: Union[str, Path],
    ) -> Tuple[np.array, "Language"]:
        """Loads back the data from the files"""
        if isinstance(X_path, str):
            X_path = Path(X_path)
        elif not isinstance(X_path, Path):
            raise ValueError("X_path must be a string or a Path object")

        if isinstance(lang_path, str):
            lang_path = Path(lang_path)
        elif not isinstance(lang_path, Path):
            raise ValueError("lang_path must be a string or a Path object")

        assert X_path.exists(), f"X path {X_path} does not exist"
        assert lang_path.exists(), f"Language path {lang_path} does not exist"

        X = np.load(X_path)

        with open(lang_path, 'r') as f:
            lang = json.load(f)

        l = cls('1')

        l.restore_lang(lang['1'])

        return X, l
    def reintify_lang(self) -> None:
        """Make lang int again"""
        self.token2index = {k: int(v) for k, v in self.token2index.items()}
        self.index2token = {int(k): v for k, v in self.index2token.items()}
    def restore_lang(self, lang: dict) -> None:
        """Restore the language from a dict"""
        self.__dict__.update(lang)
        self.reintify_lang()
        self.token2index = CustomDict(
            self.token2index,
            key_type=str,
            value_type=int
        )
        self.index2token = CustomDict(
            self.index2token,
            key_type=int,
            value_type=str
        )
        self.token2count = CustomDict(
            self.token2count,
            key_type=str,
            value_type=int
        )
        self._special_tokens = set(self._special_tokens)
        self._special_ids = set(self._special_ids)
    @staticmethod
    def clear_pattern_field_only(obj: object) -> None:
        """Function to avoid errors when trying to serialize a Pattern object, which is not serializable"""
        if isinstance(obj, Pattern):
            return None
        else:
            raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")
    @classmethod
    def save_data(
            cls,
            X: np.array,
            y: np.array,
            l1: "Language",
            l2: "Language",
            lang_path: Union[str, Path],
            overwrite: bool = False,
    ) -> None:
        """Save the data to the files"""
        assert isinstance(lang_path, Path), f"lang_path must be a string or a Path object"
        try:
            lang_path.mkdir(parents=True, exist_ok=overwrite)
        except FileExistsError:
            if not overwrite:
                raise FileExistsError(
                    f"Directory {lang_path} already exists,"
                    "please provide a different path or set overwrite to True"
                    )

        np.save(lang_path / 'X.npy', X)
        np.save(lang_path / 'y.npy', y)

        l1._special_ids = list(l1._special_ids)
        l2._special_ids = list(l2._special_ids)
        l1._special_tokens = list(l1._special_tokens)
        l2._special_tokens = list(l2._special_tokens)

        with open(lang_path / 'lang.json', 'w') as f:
            json.dump(
                {'1': l1.__dict__, '2': l2.__dict__},
                f,
                ensure_ascii=False,
                indent=4,
                default=cls.clear_pattern_field_only
            )
    @classmethod
    def save_data_1_lang(
            cls,
            X: np.array,
            l1: "Language",
            lang_path: Union[str, Path],
            overwrite: bool = False,
    ) -> None:
        """Save the data to the files for a single language (autoencoder)"""
        assert isinstance(lang_path, Path), f"lang_path must be a string or a Path object"
        try:
            lang_path.mkdir(parents=True, exist_ok=overwrite)
        except FileExistsError:
            if not overwrite:
                raise FileExistsError(
                    f"Directory {lang_path} already exists,"
                    "please provide a different path or set overwrite to True"
                    )

        np.save(lang_path / 'X.npy', X)

        with open(lang_path / 'lang.json', 'w') as f:
            json.dump(
                {'1': l1.__dict__},
                f,
                ensure_ascii=False,
                indent=4,
                default=cls.clear_pattern_field_only
            )


def read_data(
        lang_path: Union[str, Path]
) -> Tuple[np.array, np.array, np.array, np.array, np.array, np.array, Language, Language]:
    """Reads the data from the files"""
    assert .999 < sum(TRAIN_DEV_TEST_SPLIT) < 1.001, \
        f"TRAIN_DEV_TEST_SPLIT must sum to 1, got {sum(TRAIN_DEV_TEST_SPLIT)}"

    assert isinstance(lang_path, Path), f"lang_path must be a string or a Path object"
    assert lang_path.exists(), f"Language path {lang_path} does not exist, please provide a valid path"

    x_path = lang_path / 'X.npy'
    y_path = lang_path / 'y.npy'
    l_path = lang_path / 'lang.json'

    assert x_path.exists(), f"X path {x_path} does not exist"
    assert y_path.exists(), f"y path {y_path} does not exist"
    assert l_path.exists(), f"Language path {l_path} does not exist"

    X, y, lang_input, lang_output = Language.load_data(x_path, y_path, l_path)
    X_train, X_dev_test, y_train, y_dev_test = train_test_split(
        X,
        y,
        test_size=1 - TRAIN_PART,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_dev_test,
        y_dev_test,
        test_size=DEV_TEST_RATIO,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE
    )

    return X_train, X_dev, X_test, y_train, y_dev, y_test, lang_input, lang_output


def read_data_1_lang(
        lang_path: Union[str, Path]
) -> Tuple[np.array, np.array, np.array, Language]:
    """Reads the data from the files for a single language (autoencoder)"""
    assert isinstance(lang_path, Path), f"lang_path must be a string or a Path object"
    assert lang_path.exists(), f"Language path {lang_path} does not exist, please provide a valid path"

    x_path = lang_path / 'X.npy'
    l_path = lang_path / 'lang.json'

    assert x_path.exists(), f"X path {x_path} does not exist"
    assert l_path.exists(), f"Language path {l_path} does not exist"

    X, lang_input = Language.load_data_1_lang(x_path, l_path)

    X_train, X_dev_test = train_test_split(
        X,
        test_size=1 - TRAIN_PART,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE
    )

    X_dev, X_test = train_test_split(
        X_dev_test,
        test_size=DEV_TEST_RATIO,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE
    )

    return X_train, X_dev, X_test, lang_input


def extract_test_data(
        x_path: Union[str, Path] = 'X.npy',
        y_path: Union[str, Path] = 'y.npy',
        lang_path: Union[str, Path] = 'lang.json',
        test_save_path: Optional[Union[str, Path]] = None
) -> Optional[str]:
    X_train, X_dev, X_test, y_train, y_dev, y_test, lang_input, lang_output = read_data(x_path, y_path, lang_path)

    if test_save_path is not None:
        if isinstance(test_save_path, str):
            test_save_path = Path(test_save_path)
        elif not isinstance(test_save_path, Path):
            raise ValueError("test_save_path must be a string or a Path object")

        buf = test_save_path.open(mode="w", encoding="utf-8")
    else:
        buf = StringIO()

    for i in range(len(X_test)):
        buf.write(f"{lang_input.sentence_from_indices(X_test[i])}\t{lang_output.sentence_from_indices(y_test[i])}\n")

    if isinstance(buf, StringIO):
        return buf.getvalue()

    buf.close()
    return None


def extract_test_data_1_lang(
        lang_path: Union[str, Path] = 'lang.json',
        test_save_path: Optional[Union[str, Path]] = None
) -> Optional[str]:
    X_train, X_dev, X_test, lang_input = read_data_1_lang(lang_path)

    if test_save_path is not None:
        if isinstance(test_save_path, str):
            test_save_path = Path(test_save_path)
        elif not isinstance(test_save_path, Path):
            raise ValueError("test_save_path must be a string or a Path object")

        buf = test_save_path.open(mode="w", encoding="utf-8")
    else:
        buf = StringIO()

    for i in range(len(X_test)):
        buf.write(f"{lang_input.sentence_from_indices(X_test[i])}\n")

    if isinstance(buf, StringIO):
        return buf.getvalue()

    buf.close()
    return None


if __name__ == '__main__':
    pass

    from vers_models import BaseModel

    max_lenth = 280
    input_sep = None
    l2_sep = "-"
    json_ = True
    lang_input = Path("../../data_metrique_strophe.json")

    vocabulary = {
        *{
            f"{i}F": i for i in range(1, 21)
        }
        , *{
            f"{i}M": i for i in range(1, 21)
        }
    }
    vocabulary = sorted(vocabulary, key=lambda x: int(x[:-1]) if x[-1] in {'F', 'M'} else 0)

    (
        root_dir,
        relative_to_root,
        lang_root,
        eval_root,
        errors_root,
        logs_root,
        checkpoints_root,
        configs_root,
        model_root
    ) = BaseModel.solve_paths()


    X, y, l1, l2 = Language.read_data_from_json(
        data_path=lang_input,
        max_length=max_lenth,
        l1_sep=input_sep,
        l2_sep=l2_sep,
        extra_vocab=([], vocabulary),
    )

    Language.save_data(
        X,
        y,
        l1,
        l2,
        lang_path=lang_root / "metrique_strophe_2",
        overwrite=True
    )
