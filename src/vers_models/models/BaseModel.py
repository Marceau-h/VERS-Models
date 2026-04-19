# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import suppress
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, ClassVar, Self

import torch
from numpy import ndarray
from torch import Tensor, nn
from torch.cuda import is_available
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import trange

try:
    from ..Language import Language
except ImportError:
    from vers_models.Language import Language

logger = logging.getLogger(__name__)


class InvalidConfigError(Exception):
    """Exception raised when a model config file or override is invalid."""

    def __init__(self, message: str):
        self.message = f"Invalid config file!\n{message}"
        super().__init__(self.message)


class BaseModel(ABC, nn.Module):
    """Abstract base class for VERS sequence-to-sequence models."""

    ROOT_DIR_NAME: str = "VERS-Models"
    MODEL_ROOT_DIR_NAME: str = "models"
    LANGS_ROOT_DIR_NAME: str = "langs"
    EVALS_ROOT_DIR_NAME: str = "evals"
    ERRORS_ROOT_DIR_NAME: str = "errors"
    CHECKPOINTS_ROOT_DIR_NAME: str = "checkpoints"
    LOGS_ROOT_DIR_NAME: str = "logs"
    CONFIGS_ROOT_DIR_NAME: str = "configs"
    BANNED_KEYS: ClassVar[set[str]] = {
        "cls_name",
        "device",
        "lang_name",
        "class_name",
        "input_size",
        "output_size",
        "max_input_length",
        "max_output_length",
    }
    MANDATORY_KEYS: ClassVar[set[str]] = set()
    ALLOWED_KEYS: ClassVar[set[str]] = set()
    COMMON_RUNTIME_KEYS: ClassVar[set[str]] = {
        "lang_name",
        "device",
        "pretrained",
        "class_name",
        "num_epochs",
        "work_dir",
        "config_path",
        "raise_twice",
        "create_dirs",
    }
    input_size: int
    output_size: int
    max_input_length: int
    max_output_length: int

    @classmethod
    def _is_workspace_root(cls, path: Path) -> bool:
        if path.name == cls.ROOT_DIR_NAME:
            return True
        pyproject = path / "pyproject.toml"
        if pyproject.is_file():
            with suppress(OSError, UnicodeDecodeError):
                if "vers-models" in pyproject.read_text(encoding="utf-8"):
                    return True
        return (path / cls.LANGS_ROOT_DIR_NAME).is_dir() and (path / cls.MODEL_ROOT_DIR_NAME).is_dir()

    @classmethod
    def get_root_dir(cls, work_dir: str | Path | None = None) -> tuple[Path, int]:
        """Resolve the workspace root directory without unbounded traversal."""
        if work_dir is not None:
            return Path(work_dir).expanduser().resolve(), 0

        env_root = os.environ.get("VERS_ROOT")
        if env_root:
            return Path(env_root).expanduser().resolve(), 0

        cwd = Path.cwd().resolve()
        relative_to_root = 0
        while True:
            if cls._is_workspace_root(cwd):
                return cwd, relative_to_root
            parent = cwd.parent
            if parent == cwd:
                raise FileNotFoundError(
                    "Could not locate a VERS workspace directory. Pass --work_dir or set VERS_ROOT."
                )
            cwd = parent
            relative_to_root += 1

    @classmethod
    def _packaged_configs_dir(cls) -> Path:
        return Path(str(resources.files("vers_models.configs")))

    @classmethod
    def solve_paths(
        cls,
        work_dir: str | Path | None = None,
    ) -> tuple[Path, int, Path, Path, Path, Path, Path, Path, Path]:
        root_dir, relative_to_root = cls.get_root_dir(work_dir=work_dir)
        lang_root = root_dir / cls.LANGS_ROOT_DIR_NAME
        eval_root = root_dir / cls.EVALS_ROOT_DIR_NAME
        errors_root = root_dir / cls.ERRORS_ROOT_DIR_NAME
        logs_root = root_dir / cls.LOGS_ROOT_DIR_NAME
        checkpoints_root = root_dir / cls.CHECKPOINTS_ROOT_DIR_NAME
        configs_root = cls._packaged_configs_dir()
        model_root = root_dir / cls.MODEL_ROOT_DIR_NAME

        return (
            root_dir,
            relative_to_root,
            lang_root,
            eval_root,
            errors_root,
            logs_root,
            checkpoints_root,
            configs_root,
            model_root,
        )

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        config_resource = resources.files("vers_models.configs").joinpath(f"{cls.__name__}.json")
        if not config_resource.is_file():
            raise FileNotFoundError(f"Packaged config file {cls.__name__}.json was not found")
        with config_resource.open("r", encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def format_model_help(cls) -> str:
        config = cls.default_config()
        lines = [f"Model parameters for {cls.__name__}:"]
        for key in sorted(config):
            val = config[key]
            if val == "TO SPECIFY":
                lines.append(f"  --{key}: required (derived from dataset/runtime)")
            else:
                lines.append(f"  --{key}: default={val!r} ({type(val).__name__})")
        return "\n".join(lines)

    def set_paths(
        self,
        raise_twice: bool = True,
        create_dirs: bool = False,
        work_dir: str | Path | None = None,
    ) -> None:
        """Populate workspace and artifact paths; create output directories lazily when requested."""
        (
            self.root_dir,
            self.relative_to_root,
            self.lang_root,
            self.eval_root,
            self.errors_root,
            self.logs_root,
            self.checkpoints_root,
            self.configs_root,
            self.model_root,
        ) = self.solve_paths(work_dir=work_dir)

        self.lang_dir = self.lang_root / self.lang
        self.eval_dir = self.eval_root
        self.start_datetime_str = self._unique_run_timestamp(self.model_root)
        self.eval_path = self.eval_dir / f"{self.cls_name}_{self.start_datetime_str}.parquet"
        self.latent_path = self.eval_dir / f"{self.cls_name}_{self.start_datetime_str}_latents.npy"
        self.errors_dir = self.errors_root
        self.logs_dir = self.logs_root
        self.configs_dir = self.configs_root
        self.config_file = self.configs_dir / f"{self.cls_name}.json"

        self.model_dir = self.model_root / self.cls_name / self.start_datetime_str
        self.checkpoints_dir = self.checkpoints_root / self.cls_name / self.start_datetime_str

        if create_dirs:
            try:
                self.model_dir.mkdir(parents=True)
            except FileExistsError as e:
                if raise_twice:
                    raise FileExistsError(
                        f"Model directory {self.model_dir} already exists."
                    ) from e
            try:
                self.checkpoints_dir.mkdir(parents=True)
            except FileExistsError as e:
                if raise_twice:
                    raise FileExistsError(
                        f"Checkpoints directory {self.checkpoints_dir} already exists."
                    ) from e

    def read_config(
        self,
        config_path: str | Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Load and strictly validate model configuration against ALLOWED_KEYS."""
        allowed_all = self.ALLOWED_KEYS | self.COMMON_RUNTIME_KEYS
        if self.ALLOWED_KEYS:
            unknown_kwargs = set(kwargs) - allowed_all
            if unknown_kwargs:
                raise InvalidConfigError(
                    f"Unknown parameter(s) for {self.__class__.__name__}: {sorted(unknown_kwargs)}"
                )

        if kwargs.get("pretrained") is True:
            runtime_only = {"work_dir", "config_path", "raise_twice", "create_dirs"}
            config = {k: v for k, v in kwargs.items() if k not in runtime_only}
            config["class_name"] = self.__class__.__name__
            return config

        if config_path is not None:
            cfg_file = Path(config_path)
            if not cfg_file.is_file():
                raise FileNotFoundError(f"Config file {cfg_file} does not exist")
            with cfg_file.open("r", encoding="utf-8") as f:
                config = json.load(f)
        else:
            config = self.default_config()

        if self.ALLOWED_KEYS:
            unknown_cfg = set(config) - allowed_all
            if unknown_cfg:
                raise InvalidConfigError(
                    f"Unknown key(s) in config for {self.__class__.__name__}: {sorted(unknown_cfg)}"
                )

        for banned_key in self.BANNED_KEYS:
            if banned_key in config and config[banned_key] != "TO SPECIFY":
                raise InvalidConfigError(
                    f"Key {banned_key} is not allowed in the config file; remove it or set it to `TO SPECIFY`."
                )

        for key in self.MANDATORY_KEYS:
            if key not in config or config[key] == "TO SPECIFY":
                raise InvalidConfigError(
                    f"Key {key} is mandatory in the config file; please set it to a valid value."
                )

        runtime_only = {"work_dir", "config_path", "raise_twice", "create_dirs"}
        filtered_kwargs = {k: v for k, v in kwargs.items() if k not in runtime_only}
        config.update(filtered_kwargs)

        for key, value in config.items():
            if value == "TO SPECIFY":
                raise InvalidConfigError(
                    f"Key {key} is not set by the config file; provide `--{key}`."
                )

        config["class_name"] = self.__class__.__name__
        config.setdefault("pretrained", False)
        return config

    @staticmethod
    def jsonify_types(obj: Any) -> Any:
        if isinstance(obj, Path):
            return obj.as_posix()
        if isinstance(obj, ndarray):
            return obj.tolist()
        if isinstance(obj, Tensor):
            return obj.tolist()
        if isinstance(obj, torch.device):
            return None
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    @abstractmethod
    def __init__(self, **kwargs: Any):
        super().__init__()

        self.optimizer: Optimizer | None = None
        self.criterion: nn.Module | None = None

        self.start_datetime: datetime = datetime.now()
        self.start_datetime_str = self.start_datetime.strftime("%Y-%m-%d_%H-%M-%S")

        self.cls_name = self.__class__.__name__
        self.device: torch.device = torch.device(kwargs.get("device") or ("cuda" if is_available() else "cpu"))
        if "lang_name" not in kwargs or not kwargs["lang_name"]:
            raise InvalidConfigError("lang_name must be specified")
        self.lang: str = str(kwargs["lang_name"])

        self._work_dir: Path | None = Path(kwargs["work_dir"]).resolve() if kwargs.get("work_dir") else None
        self.set_paths(
            raise_twice=kwargs.get("raise_twice", True),
            create_dirs=kwargs.get("create_dirs", False),
            work_dir=kwargs.get("work_dir"),
        )

        self.params: dict[str, Any] = self.read_config(**kwargs)
        self._current_input_lang: Language | None = None
        self._current_output_lang: Language | None = None

    def _unique_run_timestamp(self, model_root: Path) -> str:
        base = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        candidate = base
        idx = 1
        while (model_root / self.cls_name / candidate).exists():
            candidate = f"{base}_{idx}"
            idx += 1
        return candidate

    def allocate_new_run_dir(self, raise_twice: bool = False) -> Path:
        """Assign a fresh timestamped model_dir (used when saving a fine-tuned model)."""
        self.start_datetime = datetime.now()
        self.start_datetime_str = self._unique_run_timestamp(self.model_root)
        self.eval_path = self.eval_dir / f"{self.cls_name}_{self.start_datetime_str}.parquet"
        self.latent_path = self.eval_dir / f"{self.cls_name}_{self.start_datetime_str}_latents.npy"
        self.model_dir = self.model_root / self.cls_name / self.start_datetime_str
        self.checkpoints_dir = self.checkpoints_root / self.cls_name / self.start_datetime_str
        if raise_twice and self.model_dir.exists():
            raise FileExistsError(f"Model directory {self.model_dir} already exists.")
        return self.model_dir

    def save(self) -> tuple[Path, Path]:
        """Save model weights, optimizer/criterion state, and params.json to model_dir."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.model_dir / "model.pth"
        params_path = self.model_dir / "params.json"

        torch.save(self.state_dict(), model_path)

        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            torch.save(self.optimizer.state_dict(), self.model_dir / "optimizer.pth")

        if self.criterion is not None:
            torch.save(self.criterion.state_dict(), self.model_dir / "criterion.pth")

        runtime_only = {"work_dir", "config_path", "raise_twice", "create_dirs"}
        params_to_save = {k: v for k, v in self.params.items() if k not in runtime_only}
        params_to_save["pretrained"] = True

        with params_path.open("w", encoding="utf-8") as f:
            json.dump(params_to_save, f, default=self.jsonify_types, indent=4)

        logger.info("Model and parameters saved to %s", self.model_dir)
        return model_path, params_path

    @staticmethod
    def ensure_compatibility(
        model_s: Path | Iterable[Path],
        lang_name: str,
    ) -> Path | None:
        """Return the first model directory trained on lang_name, or None if none match."""
        candidates = [model_s] if isinstance(model_s, Path) else list(model_s)
        if not candidates:
            raise ValueError("model_s must be a Path or a non-empty iterable of Paths")

        for model in candidates:
            if not isinstance(model, Path):
                raise TypeError(f"Expected Path in model_s, got {type(model).__name__}")
            params_file = model / "params.json"
            if not params_file.is_file():
                continue
            with params_file.open("r", encoding="utf-8") as f:
                params = json.load(f)
            if params.get("lang_name") == lang_name:
                return model

        return None

    @classmethod
    def load(
        cls,
        /,
        lang_name: str,
        *args: Any,
        datetime_str: str | None = None,
        default_to_latest: bool = True,
        device: str | torch.device | None = None,
        work_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> tuple[Self, dict[str, Any], Path]:
        """Load a saved model checkpoint without creating spurious directories."""
        resolved_device = torch.device(device) if device is not None else torch.device(
            "cuda" if is_available() else "cpu"
        )
        root_dir, _ = cls.get_root_dir(work_dir=work_dir)
        model_root_dir = root_dir / cls.MODEL_ROOT_DIR_NAME / cls.__name__

        if not model_root_dir.exists():
            raise FileNotFoundError(f"Model directory {model_root_dir} does not exist; no model to load.")

        if datetime_str is None:
            if not default_to_latest:
                raise FileNotFoundError(
                    "`default_to_latest` is False; specify `datetime_str` to load a model."
                )
            lst_models = sorted(
                (p for p in model_root_dir.iterdir() if p.is_dir()),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            if not lst_models:
                raise FileNotFoundError(f"Model directory {model_root_dir} is empty; no model to load.")
            model_dir = cls.ensure_compatibility(lst_models, lang_name)
            if model_dir is None:
                raise FileNotFoundError(
                    f"No compatible models found in {model_root_dir} for language {lang_name!r}."
                )
        else:
            candidate_dir = model_root_dir / datetime_str
            if not candidate_dir.exists():
                raise FileNotFoundError(
                    f"Model directory {candidate_dir} does not exist; verify datetime_str={datetime_str!r}."
                )
            model_dir = cls.ensure_compatibility(candidate_dir, lang_name)
            if model_dir is None:
                raise InvalidConfigError(
                    f"Model directory {candidate_dir} was not trained on language {lang_name!r}."
                )

        with (model_dir / "params.json").open("r", encoding="utf-8") as f:
            params = json.load(f)

        if params.get("class_name") != cls.__name__:
            raise InvalidConfigError(
                f"Model {params.get('class_name')} is not compatible with {cls.__name__}."
            )

        params["device"] = resolved_device
        params["pretrained"] = True
        params["create_dirs"] = False
        if work_dir is not None:
            params["work_dir"] = work_dir

        model = cls(**params).to(resolved_device)
        model.model_dir = model_dir

        model.load_state_dict(
            torch.load(model_dir / "model.pth", map_location=resolved_device, weights_only=True)
        )

        opt_path = model_dir / "optimizer.pth"
        if opt_path.exists() and model.optimizer is not None:
            model.optimizer.load_state_dict(
                torch.load(opt_path, map_location=resolved_device, weights_only=True)
            )

        crit_path = model_dir / "criterion.pth"
        if crit_path.exists() and model.criterion is not None:
            model.criterion.load_state_dict(
                torch.load(crit_path, map_location=resolved_device, weights_only=True)
            )

        return model, params, model_dir

    @classmethod
    def load_with_languages(
        cls,
        /,
        lang_name: str,
        input_lang: Language,
        output_lang: Language,
        *args: Any,
        datetime_str: str | None = None,
        default_to_latest: bool = True,
        device: str | torch.device | None = None,
        work_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> tuple[Self, dict[str, Any], Path]:
        """Load a model and attach its input/output Language objects for fine-tuning."""
        model, params, model_dir = cls.load(
            lang_name,
            *args,
            datetime_str=datetime_str,
            default_to_latest=default_to_latest,
            device=device,
            work_dir=work_dir,
            **kwargs,
        )
        model.set_current_languages(input_lang, output_lang)
        return model, params, model_dir

    def set_current_languages(self, input_lang: Language, output_lang: Language) -> None:
        self._current_input_lang = input_lang
        self._current_output_lang = output_lang

    def to_tensor(self, src: ndarray | list | Tensor) -> Tensor:
        if isinstance(src, (ndarray, list)):
            return torch.tensor(src, dtype=torch.long, device=self.device)
        if isinstance(src, Tensor):
            return src.to(self.device)
        raise TypeError("src must be a numpy array, list, or torch tensor")

    def handle_unknown_tokens(self, src: ndarray | list | Tensor, lang: Language) -> Tensor:
        """Return a tensor copy with out-of-range or negative token IDs replaced by UNK_ID."""
        tensor = self.to_tensor(src).clone()
        model_limit = getattr(self, "input_size", lang.n_tokens)
        vocab_limit = min(lang.n_tokens, model_limit)
        mask = (tensor < 0) | (tensor >= vocab_limit)
        if mask.any():
            logger.warning("Replaced %d out-of-vocabulary token(s) with UNK_ID", int(mask.sum().item()))
            tensor[mask] = lang.UNK_ID
        return tensor

    def _merge_vocabularies(self, old_lang: Language, new_lang: Language) -> Language:
        """Extend old_lang deterministically with new tokens from new_lang while preserving old IDs."""
        if new_lang.n_tokens >= old_lang.n_tokens:
            all_match = all(
                i in new_lang.index2token and new_lang.index2token[i] == old_lang.index2token[i]
                for i in range(old_lang.n_tokens)
            )
            if all_match:
                return new_lang

        merged_lang = Language(old_lang.name, old_lang.sep)
        merged_lang.token2index = old_lang.token2index.copy()
        merged_lang.index2token = old_lang.index2token.copy()
        merged_lang.token2count = old_lang.token2count.copy()
        merged_lang.n_tokens = old_lang.n_tokens

        for token in new_lang.token2index:
            if token not in merged_lang.token2index:
                idx = merged_lang.n_tokens
                merged_lang.token2index[token] = idx
                merged_lang.index2token[idx] = token
                merged_lang.token2count[token] = new_lang.token2count.get(token, 1)
                merged_lang.n_tokens += 1

        merged_lang.max_length = max(old_lang.max_length, new_lang.max_length)
        return merged_lang

    def _create_vocab_mapping(self, old_lang: Language, new_lang: Language) -> dict[int, int]:
        return {
            old_idx: new_lang.token2index[token]
            for old_idx, token in old_lang.index2token.items()
            if token in new_lang.token2index
        }

    def _resize_embedding_layer(
        self,
        embedding_layer: nn.Embedding,
        new_vocab_size: int,
        vocab_mapping: dict[int, int],
        init_std: float = 0.1,
    ) -> nn.Embedding:
        """Resize an embedding layer while preserving weights and padding_idx."""
        old_vocab_size, embed_dim = embedding_layer.weight.shape
        if new_vocab_size <= old_vocab_size:
            return embedding_layer

        pad_idx = embedding_layer.padding_idx
        new_embedding = nn.Embedding(
            new_vocab_size,
            embed_dim,
            padding_idx=pad_idx,
        ).to(embedding_layer.weight.device)
        nn.init.normal_(new_embedding.weight, mean=0.0, std=init_std)

        with torch.no_grad():
            for old_idx, new_idx in vocab_mapping.items():
                if 0 <= old_idx < old_vocab_size and 0 <= new_idx < new_vocab_size:
                    new_embedding.weight[new_idx] = embedding_layer.weight[old_idx]
            if pad_idx is not None and 0 <= pad_idx < new_vocab_size:
                new_embedding.weight[pad_idx].zero_()

        return new_embedding

    def _resize_linear_layer(
        self,
        linear_layer: nn.Linear,
        new_output_size: int,
        vocab_mapping: dict[int, int],
        init_std: float = 0.1,
        resize_input: bool = False,
    ) -> nn.Linear:
        """Resize a linear layer's input or output dimension while preserving mapped weights."""
        if resize_input:
            old_size = linear_layer.in_features
            new_size = new_output_size
            in_features = new_size
            out_features = linear_layer.out_features
        else:
            old_size = linear_layer.out_features
            new_size = new_output_size
            in_features = linear_layer.in_features
            out_features = new_size

        if new_size <= old_size:
            return linear_layer

        new_linear = nn.Linear(
            in_features,
            out_features,
            bias=linear_layer.bias is not None,
        ).to(linear_layer.weight.device)
        nn.init.normal_(new_linear.weight, mean=0.0, std=init_std)
        if new_linear.bias is not None:
            nn.init.normal_(new_linear.bias, mean=0.0, std=init_std)

        with torch.no_grad():
            if resize_input:
                for old_idx, new_idx in vocab_mapping.items():
                    if 0 <= old_idx < old_size and 0 <= new_idx < new_size:
                        new_linear.weight[:, new_idx] = linear_layer.weight[:, old_idx]
            else:
                for old_idx, new_idx in vocab_mapping.items():
                    if 0 <= old_idx < old_size and 0 <= new_idx < new_size:
                        new_linear.weight[new_idx] = linear_layer.weight[old_idx]
                        if new_linear.bias is not None and linear_layer.bias is not None:
                            new_linear.bias[new_idx] = linear_layer.bias[old_idx]

        return new_linear

    def to(self, *args: Any, **kwargs: Any) -> Self:
        if args and isinstance(args[0], (str, torch.device)):
            self.device = torch.device(args[0])
        elif "device" in kwargs and kwargs["device"] is not None:
            self.device = torch.device(kwargs["device"])
        super().to(*args, **kwargs)
        return self

    @abstractmethod
    def partial_forward(self, src: Tensor) -> Tensor: ...

    @abstractmethod
    def forward(self, src: Tensor, trg: Tensor) -> Tensor: ...

    @abstractmethod
    def _compute_loss(self, src: Tensor, trg: Tensor) -> Tensor: ...

    @abstractmethod
    def _rebuild_optimizer(self) -> None: ...

    @abstractmethod
    def expand_vocabulary(
        self,
        new_input_size: int | None = None,
        new_output_size: int | None = None,
        input_mapping: dict[int, int] | None = None,
        output_mapping: dict[int, int] | None = None,
        preserve_weights: bool = True,
        init_std: float = 0.1,
    ) -> Self: ...

    def _on_lengths_updated(self) -> None:
        pass

    def finetune(
        self,
        new_input_lang: Language,
        new_output_lang: Language,
        preserve_weights: bool = True,
        init_std: float = 0.1,
    ) -> Self:
        """Adapt the model to new/extended input and output vocabularies and sequence lengths."""
        if preserve_weights:
            merged_input_lang = (
                self._merge_vocabularies(self._current_input_lang, new_input_lang)
                if self._current_input_lang is not None
                else new_input_lang
            )
            merged_output_lang = (
                self._merge_vocabularies(self._current_output_lang, new_output_lang)
                if self._current_output_lang is not None
                else new_output_lang
            )

            if self._current_input_lang is not None:
                input_mapping = self._create_vocab_mapping(self._current_input_lang, merged_input_lang)
            else:
                min_in = min(self.input_size, merged_input_lang.n_tokens)
                input_mapping = {i: i for i in range(min_in)}

            if self._current_output_lang is not None:
                output_mapping = self._create_vocab_mapping(self._current_output_lang, merged_output_lang)
            else:
                min_out = min(self.output_size, merged_output_lang.n_tokens)
                output_mapping = {i: i for i in range(min_out)}

            self.expand_vocabulary(
                new_input_size=merged_input_lang.n_tokens,
                new_output_size=merged_output_lang.n_tokens,
                input_mapping=input_mapping,
                output_mapping=output_mapping,
                preserve_weights=True,
                init_std=init_std,
            )
            self.set_current_languages(merged_input_lang, merged_output_lang)
            new_in_len = max(int(self.params.get("max_input_length", 0)), merged_input_lang.max_length)
            new_out_len = max(int(self.params.get("max_output_length", 0)), merged_output_lang.max_length)
        else:
            self.expand_vocabulary(
                new_input_size=new_input_lang.n_tokens,
                new_output_size=new_output_lang.n_tokens,
                preserve_weights=False,
                init_std=init_std,
            )
            self.set_current_languages(new_input_lang, new_output_lang)
            new_in_len = new_input_lang.max_length
            new_out_len = new_output_lang.max_length

        self.max_input_length = new_in_len
        self.max_output_length = new_out_len
        self.params["max_input_length"] = new_in_len
        self.params["max_output_length"] = new_out_len
        self._on_lengths_updated()
        return self

    def predict(
        self,
        src: ndarray | list | Tensor | DataLoader,
        lang_output: Language,
        batch_mode: bool = False,
    ) -> list[str] | list[list[str]]:
        """Predict output token sequences for a single input, batch, or DataLoader."""
        self.eval()

        if isinstance(src, DataLoader):
            return self._handle_dataloader_input(src, lang_output)

        if batch_mode:
            return self._predict_batch(src, lang_output)

        src_tensor = self.to_tensor(src)
        return self._predict_single(src_tensor, lang_output)

    @abstractmethod
    def _predict_single(self, src: Tensor, lang_output: Language) -> list[str]: ...

    @abstractmethod
    def _predict_batch(
        self,
        src: list | ndarray | Tensor,
        lang_output: Language,
    ) -> list[list[str]]: ...

    def _handle_dataloader_input(self, src: DataLoader, lang_output: Language) -> list[list[str]]:
        results: list[list[str]] = []
        for batch in src:
            batch_src = batch[0] if isinstance(batch, (list, tuple)) else batch
            results.extend(self._predict_batch(batch_src, lang_output))
        return results

    def _process_batch_input(self, src: list | ndarray | Tensor) -> Tensor:
        src_tensor = self.to_tensor(src)
        if src_tensor.dim() == 1:
            src_tensor = src_tensor.unsqueeze(0)
        return src_tensor

    def _create_scheduler(self, total_steps: int) -> torch.optim.lr_scheduler.LRScheduler | None:
        use_scheduler = bool(self.params.get("use_scheduler", False))
        if not use_scheduler or self.optimizer is None or total_steps <= 0:
            return None

        warmup_steps = max(0, int(self.params.get("warmup_steps", 0)))

        def lr_lambda(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            if total_steps <= warmup_steps:
                return 1.0
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def do_train(
        self,
        device: torch.device,
        dataloader: DataLoader,
        num_epochs: int = 10,
        eval_every: int | None = None,
        eval_fn: Callable[..., Any] | None = None,
        eval_args: dict[str, Any] | None = None,
        from_epoch: int = 0,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float | None = None,
        **kwargs: Any,
    ) -> tuple[Self, list[float], list[Any]]:
        """Unified training loop supporting AMP, gradient accumulation, clipping, and scheduling."""
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if self.optimizer is None:
            self._rebuild_optimizer()
        assert self.optimizer is not None

        losses: list[float] = []
        evals: list[Any] = []

        num_batches = len(dataloader)
        if num_epochs <= 0 or num_batches == 0:
            return self, losses, evals

        device = torch.device(device)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        grad_norm = max_grad_norm if max_grad_norm is not None else self.params.get("max_grad_norm")
        steps_per_epoch = math.ceil(num_batches / gradient_accumulation_steps)
        scheduler = self._create_scheduler(steps_per_epoch * num_epochs)

        self.train()
        pbar = trange(1 + from_epoch, num_epochs + 1 + from_epoch, desc="Epochs", unit="epoch")
        for epoch in pbar:
            epoch_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            for batch_idx, (src, trg) in enumerate(dataloader):
                src = src.to(device, non_blocking=True)
                trg = trg.to(device, non_blocking=True)

                is_last_batch = (batch_idx + 1) == num_batches
                should_step = ((batch_idx + 1) % gradient_accumulation_steps == 0) or is_last_batch
                if is_last_batch and (batch_idx + 1) % gradient_accumulation_steps != 0:
                    window_size = (batch_idx + 1) % gradient_accumulation_steps
                else:
                    window_size = gradient_accumulation_steps

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    loss = self._compute_loss(src, trg)
                    scaled_loss = loss / window_size

                epoch_loss += float(loss.item())

                if scaler is not None:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if should_step:
                    if scaler is not None:
                        if grad_norm is not None and grad_norm > 0:
                            scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.parameters(), float(grad_norm))
                        scaler.step(self.optimizer)
                        scaler.update()
                    else:
                        if grad_norm is not None and grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(self.parameters(), float(grad_norm))
                        self.optimizer.step()

                    if scheduler is not None:
                        scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

            avg_loss = epoch_loss / num_batches
            losses.append(avg_loss)

            if eval_every and eval_fn and epoch % eval_every == 0:
                eval_result = eval_fn(**(eval_args or {}))
                evals.append(eval_result)
                self.train()
                pbar.set_postfix(loss=avg_loss)
            else:
                pbar.set_postfix(loss=avg_loss)

        return self, losses, evals

    def __del__(self) -> None:
        with suppress(AttributeError, OSError, KeyboardInterrupt):
            if hasattr(self, "model_dir") and self.model_dir.exists() and not any(self.model_dir.iterdir()):
                self.model_dir.rmdir()
            if (
                hasattr(self, "checkpoints_dir")
                and self.checkpoints_dir.exists()
                and not any(self.checkpoints_dir.iterdir())
            ):
                self.checkpoints_dir.rmdir()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.params})"

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.params})"
