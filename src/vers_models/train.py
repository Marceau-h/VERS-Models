# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from .Language import Language, read_data, read_data_1_lang
    from .models import BaseModel
except ImportError:
    from vers_models.Language import Language, read_data, read_data_1_lang
    from vers_models.models import BaseModel

logger = logging.getLogger(__name__)

BYTES_TO_GB = 1 / (1024**3)


def expand_model_vocabulary(
    model: BaseModel,
    new_src_vocab_size: int | None = None,
    new_trg_vocab_size: int | None = None,
    device: str | torch.device | None = None,
) -> BaseModel:
    """Expand model vocabulary layers and rebuild its optimizer."""
    model.expand_vocabulary(
        new_input_size=new_src_vocab_size,
        new_output_size=new_trg_vocab_size,
    )
    if device is not None:
        model = model.to(device)
    return model


def _load_training_arrays(
    lang_dir: str | Path,
    single_lang: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Language,
    Language,
]:
    lang_path = Path(lang_dir)
    if single_lang:
        X_train, X_dev, X_test, lang_input = read_data_1_lang(lang_path)
        return X_train, X_dev, X_test, X_train, X_dev, X_test, lang_input, lang_input
    return read_data(lang_path)


def find_best_batch_size(
    model_class: type[BaseModel],
    model_args: dict[str, Any],
    lang_dir: str | Path,
    min_batch_size: int,
    max_batch_size: int,
    device: str | torch.device | None = None,
    num_warmup: int = 3,
    num_iters: int = 5,
    single_lang: bool = False,
    dataset: TensorDataset | None = None,
) -> int:
    """Binary-search the fastest training batch size that fits within memory on `device`."""
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if min_batch_size <= 0:
        raise ValueError(f"min_batch_size must be positive, got {min_batch_size}")

    if dataset is None:
        X_train, _, _, y_train, _, _, _, _ = _load_training_arrays(lang_dir, single_lang)
        dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.long),
        )

    data_size = len(dataset)
    if data_size == 0:
        raise ValueError("Cannot find best batch size for an empty dataset")

    effective_max = data_size if max_batch_size == -1 else min(max_batch_size, data_size)
    if effective_max < 1:
        raise ValueError(f"max_batch_size must be >= 1 or -1, got {max_batch_size}")

    low = min(min_batch_size, effective_max)
    high = effective_max

    probe_args = {**model_args, "create_dirs": False, "raise_twice": False}
    use_amp = resolved_device.type == "cuda"

    def _test(bs: int) -> float | None:
        loader = DataLoader(dataset, batch_size=bs, shuffle=False)
        nb_batches = len(loader)
        if nb_batches == 0:
            return None

        probe_model: BaseModel | None = None
        try:
            probe_model = model_class(**probe_args).to(resolved_device)
            probe_model.train()
            assert probe_model.optimizer is not None
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            first_src, first_trg = next(iter(loader))
            first_src = first_src.to(resolved_device)
            first_trg = first_trg.to(resolved_device)
            for _ in range(num_warmup):
                probe_model.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=resolved_device.type, enabled=use_amp):
                    loss = probe_model._compute_loss(first_src, first_trg)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(probe_model.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    probe_model.optimizer.step()

            if use_amp:
                torch.cuda.synchronize()
            start = time.perf_counter()
            actual_iters = 0
            for (src, trg), _ in zip(loader, range(num_iters), strict=False):
                src = src.to(resolved_device)
                trg = trg.to(resolved_device)
                probe_model.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=resolved_device.type, enabled=use_amp):
                    loss = probe_model._compute_loss(src, trg)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(probe_model.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    probe_model.optimizer.step()
                actual_iters += 1

            if use_amp:
                torch.cuda.synchronize()
                free, tot = torch.cuda.mem_get_info()
                free_gb = free * BYTES_TO_GB
                usage_gb = (tot - free) * BYTES_TO_GB
                if free_gb < 0.2:
                    raise RuntimeError(
                        f"out of memory: batch size {bs} leaves {free_gb:.2f} GB free (used {usage_gb:.2f} GB)"
                    )

            elapsed = (time.perf_counter() - start) / max(1, actual_iters)
            return elapsed * nb_batches
        finally:
            if probe_model is not None:
                del probe_model
            if use_amp:
                torch.cuda.empty_cache()

    try:
        best_time = _test(low)
        if best_time is None:
            raise RuntimeError(f"Minimum batch size {low} failed")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            raise RuntimeError(f"Even the minimum batch size {low} OOMs") from e
        raise

    while high - low > 1:
        mid = (low + high) // 2
        try:
            t_mid = _test(mid)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                t_mid = None
            else:
                raise

        if t_mid is None or t_mid > best_time:
            high = mid
        else:
            low = mid
            best_time = t_mid

    # Also test upper bound if search converged adjacent to high.
    if high > low:
        try:
            t_high = _test(high)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                t_high = None
            else:
                raise
        if t_high is not None and t_high <= best_time:
            low = high
            best_time = t_high

    logger.info("Selected batch size %d (estimated epoch time %.2fs)", low, best_time)
    return low


def auto_train(
    model_class: type[BaseModel],
    model_args: dict[str, Any],
    num_epochs: int,
    lang_dir: str | Path,
    batch_size: int | None = None,
    min_batch_size: int | None = None,
    max_batch_size: int | None = None,
    eval_every: int | None = None,
    eval_fn: Callable[..., Any] | None = None,
    eval_args: dict[str, Any] | None = None,
    single_lang: bool = False,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float | None = None,
    pretrained_model: BaseModel | None = None,
    work_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> tuple[
    BaseModel,
    Language,
    Language,
    list[float],
    list[Any],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    int,
]:
    """Load data, resolve batch size, instantiate or reuse model, and run training."""
    device = torch.device(model_args.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))

    X_train, X_dev, X_test, y_train, y_dev, y_test, lang_input, lang_output = _load_training_arrays(
        lang_dir, single_lang
    )

    resolved_args = dict(model_args)
    resolved_args["device"] = device
    resolved_args["input_size"] = lang_input.n_tokens
    resolved_args["max_input_length"] = lang_input.max_length
    resolved_args["output_size"] = lang_output.n_tokens
    resolved_args["max_output_length"] = lang_output.max_length
    resolved_args["num_epochs"] = num_epochs
    if work_dir is not None:
        resolved_args["work_dir"] = work_dir
    if config_path is not None:
        resolved_args["config_path"] = config_path

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.long),
    )

    if batch_size is None:
        if min_batch_size is None or max_batch_size is None:
            raise ValueError("Either batch_size or both min_batch_size and max_batch_size must be provided.")
        probe_args = dict(pretrained_model.params) if pretrained_model is not None else dict(resolved_args)
        probe_args["device"] = device
        if work_dir is not None:
            probe_args["work_dir"] = work_dir
        batch_size = find_best_batch_size(
            model_class=pretrained_model.__class__ if pretrained_model is not None else model_class,
            model_args=probe_args,
            lang_dir=lang_dir,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
            device=device,
            single_lang=single_lang,
            dataset=dataset,
        )

    if pretrained_model is not None:
        model = pretrained_model.to(device)
        model.params["num_epochs"] = num_epochs
    else:
        model = model_class(**resolved_args).to(device)

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model, losses, evals = model.do_train(
        device=device,
        dataloader=dataloader,
        num_epochs=num_epochs,
        eval_every=eval_every,
        eval_fn=eval_fn,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_grad_norm=max_grad_norm,
        eval_args={
            **(eval_args or {}),
            "lang_input": lang_input,
            "lang_output": lang_output,
            "model": model,
        },
    )

    return (
        model,
        lang_input,
        lang_output,
        losses,
        evals,
        (X_train, X_dev, X_test, y_train, y_dev, y_test),
        batch_size,
    )
