# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from polars import DataFrame

try:
    from .eval import do_full_eval, get_partial_output, random_predict
    from .Language import Language, read_data, read_data_1_lang
    from .models import BaseModel, models
    from .profiler import profiler_wrapper
    from .train import auto_train
except ImportError:
    from vers_models.eval import do_full_eval, get_partial_output, random_predict
    from vers_models.Language import Language, read_data, read_data_1_lang
    from vers_models.models import BaseModel, models
    from vers_models.profiler import profiler_wrapper
    from vers_models.train import auto_train

logger = logging.getLogger(__name__)


def _decode_tokens(
    pred_tokens: Iterable[str],
    lang_output_obj: Language,
    remove_special_tokens: bool,
) -> str:
    tokens = list(pred_tokens)
    if remove_special_tokens:
        tokens = [t for t in tokens if t not in lang_output_obj.special_tokens]
    return lang_output_obj.sent_uniter(tokens)


def predict_one(
    sentence: str,
    lang_input_obj: Language,
    lang_output_obj: Language,
    model: BaseModel,
    remove_special_tokens: bool = True,
) -> str | None:
    try:
        token_ids = lang_input_obj.encode_sentence(sentence)
    except Exception as e:
        logger.warning("Error processing sentence: %s", e)
        return None

    pred_tokens = model.predict(token_ids, lang_output=lang_output_obj, batch_mode=False)
    return _decode_tokens(pred_tokens, lang_output_obj, remove_special_tokens)  # type: ignore[arg-type]


def predict_batch_sentences(
    sentences: list[str],
    lang_input_obj: Language,
    lang_output_obj: Language,
    model: BaseModel,
    batch_size: int = 64,
    remove_special_tokens: bool = True,
) -> list[str]:
    """Encode and predict a list of sentences in padded batches."""
    if not sentences:
        return []

    effective_bs = max(1, batch_size)
    results: list[str] = []
    for start in range(0, len(sentences), effective_bs):
        chunk = sentences[start : start + effective_bs]
        encoded = [lang_input_obj.encode_sentence(s) for s in chunk]
        max_len = max(len(seq) for seq in encoded)
        padded = [seq + [lang_input_obj.PAD_ID] * (max_len - len(seq)) for seq in encoded]
        batch_tensor = torch.tensor(padded, dtype=torch.long, device=model.device)
        batch_preds = model.predict(batch_tensor, lang_output=lang_output_obj, batch_mode=True)
        for pred_tokens in batch_preds:
            results.append(_decode_tokens(pred_tokens, lang_output_obj, remove_special_tokens))  # type: ignore[arg-type]
    return results


def predict_one_or_many(
    sentence: str | list[str] | None,
    lang_input_obj: Language,
    lang_output_obj: Language,
    model: BaseModel,
    remove_special_tokens: bool = True,
    batch_size: int = 64,
) -> str | list[str] | None:
    if sentence is None:
        return None
    if isinstance(sentence, str):
        return predict_one(
            sentence,
            lang_input_obj,
            lang_output_obj,
            model,
            remove_special_tokens=remove_special_tokens,
        )
    if isinstance(sentence, list):
        if not all(isinstance(s, str) for s in sentence):
            raise ValueError("All elements in the list must be strings")
        return predict_batch_sentences(
            sentence,
            lang_input_obj,
            lang_output_obj,
            model,
            batch_size=batch_size,
            remove_special_tokens=remove_special_tokens,
        )
    raise ValueError("Input must be a string, a list of strings, or None")


def _build_language_dataset(
    lang_input: str,
    lang_name: str,
    lang_root: Path,
    from_lang: str | None,
    single_lang: bool,
    overwrite_lang: bool,
    max_length: int,
    l1_sep: str | list[str] | None,
    l2_sep: str | list[str] | None,
    l1_extra_vocab: list[str] | None,
    l2_extra_vocab: list[str] | None,
) -> None:
    if not lang_input:
        raise ValueError("lang_input must be provided when make_lang is True")
    lang_input_path = Path(lang_input)
    if not lang_input_path.exists():
        raise FileNotFoundError(f"lang_input {lang_input_path} does not exist")

    from_lang_path: Path | None = None
    if from_lang:
        from_lang_path = lang_root / from_lang / "lang.json"
        if not from_lang_path.exists():
            raise FileNotFoundError(f"from_lang path {from_lang_path} does not exist")

    if single_lang:
        extra_vocab = l1_extra_vocab if l1_extra_vocab else None
        X, l1 = Language.read_data_from_json_1_lang(
            lang_input_path,
            max_length=max_length,
            l_sep=l1_sep,
            from_lang=from_lang_path,
            extra_vocab=extra_vocab,
        )
        Language.save_data_1_lang(X, l1, lang_path=lang_root / lang_name, overwrite=overwrite_lang)
        return

    extra_vocab_tuple = (l1_extra_vocab or [], l2_extra_vocab or [])
    if lang_input_path.suffix.lower() == ".json":
        X, y, l1, l2 = Language.read_data_from_json(
            lang_input_path,
            max_length=max_length,
            l1_sep=l1_sep,
            l2_sep=l2_sep,
            from_lang=from_lang_path,
            extra_vocab=extra_vocab_tuple,
        )
    else:
        X, y, l1, l2 = Language.read_data_from_txt(
            lang_input_path,
            max_length=max_length,
            l1_sep=l1_sep,
            l2_sep=l2_sep,
            from_lang=from_lang_path,
            extra_vocab=extra_vocab_tuple,
        )
    Language.save_data(X, y, l1, l2, lang_path=lang_root / lang_name, overwrite=overwrite_lang)


def _run_df_inference(
    df_input: pl.DataFrame,
    input_col: str,
    output_col: str,
    lang_input_obj: Language,
    lang_output_obj: Language,
    model: BaseModel,
    batch_size: int,
    remove_special_tokens: bool,
) -> pl.DataFrame:
    if input_col not in df_input.columns:
        raise ValueError(
            f"The DataFrame must contain the input column `{input_col}` "
            f"(available columns: {', '.join(df_input.columns)})"
        )
    if df_input.height == 0:
        return df_input.with_columns(pl.Series(output_col, [], dtype=pl.String))

    raw_inputs = df_input[input_col].to_list()
    first_non_null = next((item for item in raw_inputs if item is not None), None)

    if first_non_null is None:
        outputs: list[Any] = [None] * len(raw_inputs)
    elif isinstance(first_non_null, str):
        non_null_indices = [idx for idx, item in enumerate(raw_inputs) if isinstance(item, str)]
        non_null_texts = [raw_inputs[idx] for idx in non_null_indices]
        preds = predict_batch_sentences(
            non_null_texts,
            lang_input_obj,
            lang_output_obj,
            model,
            batch_size=batch_size,
            remove_special_tokens=remove_special_tokens,
        )
        outputs = [None] * len(raw_inputs)
        for idx, pred in zip(non_null_indices, preds, strict=True):
            outputs[idx] = pred
    elif isinstance(first_non_null, list):
        outputs = [
            predict_one_or_many(
                item,
                lang_input_obj,
                lang_output_obj,
                model,
                remove_special_tokens=remove_special_tokens,
                batch_size=batch_size,
            )
            for item in raw_inputs
        ]
    else:
        raise ValueError(f"Unsupported input column element type: {type(first_non_null).__name__}")

    return df_input.with_columns(pl.Series(output_col, outputs))


def main(
    do_train: bool = False,
    finetune: bool = False,
    num_epochs: int = 10,
    batch_size: int | None = None,
    min_batch_size: int | None = None,
    max_batch_size: int | None = None,
    lang_input: str = "",
    lang_name: str = "",
    from_lang: str | None = None,
    make_lang: bool = False,
    overwrite_lang: bool = False,
    single_lang: bool = False,
    max_length: int = 1000,
    l1_sep: str | list[str] | None = None,
    l2_sep: str | list[str] | None = None,
    l1_extra_vocab: list[str] | None = None,
    l2_extra_vocab: list[str] | None = None,
    full_eval: bool = False,
    eval_split: str = "dev",
    eval_formats: Iterable[str] = ("parquet",),
    nb_predictions: int = 10,
    model_class: str = "no_attn",
    model_args: dict[str, Any] | None = None,
    datetime_str: str | None = None,
    default_to_latest: bool = True,
    with_profiler: bool = False,
    get_partial_forward: bool = False,
    user_inputs: list[str] | None = None,
    user_df: pl.DataFrame | None = None,
    user_df_input_col: str | None = None,
    output_file_col: str | None = None,
    remove_special_tokens: bool = True,
    work_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    gradient_accumulation_steps: int = 1,
) -> DataFrame | None:
    """Main entry point orchestrating dataset building, training, fine-tuning, evaluation, and inference."""
    if not lang_name:
        raise ValueError("lang_name must be provided")
    if model_class not in models or model_class == "base":
        raise ValueError(f"Unknown model_class {model_class!r}; expected one of {[k for k in models if k != 'base']}")
    if eval_split not in {"dev", "test"}:
        raise ValueError(f"eval_split must be 'dev' or 'test', got {eval_split!r}")

    args_copy = dict(model_args or {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args_copy["lang_name"] = lang_name
    args_copy["device"] = device

    model_class_obj = models[model_class]
    (_, _, lang_root, _, _, logs_root, _, _, _) = model_class_obj.solve_paths(work_dir=work_dir)

    train_func = profiler_wrapper(auto_train, profile_=with_profiler, logs_dir=logs_root)
    full_eval_func = profiler_wrapper(do_full_eval, profile_=with_profiler, logs_dir=logs_root)
    random_eval_func = profiler_wrapper(random_predict, profile_=with_profiler, logs_dir=logs_root)

    if make_lang:
        _build_language_dataset(
            lang_input=lang_input,
            lang_name=lang_name,
            lang_root=lang_root,
            from_lang=from_lang,
            single_lang=single_lang,
            overwrite_lang=overwrite_lang,
            max_length=max_length,
            l1_sep=l1_sep,
            l2_sep=l2_sep,
            l1_extra_vocab=l1_extra_vocab,
            l2_extra_vocab=l2_extra_vocab,
        )

    inference_mode = (user_inputs is not None) or (user_df is not None)
    if make_lang and not (do_train or finetune or inference_mode or full_eval or get_partial_forward or datetime_str):
        return None
    if (do_train or finetune) and inference_mode:
        raise ValueError("Training/fine-tuning and inference modes are mutually exclusive")
    if do_train and finetune:
        raise ValueError("Specify either do_train or finetune, not both")

    resolved_batch_size: int | None = batch_size

    if finetune:
        source_lang_name = from_lang or lang_name
        model, _, _ = model_class_obj.load(
            lang_name=source_lang_name,
            datetime_str=datetime_str,
            default_to_latest=default_to_latest,
            device=device,
            work_dir=work_dir,
        )
        if single_lang:
            target_in = Language.load_language_1_lang(lang_root / lang_name)
            target_out = target_in
        else:
            target_in, target_out = Language.load_languages(lang_root / lang_name)

        if source_lang_name != lang_name:
            if single_lang:
                src_in = Language.load_language_1_lang(lang_root / source_lang_name)
                src_out = src_in
            else:
                src_in, src_out = Language.load_languages(lang_root / source_lang_name)
            model.set_current_languages(src_in, src_out)

        model.finetune(target_in, target_out)
        model.lang = lang_name
        model.params["lang_name"] = lang_name
        model.allocate_new_run_dir(raise_twice=False)

        model, lang_input_obj, lang_output_obj, _, _, splits, resolved_batch_size = train_func(
            model_class=model_class_obj,
            model_args=args_copy,
            num_epochs=num_epochs,
            lang_dir=lang_root / lang_name,
            batch_size=batch_size,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
            single_lang=single_lang,
            gradient_accumulation_steps=gradient_accumulation_steps,
            pretrained_model=model,
            work_dir=work_dir,
            config_path=config_path,
        )
        X_train, X_dev, X_test, y_train, y_dev, y_test = splits
        model.save()
    elif do_train:
        args_copy["pretrained"] = False
        model, lang_input_obj, lang_output_obj, _, _, splits, resolved_batch_size = train_func(
            model_class=model_class_obj,
            model_args=args_copy,
            num_epochs=num_epochs,
            lang_dir=lang_root / lang_name,
            batch_size=batch_size,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
            single_lang=single_lang,
            gradient_accumulation_steps=gradient_accumulation_steps,
            work_dir=work_dir,
            config_path=config_path,
        )
        X_train, X_dev, X_test, y_train, y_dev, y_test = splits
        model.save()
    else:
        model, _, _ = model_class_obj.load(
            lang_name=lang_name,
            datetime_str=datetime_str,
            default_to_latest=default_to_latest,
            device=device,
            work_dir=work_dir,
        )
        if inference_mode:
            if single_lang:
                lang_input_obj = Language.load_language_1_lang(lang_root / lang_name)
                lang_output_obj = lang_input_obj
            else:
                lang_input_obj, lang_output_obj = Language.load_languages(lang_root / lang_name)
            df_input = user_df if user_df is not None else pl.DataFrame({"input": user_inputs})
            return _run_df_inference(
                df_input=df_input,
                input_col=user_df_input_col or "input",
                output_col=output_file_col or "output",
                lang_input_obj=lang_input_obj,
                lang_output_obj=lang_output_obj,
                model=model,
                batch_size=batch_size or 64,
                remove_special_tokens=remove_special_tokens,
            )

        if single_lang:
            X_train, X_dev, X_test, lang_input_obj = read_data_1_lang(lang_root / lang_name)
            y_train, y_dev, y_test, lang_output_obj = X_train, X_dev, X_test, lang_input_obj
        else:
            X_train, X_dev, X_test, y_train, y_dev, y_test, lang_input_obj, lang_output_obj = read_data(
                lang_path=lang_root / lang_name
            )

    eval_X, eval_y = (X_dev, y_dev) if eval_split == "dev" else (X_test, y_test)
    eval_bs = resolved_batch_size or 64

    if full_eval:
        full_eval_func(
            eval_X,
            eval_y,
            lang_input_obj,
            lang_output_obj,
            model,
            eval_bs,
            formats=eval_formats,
        )
    else:
        random_eval_func(
            eval_X,
            eval_y,
            lang_input_obj,
            lang_output_obj,
            model,
            eval_bs,
            nb_predictions=nb_predictions,
        )

    if get_partial_forward:
        get_partial_output(
            model,
            np.concatenate((X_train, X_dev)),
            np.concatenate((y_train, y_dev)),
            eval_bs,
        )

    return None
