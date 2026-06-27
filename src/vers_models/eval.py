# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from random import sample
from statistics import mean
from typing import Any

import numpy as np
import polars as pl
import torch
from jiwer import process_words, visualize_alignment
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm.auto import tqdm

try:
    from .Language import Language
    from .models import BaseModel
except ImportError:
    from vers_models.Language import Language
    from vers_models.models import BaseModel

try:
    import cowsay
except ImportError:
    cowsay = None

logger = logging.getLogger(__name__)
multi_stars = re.compile(r"\*+")
VALID_EVAL_FORMATS = {"parquet", "csv", "json", "ndjson"}


def dont(x: list[list[str]]) -> list[list[str]]:
    return x


def align_words(ref: list[str], hyp: list[str]) -> tuple[str | None, float]:
    if ref == hyp:
        return None, 0.0
    if not ref:
        return None, float(len(hyp) > 0)

    computed = process_words([ref], [hyp], dont, dont)  # type: ignore[arg-type, list-item]
    alignment = visualize_alignment(computed, show_measures=False)
    lines = multi_stars.sub("@", alignment).split("\n")
    ref_line = next((line[5:] for line in lines if line.startswith("REF: ")), None)
    hyp_line = next((line[5:] for line in lines if line.startswith("HYP: ")), None)
    formatted = f"{ref_line}\n{hyp_line}".replace(" ", " | ") if ref_line is not None and hyp_line is not None else None
    return formatted, float(computed.wer)


def _pad_sequences(sequences: list[Any], pad_id: int) -> list[list[int]]:
    max_len = max(len(seq) for seq in sequences)
    return [list(seq) + [pad_id] * (max_len - len(seq)) for seq in sequences]


def predict(
    model: BaseModel,
    input_sentence: torch.Tensor | list[Any] | np.ndarray,
    lang_input: Language,
    lang_output: Language,
) -> tuple[Any, Any]:
    """Run single or batched prediction while sanitizing OOV token IDs."""
    if isinstance(input_sentence, np.ndarray):
        input_sentence = torch.from_numpy(input_sentence)

    if torch.is_tensor(input_sentence) and input_sentence.dim() == 1:
        cleaned = model.handle_unknown_tokens(input_sentence, lang_input)
        single_inp = [lang_input.itoken(int(token)) for token in cleaned.tolist() if int(token) != lang_input.PAD_ID]
        single_pred = model.predict(cleaned, lang_output=lang_output, batch_mode=False)
        return single_inp, single_pred

    if torch.is_tensor(input_sentence) and input_sentence.dim() > 1:
        batch = model.handle_unknown_tokens(input_sentence, lang_input)
        batch_inp = lang_input.index2token_sent(batch)
        batch_pred = model.predict(batch, lang_output=lang_output, batch_mode=True)
        return batch_inp, batch_pred

    if isinstance(input_sentence, list) and input_sentence and isinstance(input_sentence[0], (list, tuple, np.ndarray)):
        padded = _pad_sequences(input_sentence, lang_input.PAD_ID)
        batch = torch.tensor(padded, dtype=torch.long, device=model.device)
        batch = model.handle_unknown_tokens(batch, lang_input)
        batch_inp = lang_input.index2token_sent(batch)
        batch_pred = model.predict(batch, lang_output=lang_output, batch_mode=True)
        return batch_inp, batch_pred

    cleaned = model.handle_unknown_tokens(input_sentence, lang_input)
    single_inp = [lang_input.itoken(int(token)) for token in cleaned.tolist() if int(token) != lang_input.PAD_ID]
    single_pred = model.predict(cleaned, lang_output=lang_output, batch_mode=False)
    return single_inp, single_pred


def do_one_sent(
    model: BaseModel,
    sentence: str,
    lang_input: Language,
    lang_output: Language,
) -> tuple[list[str], list[str]]:
    input_sentence = lang_input.encode_sentence(sentence)
    input_sentence_lst, predicted_output_lst = predict(model, input_sentence, lang_input, lang_output)

    clean_pred = [tok for tok in predicted_output_lst if tok not in lang_output.special_tokens]
    line1 = f"Input sentence: {sentence}"
    line2 = f"Predicted output: {lang_output.sent_uniter(clean_pred)}"
    max_len = max(len(line1), len(line2))
    txt = f"{line1:^{max_len}}\n{line2:^{max_len}}"

    if cowsay is not None:
        cowsay.tux(txt)
    else:
        print(f"{line1}\n{line2}")

    return input_sentence_lst, predicted_output_lst


def eval_numbers(
    target: list[str],
    predicted: list[str],
    lang_output: Language,
) -> tuple[int | None, int | None, float | None, bool | None, bool | None]:
    """Evaluate integer-valued token sequences (such as syllable counts)."""
    special = lang_output.special_tokens
    target_clean = [token for token in target if token not in special]
    pred_clean = [token for token in predicted if token not in special]

    if not target_clean:
        return None, None, None, None, None

    try:
        target_nums = [int(token) for token in target_clean]
        pred_nums = [int(token) for token in pred_clean]
    except ValueError:
        return None, None, None, None, None

    if target_nums == pred_nums:
        return 0, 0, 0.0, True, True

    sum_diff = sum(target_nums) - sum(pred_nums)
    len_diff = len(target_nums) - len(pred_nums)
    mean_diff = sum_diff / len(target_nums)

    diffs = [t - p for t, p in zip(target_nums, pred_nums, strict=False)]
    same_diff = bool(diffs) and all(d == diffs[0] for d in diffs)
    same_diff_same_len = same_diff and (len_diff == 0)

    return sum_diff, len_diff, mean_diff, same_diff, same_diff_same_len


def core_eval(
    X_test: np.ndarray,
    y_test: np.ndarray,
    lang_input: Language,
    lang_output: Language,
    model: BaseModel,
    batch_size: int | None = 64,
    nb_predictions: int | None = None,
    do_print: bool = True,
) -> list[tuple[Any, ...]]:
    """Run batched inference over X_test and compute per-sample metrics."""
    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Cannot evaluate on an empty dataset")

    effective_bs = batch_size if batch_size is not None and batch_size > 0 else 64
    dataset = TensorDataset(torch.tensor(X_test, dtype=torch.long), torch.tensor(y_test, dtype=torch.long))
    if nb_predictions is None:
        eval_dataset: TensorDataset | Subset[tuple[torch.Tensor, ...]] = dataset
    elif isinstance(nb_predictions, int) and nb_predictions > 0:
        indices = sample(list(range(len(X_test))), min(nb_predictions, len(X_test)))
        eval_dataset = Subset(dataset, indices)
    else:
        raise ValueError("nb_predictions must be a positive integer or None")

    dataloader = DataLoader(
        eval_dataset,
        batch_size=effective_bs,
        shuffle=False,
        pin_memory=(model.device.type == "cuda"),
    )
    pbar = tqdm(dataloader, desc="Evaluating", unit="batch") if do_print else dataloader

    model.eval()
    res: list[tuple[Any, ...]] = []
    with torch.inference_mode():
        for input_tensor, target_tensor in pbar:
            input_tensor = input_tensor.to(model.device, non_blocking=True)
            target_tensor = target_tensor.to(model.device, non_blocking=True)
            input_lsts, pred_lsts = predict(model, input_tensor, lang_input, lang_output)
            target_lsts = lang_output.index2token_sent(target_tensor)
            for inp, tgt, pred in zip(input_lsts, target_lsts, pred_lsts, strict=True):
                exact_match = tgt == pred
                sum_diff, len_diff, mean_diff, same_diff, same_diff_same_len = eval_numbers(tgt, pred, lang_output)
                aligned, wer = align_words(tgt, pred)
                res.append(
                    (inp, tgt, pred, aligned, exact_match, wer, sum_diff, len_diff, mean_diff, same_diff, same_diff_same_len)
                )
    return res


def _strip_special(tokens: list[str], lang: Language) -> list[str]:
    return [tok for tok in tokens if tok not in lang.special_tokens]


def random_predict(
    X_test: np.ndarray,
    y_test: np.ndarray,
    lang_input: Language,
    lang_output: Language,
    model: BaseModel,
    batch_size: int | None = 64,
    print_output: bool = True,
    nb_predictions: int = 10,
) -> list[tuple[Any, ...]]:
    """Sample and print qualitative predictions from X_test."""
    res = core_eval(
        X_test,
        y_test,
        lang_input,
        lang_output,
        model,
        batch_size=batch_size,
        nb_predictions=nb_predictions,
        do_print=print_output,
    )

    if print_output:
        for (
            input_sentence_lst,
            target_output_lst,
            predicted_output_lst,
            aligned,
            exact_match,
            wer,
            sum_diff,
            len_diff,
            mean_diff,
            same_diff,
            same_diff_same_len,
        ) in res:
            inp_clean = _strip_special(input_sentence_lst, lang_input)
            tgt_clean = _strip_special(target_output_lst, lang_output)
            pred_clean = _strip_special(predicted_output_lst, lang_output)
            print(
                f"\nLengths (content) - Input: {len(inp_clean)}, Target: {len(tgt_clean)}, Predicted: {len(pred_clean)}\n"
                f"Input sentence: {lang_input.sent_uniter(inp_clean)}\n"
                f"Target output: {' | '.join(target_output_lst)}\n"
                f"Predicted output: {' | '.join(predicted_output_lst)}\n"
                f"Alignment:\n{aligned}\n"
                f"Exact match: {exact_match}\n"
                f"WER: {wer:.2f}\n"
                f"Sum diff: {sum_diff}\n"
                f"Len diff: {len_diff}\n"
                f"Mean diff: {mean_diff}\n"
                f"Same diff: {same_diff}\n"
                f"Same diff same len: {same_diff_same_len}\n"
            )
        if len(res) > 1:
            print(f"Mean exact match ratio: {mean(r[4] for r in res):.3f}")
            print(f"Mean WER: {mean(r[5] for r in res):.3f}")
            if all(r[6] is not None for r in res):
                print(f"Mean sum diff (signed / abs): {mean(r[6] for r in res):.3f} / {mean(abs(r[6]) for r in res):.3f}")
                print(f"Mean len diff (signed / abs): {mean(r[7] for r in res):.3f} / {mean(abs(r[7]) for r in res):.3f}")
                print(f"Mean mean diff (signed / abs): {mean(r[8] for r in res):.3f} / {mean(abs(r[8]) for r in res):.3f}")
                print(f"Same diff ratio: {mean(r[9] for r in res):.3f}")
                print(f"Same diff same len ratio: {mean(r[10] for r in res):.3f}")

    return res


def evaluate(
    X_test: np.ndarray,
    y_test: np.ndarray,
    lang_input: Language,
    lang_output: Language,
    model: BaseModel,
    batch_size: int | None = 64,
    do_print: bool = True,
) -> tuple[list[tuple[Any, ...]], float, float, list[dict[str, Any]]]:
    """Evaluate all samples in X_test and return aggregate metrics and per-sample records."""
    res = core_eval(
        X_test,
        y_test,
        lang_input,
        lang_output,
        model,
        batch_size=batch_size,
        nb_predictions=None,
        do_print=do_print,
    )
    if not res:
        raise ValueError("No evaluation results produced")

    exact_match = float(mean(r[4] for r in res))
    wer_score = float(mean(r[5] for r in res))
    num_mode = all(r[6] is not None for r in res)

    signed_sum_diff: float | None = None
    signed_len_diff: float | None = None
    signed_mean_diff: float | None = None
    abs_sum_diff: float | None = None
    abs_len_diff: float | None = None
    abs_mean_diff: float | None = None
    same_diff: float | None = None
    same_diff_same_len: float | None = None

    if num_mode:
        signed_sum_diff = float(mean(r[6] for r in res))
        signed_len_diff = float(mean(r[7] for r in res))
        signed_mean_diff = float(mean(r[8] for r in res))
        abs_sum_diff = float(mean(abs(r[6]) for r in res))
        abs_len_diff = float(mean(abs(r[7]) for r in res))
        abs_mean_diff = float(mean(abs(r[8]) for r in res))
        same_diff = float(mean(r[9] for r in res))
        same_diff_same_len = float(mean(r[10] for r in res))

    if do_print:
        print(f"Exact match ratio: {exact_match:.3f}\nMean WER: {wer_score:.3f}")
        if num_mode:
            print(
                f"Mean sum diff (signed / abs): {signed_sum_diff:.3f} / {abs_sum_diff:.3f}\n"
                f"Mean len diff (signed / abs): {signed_len_diff:.3f} / {abs_len_diff:.3f}\n"
                f"Mean mean diff (signed / abs): {signed_mean_diff:.3f} / {abs_mean_diff:.3f}\n"
                f"Same diff ratio: {same_diff:.3f}\n"
                f"Same diff same len ratio: {same_diff_same_len:.3f}"
            )

    res_for_save = [
        {
            "input": lang_input.sent_uniter(_strip_special(r[0], lang_input)),
            "target": " | ".join(r[1]),
            "predicted": " | ".join(r[2]),
            "alignment": r[3],
            "target_length": len(_strip_special(r[1], lang_output)),
            "predicted_length": len(_strip_special(r[2], lang_output)),
            "exact_match": r[4],
            "wer": r[5],
            "sum_diff": r[6],
            "len_diff": r[7],
            "mean_diff": r[8],
            "same_diff": r[9],
            "same_diff_same_len": r[10],
        }
        for r in res
    ]

    return res, exact_match, wer_score, res_for_save


def do_full_eval(
    X_test: np.ndarray,
    y_test: np.ndarray,
    lang_input: Language,
    lang_output: Language,
    model: BaseModel,
    batch_size: int | None = 64,
    formats: Iterable[str] = ("parquet",),
) -> pl.DataFrame:
    """Run full evaluation and export results (Parquet by default)."""
    requested_formats = [fmt.lower().lstrip(".") for fmt in formats]
    if not requested_formats:
        raise ValueError("At least one evaluation output format must be specified")
    unknown_formats = set(requested_formats) - VALID_EVAL_FORMATS
    if unknown_formats:
        raise ValueError(f"Unsupported evaluation format(s): {sorted(unknown_formats)}")

    _, _, _, res_for_save = evaluate(X_test, y_test, lang_input, lang_output, model, batch_size=batch_size)

    schema_overrides = {"alignment": pl.String}
    df = pl.DataFrame(res_for_save, schema_overrides=schema_overrides, infer_schema_length=10_000_000)

    numeric_cols = ["sum_diff", "len_diff", "mean_diff", "same_diff", "same_diff_same_len"]
    if all(df[col].null_count() == df.height for col in numeric_cols if col in df.columns):
        df = df.drop([col for col in numeric_cols if col in df.columns])

    model.eval_dir.mkdir(parents=True, exist_ok=True)
    for fmt in requested_formats:
        out_path = model.eval_path.with_suffix(f".{fmt}")
        if fmt == "parquet":
            df.write_parquet(out_path)
        elif fmt == "csv":
            df.write_csv(out_path)
        elif fmt == "json":
            df.write_json(out_path)
        elif fmt == "ndjson":
            df.write_ndjson(out_path)

    return df


def get_partial_output(
    model: BaseModel,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int | None = 64,
    convenience: bool = True,
) -> Path:
    """Extract encoder latent representations into a memmapped .npy file."""
    if len(X) == 0:
        raise ValueError("Cannot compute partial output on an empty dataset")

    effective_bs = batch_size if batch_size is not None and batch_size > 0 else 64
    model.eval()

    X_tensor = torch.tensor(X, dtype=torch.long)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=effective_bs, shuffle=False)

    n_samples = len(X)
    start_idx = 0
    memmap: np.memmap | None = None

    model.latent_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for (batch_cpu,) in tqdm(loader, desc="Computing latent representations", unit="batch"):
            src = batch_cpu.to(model.device)
            encoder_output = model.partial_forward(src)
            arr = encoder_output.detach().cpu().numpy()
            if memmap is None:
                memmap = open_memmap(
                    str(model.latent_path),
                    mode="w+",
                    dtype=arr.dtype,
                    shape=(n_samples, arr.shape[1], arr.shape[2]),
                )
            end_idx = start_idx + arr.shape[0]
            memmap[start_idx:end_idx] = arr
            start_idx = end_idx

    assert memmap is not None
    memmap.flush()
    logger.info("Latent representations (%s) saved to %s", memmap.shape, model.latent_path)

    if convenience:
        np.save(model.latent_path.parent / f"{model.latent_path.stem}_X.npy", X)
        np.save(model.latent_path.parent / f"{model.latent_path.stem}_y.npy", y)

    return model.latent_path
