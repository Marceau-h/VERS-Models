# SPDX-FileCopyrightText: 2028-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
from time import perf_counter_ns as ns
from argparse import ArgumentParser

import torch

from src.Language import Language, read_data
from src.eval import random_predict, do_full_eval
from src.models import models
from src.train import auto_train


def main(
        do_train: bool = False,
        num_epochs: int = 10,
        batch_size: int = 2048,

        lang_input: str = "",
        lang_name: str = "",
        make_lang: bool = False,
        overwrite_lang: bool = False,

        full_eval: bool = False,
        nb_predictions: int = 10,

        model_class: str = "S2SNoAttn",
        model_args: dict = None,

        datetime_str: str = None,
        default_to_latest: bool = True,
):
    assert lang_name, "lang_name must be provided"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_args["lang_name"] = lang_name
    model_args["device"] = device

    model_class = models[model_class]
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
    ) = model_class.solve_paths()

    if make_lang:
        assert lang_input, "lang_input must be provided when make_lang is True"
        lang_input = Path(lang_input)
        assert lang_input.exists(), f"lang_input {lang_input} does not exist"

        if lang_input.suffix == ".json":
            X, y, l1, l2 = Language.read_data_from_json(lang_input)
        else:
            X, y, l1, l2 = Language.read_data_from_txt(lang_input)

        Language.save_data(X, y, l1, l2, lang_path=lang_root / lang_name, overwrite=overwrite_lang)

    if do_train:
        model_args["pretrained"] = False
        (
            model,
            lang_input,
            lang_output,
            losses,
            evals,
            (X_train, X_test, y_train, y_test),
        ) = auto_train(
            model_class=model_class,
            model_args=model_args,
            batch_size=batch_size,
            num_epochs=num_epochs,
            lang_dir=lang_root / lang_name,
        )

        model.save()

    else:
        model, state, old_vocab_size = model_class.load(datetime_str, default_to_latest, device)

        X_train, X_test, y_train, y_test, lang_input, lang_output = read_data(lang_path=lang_root / lang_name)
        print("Model, data, and parameters loaded successfully")

    random_predict(X_test, y_test, lang_input, lang_output, model, device=device, nb_predictions=nb_predictions)

    if full_eval:
        do_full_eval(X_test, y_test, lang_input, lang_output, model, device=device)


def pretty_time(ns: int) -> str:
    """Convert nanoseconds to a pretty string representation of time"""
    ns = ns // 1_000_000
    ms = ns % 1_000
    ns //= 1_000
    s = ns % 60
    ns //= 60
    m = ns % 60
    ns //= 60
    h = ns
    return f"{h}h {m}m {s}s {ms}ms"


if __name__ == '__main__':

    parser = ArgumentParser()

    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")

    parser.add_argument("--lang_input", type=str, default="", help="Path to the input language data")
    parser.add_argument("--lang_name", type=str, default="", help="Name of the language data")
    parser.add_argument("--make_lang", action="store_true", help="Make language data")
    parser.add_argument("--overwrite_lang", action="store_true", help="Overwrite existing language data if it exists")

    parser.add_argument("--full_eval", action="store_true", help="Run full evaluation")
    parser.add_argument("--nb_predictions", type=int, default=10, help="Number of predictions to make")

    parser.add_argument("--model_class", type=str, default="no_attn", help="Model class to use")

    parser.add_argument("--datetime_str", type=str, default=None, help="Datetime string for loading the model")
    parser.add_argument("--default_to_latest", action="store_true",
                        help="Use the latest model if datetime_str is not provided")

    parsed, unknown = parser.parse_known_args()
    print("Parsed arguments:", parsed)
    print("Unknown arguments:", unknown)
    start_time = ns()

    model_args = {}
    for arg in unknown:
        if arg.startswith("--"):
            key, value = arg[2:].split("=")
            model_args[key] = value

    for key, value in model_args.items():
        if value.isdigit():
            model_args[key] = int(value)
        else:
            try:
                model_args[key] = float(value)
            except ValueError:
                pass

    print("Model arguments:", model_args)
    print("Parsed arguments:", parsed)

    main(
        do_train=parsed.train,
        num_epochs=parsed.num_epochs,
        batch_size=parsed.batch_size,
        lang_input=parsed.lang_input,
        lang_name=parsed.lang_name,
        make_lang=parsed.make_lang,
        overwrite_lang=parsed.overwrite_lang,
        full_eval=parsed.full_eval,
        nb_predictions=parsed.nb_predictions,
        model_class=parsed.model_class,
        model_args=model_args,
        datetime_str=parsed.datetime_str,
        default_to_latest=parsed.default_to_latest
    )
    print(f"Done ! Took {pretty_time(ns() - start_time)}")
