# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import select
import sys
from argparse import ArgumentParser, BooleanOptionalAction
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from time import perf_counter_ns as ns
from typing import Any

import polars as pl

try:
    from .__about__ import __version__
    from .models import models
except ImportError:
    from vers_models.__about__ import __version__
    from vers_models.models import models


class TYPES_N_FUNC(Enum):
    """Supported tabular/structured file formats for batch CLI inference."""

    CSV = "csv"
    TSV = "tsv"
    JSON = "json"
    JSONL = "jsonl"
    PARQUET = "parquet"
    UNKNOWN = "unknown"

    @staticmethod
    def from_str(label: str) -> "TYPES_N_FUNC":
        cleaned = label.lower().lstrip(".")
        if cleaned == "csv":
            return TYPES_N_FUNC.CSV
        if cleaned == "tsv":
            return TYPES_N_FUNC.TSV
        if cleaned == "json":
            return TYPES_N_FUNC.JSON
        if cleaned in {"jsonl", "ndjson"}:
            return TYPES_N_FUNC.JSONL
        if cleaned == "parquet":
            return TYPES_N_FUNC.PARQUET
        return TYPES_N_FUNC.UNKNOWN

    def as_suffix(self) -> str:
        if self is TYPES_N_FUNC.UNKNOWN:
            raise ValueError("UNKNOWN type has no file suffix")
        return f".{self.value}"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.value == TYPES_N_FUNC.from_str(other).value
        if isinstance(other, TYPES_N_FUNC):
            return self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.value)


def read_input(input_path: Path) -> tuple[pl.DataFrame, TYPES_N_FUNC]:
    type_ = TYPES_N_FUNC.from_str(input_path.suffix)
    if type_ == TYPES_N_FUNC.CSV:
        return pl.read_csv(input_path), type_
    if type_ == TYPES_N_FUNC.TSV:
        return pl.read_csv(input_path, separator="\t"), type_
    if type_ == TYPES_N_FUNC.JSON:
        return pl.read_json(input_path), type_
    if type_ == TYPES_N_FUNC.JSONL:
        return pl.read_ndjson(input_path), type_
    if type_ == TYPES_N_FUNC.PARQUET:
        return pl.read_parquet(input_path), type_
    raise ValueError(f"Unsupported input file extension: {input_path.suffix!r}")


def infer_output_type(output_path: Path, fallback: TYPES_N_FUNC | None = None) -> TYPES_N_FUNC:
    """Determine output format from output_path suffix, falling back to input format or Parquet."""
    if output_path.suffix:
        inferred = TYPES_N_FUNC.from_str(output_path.suffix)
        if inferred == TYPES_N_FUNC.UNKNOWN:
            raise ValueError(f"Unsupported output file extension: {output_path.suffix!r}")
        return inferred
    if fallback is not None and fallback != TYPES_N_FUNC.UNKNOWN:
        return fallback
    return TYPES_N_FUNC.PARQUET


def write_output(df: pl.DataFrame, output_path: Path, type_: TYPES_N_FUNC) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if type_ == TYPES_N_FUNC.CSV:
        df.write_csv(output_path)
    elif type_ == TYPES_N_FUNC.TSV:
        df.write_csv(output_path, separator="\t")
    elif type_ == TYPES_N_FUNC.JSON:
        df.write_json(output_path)
    elif type_ == TYPES_N_FUNC.JSONL:
        df.write_ndjson(output_path)
    elif type_ == TYPES_N_FUNC.PARQUET:
        df.write_parquet(output_path)
    else:
        raise ValueError(f"Unsupported output type: {type_}")


def _prompt_user(what: str = "input") -> str:
    prompt = f"No {what} provided. Please enter your {what} (end with an empty line):"
    print(prompt)
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _read_nonblocking_stdin() -> str:
    if sys.stdin.isatty():
        return ""
    try:
        fileno = sys.stdin.fileno()
        ready, _, _ = select.select([fileno], [], [], 0)
        return sys.stdin.read() if ready else ""
    except (OSError, ValueError, AttributeError):
        return sys.stdin.read()


def prompt_user(
    inputs: Iterable[str | None],
    what: str = "input",
    use_stdin: bool = True,
) -> list[str]:
    """Resolve direct CLI strings, stdin input, or interactive tty input."""
    collected: list[str] = []
    stdin_consumed = not use_stdin
    for item in inputs:
        if item == "-" or item is None:
            if not stdin_consumed:
                stdin_text = _read_nonblocking_stdin()
                stdin_consumed = True
            else:
                stdin_text = ""

            stdin_text = stdin_text.strip()
            if not stdin_text:
                if sys.stdin.isatty():
                    stdin_text = _prompt_user(what)
                    if not stdin_text:
                        raise ValueError(f"No {what} provided interactively.")
                elif use_stdin:
                    raise ValueError(f"No {what} provided from args or stdin and unable to prompt interactively.")
                else:
                    raise ValueError(f"No {what} provided from args and unable to prompt interactively.")

            collected.extend([line for line in stdin_text.splitlines() if line.strip()])
        else:
            collected.append(item)

    return collected


def read_vocab_from_file(file: str | Path, lang_code: str) -> list[str]:
    """Read extra vocabulary tokens from a newline-delimited .txt or .json file."""
    file_path = Path(file)
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist")
    if not file_path.is_file():
        raise ValueError(f"Path {file_path} is not a file")
    if lang_code not in {"l1", "l2"}:
        raise ValueError(f"Language code {lang_code!r} is unknown (expected 'l1' or 'l2')")

    match file_path.suffix.lower():
        case ".txt":
            with file_path.open(mode="r", encoding="utf-8") as f:
                return [line.rstrip("\r\n") for line in f if line.rstrip("\r\n")]
        case ".json":
            with file_path.open(mode="r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                if lang_code not in data:
                    raise KeyError(f"Language code {lang_code!r} is not present in {file_path}")
                data = data[lang_code]
            if not isinstance(data, list) or not all(isinstance(tok, str) for tok in data):
                raise ValueError(f"Expected a list of strings for {lang_code!r} in {file_path}")
            return data
        case _:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")


def _parse_scalar(raw: str) -> Any:
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_model_args(unknown: list[str]) -> dict[str, Any]:
    """Parse dynamic `--key=value` and `--key value` model hyperparameter overrides."""
    model_args: dict[str, Any] = {}
    i = 0
    while i < len(unknown):
        arg = unknown[i]
        if not arg.startswith("--"):
            raise ValueError(f"Unknown argument format: {arg!r}")
        body = arg[2:]
        if "=" in body:
            key, raw_val = body.split("=", 1)
            i += 1
        else:
            key = body
            if i + 1 >= len(unknown) or unknown[i + 1].startswith("--"):
                raise ValueError(f"Missing value for argument --{key}")
            raw_val = unknown[i + 1]
            i += 2

        if not key:
            raise ValueError(f"Empty option name in {arg!r}")
        model_args[key] = _parse_scalar(raw_val)
    return model_args


def pretty_time(elapsed_ns: int) -> str:
    total_ms = elapsed_ns // 1_000_000
    ms = total_ms % 1_000
    total_s = total_ms // 1_000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}h {m}m {s}s {ms}ms"


def main(*args: Any, **kwargs: Any) -> pl.DataFrame | None:
    try:
        from .main import main as _main
    except ImportError:
        from vers_models.main import main as _main
    return _main(*args, **kwargs)


def list_models() -> str:
    return "Available models:\n\t" + "\n\t".join(
        f"{name} -> {model.__name__}"
        for name, model in models.items()
        if name != "base"
    )


def build_parser() -> ArgumentParser:
    available_models = [name for name in models if name != "base"]
    parser = ArgumentParser()

    parser.add_argument("--train", action="store_true", help="Train a new model")
    parser.add_argument("--finetune", action="store_true", help="Fine-tune an existing model")
    parser.add_argument("--num_epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, help="Fixed batch size (skips batch size search)")
    parser.add_argument("--min_batch_size", type=int, help="Minimum batch size for search")
    parser.add_argument("--max_batch_size", type=int, help="Maximum batch size for search")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (default: 1)",
    )

    parser.add_argument("--lang_input", type=str, default="", help="Path to input language file")
    parser.add_argument("--lang_name", type=str, default=None, help="Name of the language dataset")
    parser.add_argument(
        "--from_lang",
        type=str,
        default=None,
        help="Base language name to extend (--make_lang) or source checkpoint language (--finetune)",
    )
    parser.add_argument("--make_lang", action="store_true", help="Build and save language dataset")
    parser.add_argument("--overwrite_lang", action="store_true", help="Overwrite existing language dataset")
    parser.add_argument("--max_length", type=int, default=1000, help="Maximum token sequence length")
    parser.add_argument("--l1_sep", type=str, default=None, action="append", help="Separator(s) for language 1")
    parser.add_argument("--l2_sep", type=str, default=None, action="append", help="Separator(s) for language 2")
    parser.add_argument(
        "--l1_extra_vocab",
        type=str,
        action="append",
        default=None,
        help="Extra vocabulary tokens for language 1",
    )
    parser.add_argument(
        "--l1_extra_vocab_file",
        type=str,
        default=None,
        help="Path to .txt or .json extra vocabulary for language 1",
    )
    parser.add_argument(
        "--l2_extra_vocab",
        type=str,
        action="append",
        default=None,
        help="Extra vocabulary tokens for language 2",
    )
    parser.add_argument(
        "--l2_extra_vocab_file",
        type=str,
        default=None,
        help="Path to .txt or .json extra vocabulary for language 2",
    )

    parser.add_argument("--full_eval", action="store_true", help="Run full dataset evaluation")
    parser.add_argument(
        "--eval_split",
        type=str,
        choices=["dev", "test"],
        default="dev",
        help="Dataset split to evaluate (default: dev)",
    )
    parser.add_argument(
        "--eval_formats",
        nargs="+",
        choices=["parquet", "csv", "json", "ndjson"],
        default=["parquet"],
        help="Output format(s) for --full_eval (default: parquet)",
    )
    parser.add_argument("--nb_predictions", type=int, default=10, help="Number of sample predictions")

    parser.add_argument("--model_class", type=str, choices=available_models, default=None, help="Model class to use")
    parser.add_argument(
        "--model_help",
        type=str,
        choices=available_models,
        default=None,
        help="Show hyperparameter options for a model class and exit",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom model JSON config file")
    parser.add_argument("--work_dir", type=str, default=None, help="Workspace root directory (overrides VERS_ROOT)")
    parser.add_argument("--datetime_str", type=str, default=None, help="Checkpoint timestamp to load")
    parser.add_argument(
        "--default_to_latest",
        action=BooleanOptionalAction,
        default=True,
        help="Load the latest compatible checkpoint if --datetime_str is omitted",
    )

    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}", help="Show version")
    parser.add_argument("--list_models", action="version", version=list_models(), help="List available models")
    parser.add_argument("--with_profiler", action="store_true", help="Enable torch.profiler tracing")
    parser.add_argument("--single_lang", action="store_true", help="Use single-language autoencoder mode")
    parser.add_argument(
        "--get_partial_forward",
        action="store_true",
        help="Export encoder latent representations after evaluation",
    )

    parser.add_argument(
        "--input",
        action="append",
        nargs="?",
        const="-",
        help="Direct input text (repeatable) or '-' / bare flag for stdin/tty prompt",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Input file (CSV, TSV, JSON, JSONL/NDJSON, or Parquet) for batch inference",
    )
    parser.add_argument(
        "--input_file_col",
        type=str,
        default="input",
        help="Column name containing inputs (default: 'input')",
    )
    parser.add_argument("--output_file", type=str, default=None, help="Output file path (otherwise stdout)")
    parser.add_argument(
        "--output_file_col",
        type=str,
        default="output",
        help="Column name for predictions (default: 'output')",
    )
    return parser


def cli(argv: list[str] | None = None) -> None:
    parser = build_parser()
    parsed, unknown = parser.parse_known_args(argv)

    if parsed.model_help is not None:
        print(models[parsed.model_help].format_model_help())
        return

    if not parsed.lang_name:
        parser.error("--lang_name is required")
    standalone_make_lang = parsed.make_lang and not (
        parsed.train
        or parsed.finetune
        or parsed.full_eval
        or parsed.get_partial_forward
        or parsed.datetime_str
        or parsed.input is not None
        or parsed.input_file is not None
    )
    if not parsed.model_class and not standalone_make_lang:
        parser.error("--model_class is required")

    if parsed.train and parsed.finetune:
        parser.error("--train and --finetune are mutually exclusive")

    if parsed.train or parsed.finetune:
        if parsed.num_epochs is None:
            parser.error("--num_epochs must be specified when training or fine-tuning")
        if parsed.batch_size is None and (parsed.min_batch_size is None or parsed.max_batch_size is None):
            parser.error("Specify --batch_size or both --min_batch_size and --max_batch_size")

    inference_requested = parsed.input_file is not None or parsed.input is not None
    if inference_requested and (parsed.train or parsed.finetune):
        parser.error("Cannot combine training/fine-tuning with inference (--input / --input_file)")

    if parsed.input_file is not None and parsed.input is not None:
        parser.error("Cannot use both --input_file and --input simultaneously")

    model_args = parse_model_args(unknown)

    user_df: pl.DataFrame | None = None
    input_file_type: TYPES_N_FUNC | None = None
    if parsed.input_file is not None:
        input_path = Path(parsed.input_file)
        if not input_path.exists():
            parser.error(f"Input file {input_path} does not exist")
        user_df, input_file_type = read_input(input_path)
        if user_df.height == 0:
            parser.error("The input file is empty")
        if parsed.input_file_col not in user_df.columns:
            parser.error(
                f"Column {parsed.input_file_col!r} not found in {input_path}. "
                f"Available columns: {', '.join(user_df.columns)}"
            )
    elif parsed.input is not None:
        collected = prompt_user(parsed.input, "input", use_stdin=True)
        user_df = pl.DataFrame({parsed.input_file_col: collected})

    output_path = Path(parsed.output_file) if parsed.output_file is not None else None

    l1_extra_vocab = (
        read_vocab_from_file(parsed.l1_extra_vocab_file, "l1")
        if parsed.l1_extra_vocab_file is not None
        else prompt_user(parsed.l1_extra_vocab, "l1_extra_vocab", use_stdin=False)
        if parsed.l1_extra_vocab is not None
        else None
    )
    l2_extra_vocab = (
        read_vocab_from_file(parsed.l2_extra_vocab_file, "l2")
        if parsed.l2_extra_vocab_file is not None
        else prompt_user(parsed.l2_extra_vocab, "l2_extra_vocab", use_stdin=False)
        if parsed.l2_extra_vocab is not None
        else None
    )

    start_time = ns()
    res = main(
        do_train=parsed.train,
        finetune=parsed.finetune,
        num_epochs=parsed.num_epochs if parsed.num_epochs is not None else 10,
        batch_size=parsed.batch_size,
        min_batch_size=parsed.min_batch_size,
        max_batch_size=parsed.max_batch_size,
        lang_input=parsed.lang_input,
        lang_name=parsed.lang_name,
        from_lang=parsed.from_lang,
        make_lang=parsed.make_lang,
        overwrite_lang=parsed.overwrite_lang,
        max_length=parsed.max_length,
        l1_sep=parsed.l1_sep,
        l2_sep=parsed.l2_sep,
        l1_extra_vocab=l1_extra_vocab,
        l2_extra_vocab=l2_extra_vocab,
        full_eval=parsed.full_eval,
        eval_split=parsed.eval_split,
        eval_formats=parsed.eval_formats,
        nb_predictions=parsed.nb_predictions,
        model_class=parsed.model_class or "no_attn",
        model_args=model_args,
        datetime_str=parsed.datetime_str,
        default_to_latest=parsed.default_to_latest,
        with_profiler=parsed.with_profiler,
        single_lang=parsed.single_lang,
        get_partial_forward=parsed.get_partial_forward,
        user_df=user_df,
        user_df_input_col=parsed.input_file_col if user_df is not None else None,
        output_file_col=parsed.output_file_col if user_df is not None else None,
        work_dir=parsed.work_dir,
        config_path=parsed.config,
        gradient_accumulation_steps=parsed.gradient_accumulation_steps,
    )
    print(f"Done in {pretty_time(ns() - start_time)}")

    if res is not None:
        if output_path is not None:
            out_type = infer_output_type(output_path, fallback=input_file_type)
            target_path = (
                output_path / f"output{out_type.as_suffix()}"
                if output_path.is_dir()
                else output_path.with_suffix(out_type.as_suffix())
            )
            write_output(res, target_path, out_type)
            print(f"Output written to {target_path}")
        else:
            print(res)


if __name__ == "__main__":
    cli()
