# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import builtins
from pathlib import Path

import numpy as np
import pytest
import torch

from vers_models.dataframe_autoencoder import DFVAE, DFVAEPipeline, NpyMemmapDataset
from vers_models.profiler import profiler_wrapper


def test_dfvae_deterministic_eval() -> None:
    torch.manual_seed(0)
    model = DFVAE(input_dim=6, hidden_dim=8, latent_dim=4, num_layers=1)
    model.eval()
    x = torch.randn(3, 5, 6)
    with torch.inference_mode():
        r1, mu1, lv1 = model(x)
        r2, mu2, lv2 = model(x)
    assert torch.allclose(r1, r2)
    assert torch.allclose(mu1, mu2)
    assert torch.allclose(lv1, lv2)


def test_npy_memmap_dataset_negative_indexing(tmp_path: Path) -> None:
    arr1 = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    arr2 = np.arange(12, 30, dtype=np.float32).reshape(3, 3, 2)
    p1 = tmp_path / "a.npy"
    p2 = tmp_path / "b.npy"
    np.save(p1, arr1)
    np.save(p2, arr2)

    ds = NpyMemmapDataset([p1, p2])
    assert len(ds) == 5
    last_x, _ = ds[-1]
    assert np.allclose(last_x.numpy(), arr2[-1])

    with pytest.raises(IndexError):
        _ = ds[10]
    with pytest.raises(ValueError):
        NpyMemmapDataset([])


def test_dfvae_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = np.random.default_rng(0).normal(size=(16, 4, 6)).astype(np.float32)
    pipe = DFVAEPipeline(hidden_dim=8, latent_dim=3, device="cpu")
    with pytest.raises(RuntimeError):
        pipe.evaluate(data)

    pipe.fit(data, epochs=1, batch_size=4)
    out_codes = tmp_path / "codes.npy"
    codes = pipe.transform(data, output_npy=out_codes, batch_size=4)
    assert codes.shape == (16, 3)
    assert out_codes.exists()

    mse = pipe.evaluate(data, batch_size=4)
    assert isinstance(mse, float) and mse >= 0.0

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("plotly"):
            raise ImportError("No module named 'plotly'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="vers-models\\[viz\\]"):
        pipe.visualize(codes)


def test_profiler_wrapper_writes_to_logs_dir(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"

    @profiler_wrapper
    def sample_fn(x: int) -> int:
        return x + 1

    assert sample_fn(41) == 42

    def inner(x: int) -> int:
        return x * 2

    wrapped = profiler_wrapper(inner, profile_=True, logs_dir=logs_dir)
    assert wrapped(5) == 10
    traces = list(logs_dir.glob("profiler_trace_inner_*.json"))
    assert len(traces) == 1
