# SPDX-FileCopyrightText: 2025-present Marceau <git@marceau-h.fr>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from tqdm.auto import trange

SEED = 42


def _import_plotly_express() -> Any:
    try:
        import plotly.express as px
    except ImportError as e:
        raise ImportError(
            "Visualization requires optional dependencies. Install with `pip install vers-models[viz]`."
        ) from e
    return px


class DFVAE(nn.Module):
    """Sequence-to-latent variational autoencoder over encoder latent sequences."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, num_layers: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.fc_z_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        _, (h, _) = self.encoder(x)
        h_final = h[-1]

        mu = self.fc_mu(h_final)
        logvar = self.fc_logvar(h_final)
        z = self.reparameterize(mu, logvar) if self.training else mu

        batch, seq_len, _ = x.size()
        dec_hidden = self.fc_z_to_hidden(z).view(self.num_layers, batch, self.hidden_dim)
        dec_cell = torch.zeros_like(dec_hidden)

        dec_input = torch.zeros(batch, seq_len, self.input_dim, device=x.device, dtype=x.dtype)
        dec_out, _ = self.decoder(dec_input, (dec_hidden, dec_cell))
        recon = self.out(dec_out)
        return recon, mu, logvar

    def encode(self, x: Tensor) -> Tensor:
        _, (h, _) = self.encoder(x)
        return self.fc_mu(h[-1])


class NpyMemmapDataset(Dataset):
    """Dataset backed by one or more memory-mapped .npy files."""

    def __init__(self, paths: Sequence[str | Path]):
        if not paths:
            raise ValueError("paths must be a non-empty list of .npy file paths")
        self.maps = [np.load(str(p), mmap_mode="r") for p in paths]
        lengths = [m.shape[0] for m in self.maps]
        self.cum_lens = np.cumsum(lengths)
        self.total_len = int(self.cum_lens[-1])
        if self.total_len == 0:
            raise ValueError("NpyMemmapDataset cannot be empty")

    def __len__(self) -> int:
        return self.total_len

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        if idx < 0:
            idx += self.total_len
        if idx < 0 or idx >= self.total_len:
            raise IndexError(f"Index {idx} out of bounds for dataset of size {self.total_len}")
        file_idx = int(np.searchsorted(self.cum_lens, idx, side="right"))
        prev = int(self.cum_lens[file_idx - 1]) if file_idx > 0 else 0
        local_idx = idx - prev
        arr = self.maps[file_idx][local_idx]
        x = torch.tensor(arr, dtype=torch.float32)
        return x, x


class DFVAEPipeline:
    """Training, encoding, evaluation, and optional visualization pipeline for DFVAE."""

    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int,
        num_layers: int = 1,
        lr: float = 1e-3,
        device: str | torch.device | None = None,
    ):
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.lr = lr
        self.model: DFVAE | None = None
        self.criterion = nn.MSELoss()
        self.optimizer: torch.optim.Optimizer | None = None

    def _to_dataset(
        self,
        latent_data: Dataset | str | Path | list[str | Path | np.ndarray | Tensor] | np.ndarray | Tensor,
    ) -> Dataset:
        if isinstance(latent_data, Dataset):
            return latent_data
        if isinstance(latent_data, (str, Path)):
            return NpyMemmapDataset([latent_data])
        if isinstance(latent_data, list) and latent_data and all(isinstance(d, (str, Path)) for d in latent_data):
            return NpyMemmapDataset(latent_data)  # type: ignore[arg-type]
        if isinstance(latent_data, (np.ndarray, Tensor)):
            arr = latent_data.detach().cpu().numpy() if isinstance(latent_data, Tensor) else latent_data
            X = torch.tensor(arr, dtype=torch.float32)
            return TensorDataset(X, X)
        if isinstance(latent_data, list) and latent_data:
            arrs = []
            for d in latent_data:
                if isinstance(d, (str, Path)):
                    arrs.append(np.load(str(d)))
                elif isinstance(d, Tensor):
                    arrs.append(d.detach().cpu().numpy())
                else:
                    arrs.append(d)
            arr = np.concatenate(arrs, axis=0)
            X = torch.tensor(arr, dtype=torch.float32)
            return TensorDataset(X, X)
        raise TypeError("Unsupported or empty data type for DFVAEPipeline")

    def visualize(
        self,
        codes: np.ndarray,
        orig_idx: np.ndarray | list[int] | None = None,
        labels: np.ndarray | list[Any] | None = None,
        method: str = "pca",
        save_path: str | Path | None = None,
        n_clusters: int | None = None,
        y_dataset: np.ndarray | list[Any] | None = None,
        show: bool = False,
    ) -> Any:
        """Project latent codes to 2D with PCA and plot via Plotly Express."""
        if codes.ndim != 2:
            raise ValueError("codes must be a 2D array of shape (n_samples, latent_dim)")
        if codes.shape[1] < 1:
            raise ValueError("codes must have latent_dim >= 1")

        px = _import_plotly_express()

        if n_clusters:
            kmeans = KMeans(n_clusters=n_clusters, random_state=0)
            labels = kmeans.fit_predict(codes)

        indices = np.asarray(orig_idx) if orig_idx is not None else np.arange(codes.shape[0])

        if codes.shape[1] == 1:
            embedded = np.column_stack([codes[:, 0], np.zeros(codes.shape[0], dtype=codes.dtype)])
        elif codes.shape[1] == 2:
            embedded = codes
        elif method.lower() == "pca":
            embedded = PCA(n_components=2).fit_transform(codes)
        else:
            raise ValueError(f"Unsupported method '{method}'. Only 'pca' is supported.")

        df = pl.DataFrame({"index": indices, "dim1": embedded[:, 0], "dim2": embedded[:, 1]})
        if y_dataset is not None:
            y_list = y_dataset.tolist() if isinstance(y_dataset, np.ndarray) else list(y_dataset)
            df = df.with_columns(pl.Series("y", y_list))
        if labels is not None:
            df = df.with_columns(pl.Series("label", labels, dtype=pl.Int32))

        hover_cols = ["index", "dim1", "dim2", "label"] if "label" in df.columns else ["index", "dim1", "dim2"]
        fig = px.scatter(
            df,
            x="dim1",
            y="dim2",
            color="label" if "label" in df.columns else None,
            hover_data=hover_cols,
            title="Latent Code Distribution",
            labels={"dim1": "Latent Dimension 1", "dim2": "Latent Dimension 2", "label": "Cluster Label"},
        )

        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(out_path.with_suffix(".html")))
            fig.write_image(str(out_path.with_suffix(".png")))
        if show:
            fig.show()
        return fig

    def fit(
        self,
        latent_data: Dataset | str | Path | list[str | Path | np.ndarray | Tensor] | np.ndarray | Tensor,
        epochs: int = 10,
        batch_size: int = 32,
    ) -> "DFVAEPipeline":
        dataset = self._to_dataset(latent_data)
        origin = dataset.dataset if isinstance(dataset, Subset) else dataset
        if isinstance(origin, NpyMemmapDataset):
            input_dim = int(origin.maps[0].shape[-1])
        elif isinstance(origin, TensorDataset):
            input_dim = int(origin.tensors[0].shape[-1])
        else:
            raise TypeError(f"Unsupported dataset type {type(origin)} for inferring input_dim")

        self.model = DFVAE(input_dim, self.hidden_dim, self.latent_dim, self.num_layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.model.train()

        pbar = trange(1, epochs + 1, desc="Epochs", unit="epoch")
        for _ in pbar:
            epoch_loss = 0.0
            for xb, _ in loader:
                xb = xb.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                recon, mu, logvar = self.model(xb)
                mse = self.criterion(recon, xb)
                kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = mse + kld
                loss.backward()
                self.optimizer.step()
                epoch_loss += float(loss.item())
            pbar.set_postfix(loss=epoch_loss / max(1, len(loader)))

        return self

    def transform(
        self,
        latent_data: Dataset | str | Path | np.ndarray | Tensor,
        output_npy: str | Path | None = None,
        batch_size: int = 32,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not initialized. Call fit first.")

        dataset = self._to_dataset(latent_data)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        codes_list = []
        self.model.eval()
        with torch.inference_mode():
            for xb, _ in loader:
                xb = xb.to(self.device)
                codes = self.model.encode(xb)
                codes_list.append(codes.detach().cpu().numpy())

        codes_np = np.concatenate(codes_list, axis=0)
        if output_npy is not None:
            out_path = Path(output_npy)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(out_path), codes_np)
        return codes_np

    def evaluate(
        self,
        latent_data: Dataset | str | Path | np.ndarray | Tensor,
        batch_size: int = 32,
    ) -> float:
        if self.model is None:
            raise RuntimeError("Model not initialized. Call fit first.")

        dataset = self._to_dataset(latent_data)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        self.model.eval()

        total = 0.0
        count = 0
        with torch.inference_mode():
            for xb, _ in loader:
                xb = xb.to(self.device)
                recon, _, _ = self.model(xb)
                loss = self.criterion(recon, xb)
                total += float(loss.item()) * xb.size(0)
                count += xb.size(0)
        return total / max(1, count)


def main(
    paths: list[Path],
    y_paths: list[Path] | None = None,
    test_size: float = 0.2,
    shuffle: bool = True,
    model_path: Path = Path("dfvae_model.pth"),
    train_codes_path: Path = Path("train_codes.npy"),
    test_codes_path: Path = Path("test_codes.npy"),
    permutation_path: Path = Path("permutation.npy"),
    epochs: int = 10,
    batch_size: int = 32,
    hidden_dim: int = 128,
    latent_dim: int = 32,
    num_layers: int = 1,
    lr: float = 1e-3,
    visualize: bool = False,
    show: bool = False,
) -> float:
    """Train and evaluate a DFVAE pipeline over memmapped latent arrays."""
    dataset = NpyMemmapDataset(paths)
    n = len(dataset)
    indices = np.arange(n)

    if shuffle:
        rng = np.random.default_rng(SEED)
        rng.shuffle(indices)

    labels_array: np.ndarray | None = None
    if y_paths is not None:
        y_dataset = NpyMemmapDataset(y_paths)
        if len(y_dataset) != n:
            raise ValueError("Length of y_paths dataset does not match the length of paths dataset.")
        labels_array = np.concatenate(y_dataset.maps, axis=0)

    split = int(n * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    train_ds = Subset(dataset, train_idx.tolist())
    test_ds = Subset(dataset, test_idx.tolist())
    np.save(str(permutation_path), indices)

    pipeline = DFVAEPipeline(hidden_dim=hidden_dim, latent_dim=latent_dim, num_layers=num_layers, lr=lr)
    pipeline.fit(train_ds, epochs=epochs, batch_size=batch_size)
    assert pipeline.model is not None
    torch.save(pipeline.model.state_dict(), str(model_path))

    mse = pipeline.evaluate(test_ds, batch_size=batch_size)
    print(f"Test MSE: {mse:.6f}")

    train_codes = pipeline.transform(train_ds, None, batch_size=batch_size)
    test_codes = pipeline.transform(test_ds, None, batch_size=batch_size)
    np.save(str(train_codes_path), train_codes)
    np.save(str(test_codes_path), test_codes)

    if visualize:
        pipeline.visualize(
            train_codes,
            orig_idx=train_idx,
            save_path=train_codes_path,
            n_clusters=8,
            y_dataset=labels_array[train_idx] if labels_array is not None else None,
            show=show,
        )
        pipeline.visualize(
            test_codes,
            orig_idx=test_idx,
            save_path=test_codes_path,
            n_clusters=8,
            y_dataset=labels_array[test_idx] if labels_array is not None else None,
            show=show,
        )
    return mse


def cli() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate DFVAE on latent .npy files")
    parser.add_argument("paths", nargs="+", type=Path, help="Paths to latent .npy files")
    parser.add_argument("--y-paths", nargs="+", type=Path, default=None, help="Optional label .npy files")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--model-path", type=Path, default=Path("dfvae_model.pth"))
    parser.add_argument("--train-codes", type=Path, default=Path("train_codes.npy"))
    parser.add_argument("--test-codes", type=Path, default=Path("test_codes.npy"))
    parser.add_argument("--permutation", type=Path, default=Path("permutation.npy"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    main(
        paths=args.paths,
        y_paths=args.y_paths,
        test_size=args.test_size,
        shuffle=True,
        model_path=args.model_path,
        train_codes_path=args.train_codes,
        test_codes_path=args.test_codes,
        permutation_path=args.permutation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        lr=args.lr,
        visualize=args.visualize,
        show=args.show,
    )


if __name__ == "__main__":
    cli()
