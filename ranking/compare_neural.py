"""Compare a candidate MLP and a DeepSets ranker on the same 67 features (CUDA)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from ranking.data import CANDIDATE_KEYS, DEVELOPMENT_SPLIT, write_csv
from ranking.features import CATEGORICAL_FEATURES
from ranking.metrics import ndcg_at_10_by_search
from ranking.neural_features import DEFAULT_DIRECTORY, prepare_development_cache
from ranking.score_ensemble import FEATURES67


NUMERIC_FEATURES = [name for name in FEATURES67 if name not in CATEGORICAL_FEATURES]
SEED = 42
EMBEDDING_DIM = 16
HIDDEN_DIM = 128
HEAD_DIM = 64
DROPOUT = 0.1
WEIGHT_DECAY = 1e-4


def transform_numeric(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    values[~np.isfinite(values)] = np.nan
    if name == "pctr":
        probability = np.clip(values, 1e-6, 1 - 1e-6)
        return np.log(probability / (1 - probability))
    return np.sign(values) * np.log1p(np.abs(values))


class Preprocessor:
    """Fit scales and category vocabularies solely on training rows."""

    def __init__(self, train: pd.DataFrame):
        self.scales = {}
        for name in NUMERIC_FEATURES:
            values = transform_numeric(train[name].to_numpy(), name)
            observed = values[np.isfinite(values)]
            mean = float(observed.mean()) if len(observed) else 0.0
            std = float(observed.std()) if len(observed) else 1.0
            self.scales[name] = (mean, std if std > 1e-8 else 1.0)
        self.vocabularies = {
            name: {value: index for index, value in enumerate(sorted(train[name].dropna().unique()), 1)}
            for name in CATEGORICAL_FEATURES
        }

    def encode(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        count = len(NUMERIC_FEATURES)
        numeric = np.empty((len(data), 2 * count), dtype=np.float32)
        for index, name in enumerate(NUMERIC_FEATURES):
            mean, std = self.scales[name]
            values = transform_numeric(data[name].to_numpy(), name)
            missing = ~np.isfinite(values)
            numeric[:, index] = np.where(missing, 0, np.clip((values - mean) / std, -10, 10))
            numeric[:, index + count] = missing
        categories = np.column_stack([
            data[name].map(self.vocabularies[name]).fillna(0).to_numpy(dtype=np.int64)
            for name in CATEGORICAL_FEATURES
        ])
        return numeric, categories

    @property
    def category_sizes(self) -> list[int]:
        return [len(self.vocabularies[name]) + 1 for name in CATEGORICAL_FEATURES]


class SearchData:
    """GPU-resident rows with contiguous whole searches and masked padded batches."""

    def __init__(self, data: pd.DataFrame, preprocessor: Preprocessor, device: torch.device):
        if data[CANDIDATE_KEYS].isna().any().any() or data[CANDIDATE_KEYS].eq("").any().any():
            raise ValueError("candidate keys must be present")
        has_target = "target" in data.columns
        if data.duplicated(CANDIDATE_KEYS).any() or (has_target and not data["target"].isin([0, 1, 3]).all()):
            raise ValueError("duplicate keys or invalid targets")
        target_columns = ["target"] if has_target else []
        self.keys = data[[*CANDIDATE_KEYS, *target_columns, "pctr"]].copy()
        self.lengths = data.groupby("search_id", sort=False).size().to_numpy(copy=True)
        starts = np.concatenate(([0], np.cumsum(self.lengths)[:-1]))
        if not np.array_equal(starts, np.flatnonzero(data["search_id"].ne(data["search_id"].shift()).fillna(True))):
            raise ValueError("searches must be contiguous")
        self.starts = torch.as_tensor(starts, device=device)
        self.sizes = torch.as_tensor(self.lengths, device=device)
        self.device = device
        numeric, categorical = preprocessor.encode(data)
        self.numeric = torch.from_numpy(numeric).to(device)
        self.categorical = torch.from_numpy(categorical).to(device)
        targets = data["target"].to_numpy(dtype=np.float32) if has_target else np.zeros(len(data), dtype=np.float32)
        self.target = torch.as_tensor(targets, device=device)

    def batches(self, order: np.ndarray, batch_size: int):
        for start in range(0, len(order), batch_size):
            groups = order[start:start + batch_size]
            group_ids = torch.as_tensor(groups, device=self.device)
            offsets = torch.arange(int(self.lengths[groups].max()), device=self.device)
            mask = offsets[None, :] < self.sizes[group_ids, None]
            rows = self.starts[group_ids, None] + offsets[None, :]
            rows = rows.masked_fill(~mask, 0)
            yield self.numeric[rows], self.categorical[rows], self.target[rows].masked_fill(~mask, 0), mask


class Ranker(nn.Module):
    def __init__(self, category_sizes: list[int], use_context: bool, *,
                 hidden_dim: int = HIDDEN_DIM, head_dim: int = HEAD_DIM, dropout: float = DROPOUT,
                 attention_heads: int = 0):
        super().__init__()
        self.use_context = use_context
        self.embeddings = nn.ModuleList([
            nn.Embedding(size, EMBEDDING_DIM, padding_idx=0) for size in category_sizes
        ])
        input_dim = 2 * len(NUMERIC_FEATURES) + EMBEDDING_DIM * len(category_sizes)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.attention = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=attention_heads, dim_feedforward=2 * hidden_dim,
            dropout=dropout, batch_first=True,
        ) if attention_heads else None
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * (3 if use_context else 1), head_dim),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_dim, 1),
        )

    def forward(self, numeric: torch.Tensor, categorical: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = [embedding(categorical[..., index]) for index, embedding in enumerate(self.embeddings)]
        hidden = self.encoder(torch.cat([numeric, *embedded], dim=-1))
        if self.attention is not None:
            hidden = self.attention(hidden, src_key_padding_mask=~mask)
        if self.use_context:
            valid = mask.unsqueeze(-1)
            mean = hidden.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)
            maximum = hidden.masked_fill(~valid, -torch.inf).amax(dim=1)
            context = torch.cat([mean, maximum], dim=-1).unsqueeze(1)
            hidden = torch.cat([hidden, context.expand(-1, hidden.shape[1], -1)], dim=-1)
        return self.head(hidden).squeeze(-1)


def query_softmax_losses(scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One weighted cross-entropy per positive search, ignoring padding and empty targets."""
    labels = target.masked_fill(~mask, 0)
    gain = labels.sum(dim=1)
    log_normalizer = torch.logsumexp(scores.masked_fill(~mask, -torch.inf), dim=1)
    log_probability = scores - log_normalizer[:, None]
    losses = -(labels * log_probability).sum(dim=1) / gain.clamp_min(1)
    return losses.sum(), (gain > 0).sum()


@torch.no_grad()
def evaluate(model: Ranker, data: SearchData, batch_size: int) -> tuple[np.ndarray, float, float]:
    if "target" not in data.keys:
        raise ValueError("evaluation requires labeled candidates")
    model.eval()
    predictions = []
    total_loss = torch.zeros((), device=data.device)
    active_searches = torch.zeros((), device=data.device)
    for numeric, categorical, target, mask in data.batches(np.arange(len(data.lengths)), batch_size):
        scores = model(numeric, categorical, mask)
        loss, active = query_softmax_losses(scores, target, mask)
        total_loss += loss
        active_searches += active
        predictions.append(scores[mask].cpu().numpy())
    scores = np.concatenate(predictions)
    ndcg = ndcg_at_10_by_search(data.keys.assign(score=scores))
    return scores, float(ndcg.mean()), float(total_loss / active_searches)


@torch.no_grad()
def predict_scores(model: Ranker, data: SearchData, batch_size: int) -> np.ndarray:
    """Score all candidates of labeled or unlabeled searches without evaluating labels."""
    model.eval()
    predictions = []
    for numeric, categorical, _, mask in data.batches(np.arange(len(data.lengths)), batch_size):
        predictions.append(model(numeric, categorical, mask)[mask].cpu().numpy())
    return np.concatenate(predictions)


def train_ranker(name: str, train: SearchData, validation: SearchData | None, preprocessor: Preprocessor,
                 epochs: int, batch_size: int, rate: float, directory: Path,
                 *, select_best: bool = True, hidden_dim: int = HIDDEN_DIM, head_dim: int = HEAD_DIM,
                 dropout: float = DROPOUT, weight_decay: float = WEIGHT_DECAY, seed: int = SEED,
                 attention_heads: int = 0) -> tuple[dict, np.ndarray | None]:
    if "target" not in train.keys or (validation is None and select_best):
        raise ValueError("training requires labels and epoch selection requires validation")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    architecture = {"hidden_dim": hidden_dim, "head_dim": head_dim, "dropout": dropout, "attention_heads": attention_heads}
    model = Ranker(preprocessor.category_sizes, use_context=name == "DeepSets", **architecture).to(train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=weight_decay)
    curve = []
    best = None
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=train.device)
        active_searches = torch.zeros((), device=train.device)
        for numeric, categorical, target, mask in train.batches(rng.permutation(len(train.lengths)), batch_size):
            optimizer.zero_grad(set_to_none=True)
            scores = model(numeric, categorical, mask)
            loss, active = query_softmax_losses(scores, target, mask)
            (loss / active.clamp_min(1)).backward()
            optimizer.step()
            total_loss += loss.detach()
            active_searches += active
        train_loss = float(total_loss / active_searches)
        if validation is None or (not select_best and epoch < epochs):
            metrics = {"epoch": epoch, "train_loss": train_loss, "elapsed_seconds": round(perf_counter() - started, 2)}
            curve.append(metrics)
            print(f"{name} epoch {epoch:2d}/{epochs}: train={train_loss:.5f}", flush=True)
            if epoch == epochs:
                best = metrics
                best_scores = None
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            continue
        scores, ndcg, validation_loss = evaluate(model, validation, batch_size)
        metrics = {
            "epoch": epoch, "train_loss": train_loss,
            "validation_loss": validation_loss, "ndcg_at_10": ndcg,
            "elapsed_seconds": round(perf_counter() - started, 2),
        }
        curve.append(metrics)
        print(f"{name} epoch {epoch:2d}/{epochs}: train={metrics['train_loss']:.5f} "
              f"val={validation_loss:.5f} NDCG@10={ndcg:.8f} ({metrics['elapsed_seconds']:.1f}s)", flush=True)
        if best is None or ndcg > best["ndcg_at_10"]:
            best = metrics
            best_scores = scores
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    torch.save({
        "model": name, "state_dict": best_state, "features": FEATURES67,
        "scales": preprocessor.scales, "vocabularies": preprocessor.vocabularies,
        "best_epoch": best["epoch"], "architecture": architecture, "weight_decay": weight_decay, "seed": seed,
    }, directory / f"{name}.pt")
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best["epoch"], "ndcg_at_10": best.get("ndcg_at_10"), "learning_curve": curve,
        "architecture": architecture, "weight_decay": weight_decay, "seed": seed,
    }, best_scores


def run(train_path: Path, cache: Path, output: Path, epochs: int, batch_size: int, rate: float) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    print(f"Training on {torch.cuda.get_device_name(device)} (torch {torch.__version__})", flush=True)
    prepare_development_cache(train_path, cache)
    train_days, validation_day = DEVELOPMENT_SPLIT
    train_frame = pd.concat([pd.read_pickle(cache / f"features-day{day}.pkl") for day in train_days], ignore_index=True)
    train_frame = train_frame.sort_values(CANDIDATE_KEYS, ignore_index=True)
    preprocessor = Preprocessor(train_frame)
    train = SearchData(train_frame, preprocessor, device)
    del train_frame
    validation_frame = pd.read_pickle(cache / f"features-day{validation_day}.pkl").sort_values(CANDIDATE_KEYS, ignore_index=True)
    validation = SearchData(validation_frame, preprocessor, device)
    del validation_frame
    baseline = ndcg_at_10_by_search(validation.keys.assign(score=validation.keys["pctr"]))
    report = {
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "features": FEATURES67,
        "training": {"days": train_days, "candidates": len(train.keys), "searches": len(train.lengths)},
        "validation": {"day": validation_day, "candidates": len(validation.keys),
                       "searches": len(validation.lengths), "evaluated_searches": len(baseline)},
        "parameters": {"epochs": epochs, "batch_size_searches": batch_size, "learning_rate": rate,
                       "seed": SEED, "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
                       "embedding_dim": EMBEDDING_DIM, "category_sizes": preprocessor.category_sizes,
                       "hidden_dim": HIDDEN_DIM, "head_dim": HEAD_DIM},
        "results": {"pctr": {"ndcg_at_10": float(baseline.mean())}},
    }
    print(f"pctr NDCG@10 = {baseline.mean():.8f}; {len(train.keys)} training rows; "
          f"{len(validation.keys)} validation rows", flush=True)
    score_table = validation.keys[CANDIDATE_KEYS].copy()
    for name in ("MLP", "DeepSets"):
        result, scores = train_ranker(name, train, validation, preprocessor, epochs, batch_size, rate, output)
        result["delta_vs_pctr"] = result["ndcg_at_10"] - baseline.mean()
        report["results"][name] = result
        score_table[name] = scores
        write_csv(score_table[[*CANDIDATE_KEYS, name]], output / f"{name}-scores.csv")
    report["delta_deepsets_vs_mlp"] = report["results"]["DeepSets"]["ndcg_at_10"] - report["results"]["MLP"]["ndcg_at_10"]
    (output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved comparison to {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--output", type=Path, default=Path("artifacts/neural-day3"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.train, args.cache, args.output, args.epochs, args.batch_size, args.learning_rate)


if __name__ == "__main__":
    main()
