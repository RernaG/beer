from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from src.rerank.features import FeatureConfig, SVDCache


class MLPReranker(nn.Module):
    def __init__(self, in_dim: int, hidden1: int = 256, hidden2: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (B,)


@dataclass
class TorchRerankArtifacts:
    feature_cfg: FeatureConfig
    alpha: float
    scaler_mean: np.ndarray  # (D,)
    scaler_std: np.ndarray  # (D,)
    model_state: dict
    in_dim: int
    hidden1: int
    hidden2: int
    dropout: float
    svd_cache: Optional[SVDCache]


class TorchReranker:
    def __init__(self, *, artifacts: TorchRerankArtifacts, device: Optional[str] = None) -> None:
        self.artifacts = artifacts
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = MLPReranker(
            artifacts.in_dim, hidden1=artifacts.hidden1, hidden2=artifacts.hidden2, dropout=artifacts.dropout
        ).to(self.device)
        self.model.load_state_dict(artifacts.model_state)
        self.model.eval()

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 8192) -> np.ndarray:
        """
        输入 X: (N, D) float32，输出 p(y=1): (N,) float32
        """
        X = X.astype(np.float32, copy=False)
        mean = self.artifacts.scaler_mean.astype(np.float32, copy=False)
        std = self.artifacts.scaler_std.astype(np.float32, copy=False)
        Xn = (X - mean) / std

        out = np.zeros((Xn.shape[0],), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, Xn.shape[0], batch_size):
                xb = torch.from_numpy(Xn[i : i + batch_size]).to(self.device)
                logits = self.model(xb)
                prob = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32, copy=False)
                out[i : i + batch_size] = prob
        return out


def save_rerank_pt(path: str | Path, artifacts: TorchRerankArtifacts) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 保存为纯 dict，避免 torch.load 在 2.6+ 默认 weights_only=True 时无法反序列化自定义类
    payload = {
        "feature_cfg": asdict(artifacts.feature_cfg),
        "alpha": float(artifacts.alpha),
        "scaler_mean": artifacts.scaler_mean,
        "scaler_std": artifacts.scaler_std,
        "model_state": artifacts.model_state,
        "in_dim": int(artifacts.in_dim),
        "hidden1": int(artifacts.hidden1),
        "hidden2": int(artifacts.hidden2),
        "dropout": float(artifacts.dropout),
        "svd_cache": None
        if artifacts.svd_cache is None
        else {"user_factors": artifacts.svd_cache.user_factors, "item_factors": artifacts.svd_cache.item_factors},
    }
    torch.save(payload, path)
    return path


def load_rerank_pt(path: str | Path, *, device: Optional[str] = None) -> TorchReranker:
    # PyTorch 2.6+ 默认 weights_only=True，会阻止反序列化自定义类；这里显式关闭。
    obj = torch.load(Path(path), map_location="cpu", weights_only=False)

    if isinstance(obj, TorchRerankArtifacts):
        return TorchReranker(artifacts=obj, device=device)

    if not isinstance(obj, dict):
        raise TypeError("rerank_model.pt is not a valid payload dict")

    cfg = FeatureConfig(**obj["feature_cfg"])
    svd = obj.get("svd_cache")
    svd_cache = None
    if isinstance(svd, dict):
        svd_cache = SVDCache(user_factors=svd["user_factors"], item_factors=svd["item_factors"])

    art = TorchRerankArtifacts(
        feature_cfg=cfg,
        alpha=float(obj["alpha"]),
        scaler_mean=np.asarray(obj["scaler_mean"], dtype=np.float32),
        scaler_std=np.asarray(obj["scaler_std"], dtype=np.float32),
        model_state=obj["model_state"],
        in_dim=int(obj["in_dim"]),
        hidden1=int(obj["hidden1"]),
        hidden2=int(obj["hidden2"]),
        dropout=float(obj["dropout"]),
        svd_cache=svd_cache,
    )
    return TorchReranker(artifacts=art, device=device)


