from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.artifacts import Artifacts


def _safe_float(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        if isinstance(x, float) and np.isnan(x):
            return default
        return float(x)
    except Exception:
        return default


def _hash_to_bucket(text: str, dim: int) -> int:
    # stable-ish hash (py hash is salted per process), use a simple deterministic hash
    h = 2166136261
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return int(h % dim)


@dataclass
class FeatureConfig:
    style_dim: int = 64
    use_svd: bool = True
    svd_dim: int = 32


@dataclass
class SVDCache:
    # user_factors: (n_users, k) ; item_factors: (n_items, k)
    user_factors: np.ndarray
    item_factors: np.ndarray


class FeatureBuilder:
    def __init__(
        self,
        *,
        artifacts: Artifacts,
        cfg: FeatureConfig,
        svd_cache: Optional[SVDCache] = None,
    ) -> None:
        self.artifacts = artifacts
        self.cfg = cfg
        self.svd_cache = svd_cache

        # speed-up lookups
        pop = artifacts.popular[["item_idx", "score", "count", "mean_rating"]].copy()
        self._pop_by_item: Dict[int, tuple[float, float, float]] = {
            int(r.item_idx): (float(r.score), float(r.count), float(r.mean_rating)) for r in pop.itertuples(index=False)
        }
        meta = artifacts.item_meta[["beer_beerid", "beer_abv", "beer_style"]].copy()
        self._meta_by_item: Dict[int, tuple[float, str]] = {}
        # map beer_beerid -> item_idx then store by item_idx
        beerid2idx = {int(b): i for i, b in enumerate(artifacts.id2beer.tolist())}
        for r in meta.itertuples(index=False):
            beer_id = int(r.beer_beerid)
            item_idx = beerid2idx.get(beer_id)
            if item_idx is None:
                continue
            self._meta_by_item[int(item_idx)] = (_safe_float(r.beer_abv, 0.0), str(r.beer_style) if r.beer_style is not None else "")

    def feature_dim(self) -> int:
        # numeric base:
        # itemcf_score, usercf_score, combined_score, alpha, pop_score, log1p(count), mean_rating, abv, svd_dot
        base = 8 + (1 if self.cfg.use_svd else 0)
        return base + self.cfg.style_dim

    def build_one(
        self,
        *,
        user_idx: int,
        item_idx: int,
        itemcf_score: float,
        usercf_score: float,
        alpha: float,
    ) -> np.ndarray:
        pop_score, cnt, mean = self._pop_by_item.get(int(item_idx), (0.0, 0.0, 0.0))
        abv, style = self._meta_by_item.get(int(item_idx), (0.0, ""))

        # numeric
        feats = []
        feats.append(float(itemcf_score))
        feats.append(float(usercf_score))
        feats.append(float(alpha * itemcf_score + (1.0 - alpha) * usercf_score))
        feats.append(float(alpha))
        feats.append(float(pop_score))
        feats.append(float(np.log1p(cnt)))
        feats.append(float(mean))
        feats.append(float(abv))

        if self.cfg.use_svd:
            svd_dot = 0.0
            if self.svd_cache is not None:
                u = self.svd_cache.user_factors[int(user_idx)]
                v = self.svd_cache.item_factors[int(item_idx)]
                svd_dot = float(np.dot(u, v))
            feats.append(svd_dot)

        x = np.zeros(self.feature_dim(), dtype=np.float32)
        x[: len(feats)] = np.asarray(feats, dtype=np.float32)

        # style hashing
        if style:
            b = _hash_to_bucket(style, self.cfg.style_dim)
            x[len(feats) + b] = 1.0

        return x


