from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.artifacts import Artifacts
from src.rerank.features import FeatureBuilder
from src.rerank.torch_rerank import TorchReranker, load_rerank_pt


def _score_itemcf_candidates(
    *,
    X,
    S,
    uid: int,
    topm: int,
    neighbor_topk: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    user_row = X.getrow(uid)
    rated_items = user_row.indices
    rated_scores = user_row.data.astype(np.float32, copy=False)
    n_items = X.shape[1]
    scores = np.zeros(n_items, dtype=np.float32)

    for item_idx, r in zip(rated_items, rated_scores):
        col = S.getcol(int(item_idx))
        if col.nnz == 0:
            continue
        idx = col.indices
        sim = col.data
        if neighbor_topk is not None and idx.size > neighbor_topk:
            idx = idx[:neighbor_topk]
            sim = sim[:neighbor_topk]
        scores[idx] += sim * r

    scores[rated_items] = -np.inf
    k = min(int(topm), int(n_items - 1)) if n_items > 1 else 0
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    top_idx = top_idx[:topm]
    return top_idx.astype(np.int64, copy=False), scores[top_idx].astype(np.float32, copy=False)


def _score_usercf_candidates(*, X, Su, uid: int, topm: int, topk_users: int) -> tuple[np.ndarray, np.ndarray]:
    user_row = X.getrow(uid)
    rated_items = set(user_row.indices.tolist())
    n_items = X.shape[1]
    scores = np.zeros(n_items, dtype=np.float32)

    col = Su.getcol(int(uid))
    if col.nnz == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    neigh_users = col.indices.astype(np.int64, copy=False)
    neigh_sims = col.data.astype(np.float32, copy=False)
    if neigh_users.size > topk_users:
        neigh_users = neigh_users[:topk_users]
        neigh_sims = neigh_sims[:topk_users]

    for v, s in zip(neigh_users.tolist(), neigh_sims.tolist()):
        if s <= 0:
            continue
        row_v = X.getrow(int(v))
        idx = row_v.indices
        r = row_v.data.astype(np.float32, copy=False)
        scores[idx] += s * r

    if rated_items:
        scores[list(rated_items)] = -np.inf
    k = min(int(topm), int(n_items - 1)) if n_items > 1 else 0
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    top_idx = np.argpartition(scores, -k)[-k:]
    top_idx = top_idx[np.argsort(-scores[top_idx])]
    top_idx = top_idx[:topm]
    return top_idx.astype(np.int64, copy=False), scores[top_idx].astype(np.float32, copy=False)


@dataclass
class HybridRecommender:
    artifacts: Artifacts
    rerank: TorchReranker

    @staticmethod
    def load(artifacts: Artifacts, *, artifacts_dir: str | Path) -> "HybridRecommender":
        p = Path(artifacts_dir) / "rerank_model.pt"
        if not p.exists():
            raise FileNotFoundError("rerank_model.pt not found in artifacts dir; run train-rerank first")
        rerank = load_rerank_pt(p)
        return HybridRecommender(artifacts=artifacts, rerank=rerank)

    def recommend(
        self,
        user: str,
        *,
        topn: int = 10,
        alpha: float = 0.7,
        cand_per_source: int = 200,
        topk_users: int = 200,
        neighbor_topk: Optional[int] = None,
    ) -> pd.DataFrame:
        uid = self.artifacts.user_to_idx(user)
        if uid is None:
            return self._fallback(topn=topn, reason=f"用户 {user} 未出现，使用热门兜底")

        if self.artifacts.Su is None:
            return pd.DataFrame({"error": ["未找到 UserCF 相似度文件 Su_user_user_topk.npz，请先运行 train-usercf"]})

        X = self.artifacts.X
        S = self.artifacts.S
        Su = self.artifacts.Su

        user_row = X.getrow(uid)
        seen = set(user_row.indices.tolist())
        if len(seen) == 0:
            return self._fallback(topn=topn, reason=f"用户 {user} 无历史，使用热门兜底")

        # recall from both sources
        item_idx_i, item_sc_i = _score_itemcf_candidates(
            X=X, S=S, uid=uid, topm=cand_per_source, neighbor_topk=neighbor_topk
        )
        item_idx_u, item_sc_u = _score_usercf_candidates(X=X, Su=Su, uid=uid, topm=cand_per_source, topk_users=topk_users)

        itemcf_map = {int(i): float(s) for i, s in zip(item_idx_i.tolist(), item_sc_i.tolist())}
        usercf_map = {int(i): float(s) for i, s in zip(item_idx_u.tolist(), item_sc_u.tolist())}

        cand = list(set(itemcf_map.keys()) | set(usercf_map.keys()))
        # remove seen
        cand = [c for c in cand if c not in seen]
        if len(cand) == 0:
            return self._fallback(topn=topn, reason="候选为空，使用热门兜底")

        # build features and rerank
        rerank_art = self.rerank.artifacts
        fb = FeatureBuilder(artifacts=self.artifacts, cfg=rerank_art.feature_cfg, svd_cache=rerank_art.svd_cache)
        X_feat = np.stack(
            [
                fb.build_one(
                    user_idx=int(uid),
                    item_idx=int(it),
                    itemcf_score=itemcf_map.get(int(it), 0.0),
                    usercf_score=usercf_map.get(int(it), 0.0),
                    alpha=float(alpha),
                )
                for it in cand
            ],
            axis=0,
        )
        proba = self.rerank.predict_proba(X_feat)
        order = np.argsort(-proba)
        top_items = [cand[i] for i in order[:topn]]
        top_scores = proba[order[:topn]]

        beer_ids = [self.artifacts.idx_to_beerid(int(i)) for i in top_items]
        df = pd.DataFrame(
            {
                "beer_beerid": beer_ids,
                "rerank_score": top_scores.astype(float),
                "itemcf_score": [itemcf_map.get(int(i), 0.0) for i in top_items],
                "usercf_score": [usercf_map.get(int(i), 0.0) for i in top_items],
            }
        )
        df["from_itemcf"] = [int(i) in itemcf_map for i in top_items]
        df["from_usercf"] = [int(i) in usercf_map for i in top_items]
        df["combined_score"] = df["itemcf_score"] * float(alpha) + df["usercf_score"] * float(1.0 - alpha)
        df = df.merge(self.artifacts.item_meta, on="beer_beerid", how="left")

        reasons = []
        for ic, uc in zip(df["itemcf_score"].tolist(), df["usercf_score"].tolist()):
            if ic >= uc:
                reasons.append("ItemCF+UserCF重排（更偏ItemCF召回）")
            else:
                reasons.append("ItemCF+UserCF重排（更偏UserCF召回）")
        df["reason"] = reasons

        return df[
            [
                "beer_beerid",
                "beer_name",
                "beer_style",
                "beer_abv",
                "brewery_name",
                "rerank_score",
                "combined_score",
                "itemcf_score",
                "usercf_score",
                "from_itemcf",
                "from_usercf",
                "reason",
            ]
        ]

    def _fallback(self, *, topn: int, reason: str) -> pd.DataFrame:
        df = self.artifacts.popular.head(topn).copy()
        df["reason"] = reason
        df = df.merge(self.artifacts.item_meta, on="beer_beerid", how="left")
        return df[
            [
                "beer_beerid",
                "beer_name",
                "beer_style",
                "beer_abv",
                "brewery_name",
                "mean_rating",
                "count",
                "score",
                "reason",
            ]
        ]


