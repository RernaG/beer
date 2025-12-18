from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.artifacts import Artifacts


@dataclass
class UserCFRecommender:
    artifacts: Artifacts

    def recommend(
        self,
        user: str,
        *,
        topn: int = 10,
        topk_users: int = 200,
    ) -> pd.DataFrame:
        uid = self.artifacts.user_to_idx(user)
        if uid is None:
            return self._fallback(topn=topn, reason=f"用户 {user} 未出现，使用热门兜底")

        if self.artifacts.Su is None:
            return pd.DataFrame({"error": ["未找到 UserCF 相似度文件 Su_user_user_topk.npz，请先运行 train-usercf"]})

        X = self.artifacts.X
        Su = self.artifacts.Su  # users x users (CSC), column-sorted by similarity

        user_row = X.getrow(uid)
        rated_items = set(user_row.indices.tolist())
        if len(rated_items) == 0:
            return self._fallback(topn=topn, reason=f"用户 {user} 无历史，使用热门兜底")

        n_items = X.shape[1]
        scores = np.zeros(n_items, dtype=np.float32)
        explain_from = np.full(n_items, -1, dtype=np.int64)
        explain_sim = np.zeros(n_items, dtype=np.float32)

        col = Su.getcol(int(uid))
        if col.nnz == 0:
            return self._fallback(topn=topn, reason="该用户没有相似用户邻居（可能过于冷门/被裁剪），使用热门兜底")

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
            contrib = s * r
            scores[idx] += contrib

            better = contrib > explain_sim[idx]
            explain_sim[idx[better]] = contrib[better]
            explain_from[idx[better]] = int(v)

        # 过滤已看过
        if rated_items:
            scores[list(rated_items)] = -np.inf

        # topn
        k_take = min(int(topn), int(n_items - 1)) if n_items > 1 else 0
        if k_take <= 0:
            return self._fallback(topn=topn, reason="有效候选不足，使用热门兜底")

        top_idx = np.argpartition(scores, -k_take)[-k_take:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_idx = top_idx[:topn]

        # 补热门
        if top_idx.size < topn:
            need = topn - top_idx.size
            seen = rated_items | set(top_idx.tolist())
            fill = []
            for item_idx in self.artifacts.popular["item_idx"].tolist():
                ii = int(item_idx)
                if ii not in seen:
                    fill.append(ii)
                    if len(fill) >= need:
                        break
            top_idx = np.concatenate([top_idx, np.asarray(fill, dtype=np.int64)], axis=0)

        return self._format_results(
            candidate_indices=top_idx,
            scores=scores[top_idx],
            explain_from=explain_from[top_idx],
            user=user,
        )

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

    def _format_results(
        self,
        *,
        candidate_indices: np.ndarray,
        scores: np.ndarray,
        explain_from: np.ndarray,
        user: str,
    ) -> pd.DataFrame:
        beer_ids = [self.artifacts.idx_to_beerid(int(i)) for i in candidate_indices.tolist()]
        df = pd.DataFrame({"beer_beerid": beer_ids, "pred_score": scores.astype(float)})
        df = df.merge(self.artifacts.item_meta, on="beer_beerid", how="left")

        reasons = []
        for v in explain_from.tolist():
            if v is None or int(v) < 0:
                reasons.append(f"基于 {user} 的相似用户偏好")
            else:
                v_name = self.artifacts.idx_to_user(int(v))
                reasons.append(f"因为相似用户：{v_name}")
        df["reason"] = reasons
        return df[
            [
                "beer_beerid",
                "beer_name",
                "beer_style",
                "beer_abv",
                "brewery_name",
                "pred_score",
                "reason",
            ]
        ]




