from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.artifacts import Artifacts


@dataclass
class UserRecommender:
    artifacts: Artifacts

    def recommend(
        self,
        user: str,
        *,
        topn: int = 10,
        neighbor_topk: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        给定用户名，返回推荐结果（含简单解释）。
        """
        uid = self.artifacts.user_to_idx(user)
        if uid is None:
            return self._fallback(topn=topn, reason=f"用户 {user} 未出现，使用热门兜底")

        X = self.artifacts.X
        S = self.artifacts.S  # items x items (CSC), column-sorted by similarity
        user_row = X.getrow(uid)
        rated_items = user_row.indices
        rated_scores = user_row.data.astype(np.float32, copy=False)

        if rated_items.size == 0:
            return self._fallback(topn=topn, reason=f"用户 {user} 无历史，使用热门兜底")

        n_items = X.shape[1]
        if n_items <= 1:
            return self._fallback(topn=topn, reason="物品集合过小，使用热门兜底")
        scores = np.zeros(n_items, dtype=np.float32)
        explain_from = np.full(n_items, -1, dtype=np.int64)
        explain_sim = np.zeros(n_items, dtype=np.float32)

        # 对每个已评分物品，累加它的相似物品
        for item_idx, r in zip(rated_items, rated_scores):
            col = S.getcol(int(item_idx))
            if col.nnz == 0:
                continue
            idx = col.indices
            sim = col.data
            if neighbor_topk is not None and idx.size > neighbor_topk:
                idx = idx[:neighbor_topk]
                sim = sim[:neighbor_topk]

            contrib = sim * r
            scores[idx] += contrib

            # 解释：记录对该候选贡献最大的“来源物品”
            better = contrib > explain_sim[idx]
            explain_sim[idx[better]] = contrib[better]
            explain_from[idx[better]] = int(item_idx)

        # 过滤已看过
        scores[rated_items] = -np.inf

        # 取 topn
        k_take = min(int(topn), int(n_items - 1))
        if k_take <= 0:
            return self._fallback(topn=topn, reason="有效候选不足，使用热门兜底")
        top_idx = np.argpartition(scores, -k_take)[-k_take:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        top_idx = top_idx[:topn]

        # 如果有效候选太少，补热门
        if top_idx.size < topn:
            need = topn - top_idx.size
            seen = set(rated_items.tolist()) | set(top_idx.tolist())
            pop_fill = []
            for item_idx in self.artifacts.popular["item_idx"].tolist():
                ii = int(item_idx)
                if ii not in seen:
                    pop_fill.append(ii)
                    if len(pop_fill) >= need:
                        break
            top_idx = np.concatenate([top_idx, np.asarray(pop_fill, dtype=np.int64)], axis=0)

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
        for src_idx in explain_from.tolist():
            if src_idx is None or int(src_idx) < 0:
                reasons.append(f"基于 {user} 的历史偏好")
            else:
                src_beerid = self.artifacts.idx_to_beerid(int(src_idx))
                # 尝试取名字
                meta = self.artifacts.item_meta
                name = meta.loc[meta["beer_beerid"] == src_beerid, "beer_name"]
                src_name = str(name.iloc[0]) if len(name) else str(src_beerid)
                reasons.append(f"因为你喜欢过：{src_name}")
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


