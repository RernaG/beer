from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.artifacts import Artifacts


@dataclass
class ItemRecommender:
    artifacts: Artifacts

    def similar_by_beerid(self, beer_id: int, *, topn: int = 10) -> pd.DataFrame:
        item_idx = self.artifacts.beerid_to_idx(int(beer_id))
        if item_idx is None:
            return pd.DataFrame({"error": [f"beer_id={beer_id} 不在训练物品集合中（可能被过滤或不存在）"]})
        return self._similar_by_item_idx(item_idx=item_idx, topn=topn)

    def similar_by_name(self, beer_name: str, *, topn: int = 10) -> pd.DataFrame:
        meta = self.artifacts.item_meta
        # 注意：item_meta 可能包含被 min_item_ratings 过滤掉的啤酒；候选需要限制在训练物品集合内
        in_train = set(int(x) for x in self.artifacts.id2beer.tolist())
        m = meta["beer_name"].astype(str).str.contains(beer_name, case=False, na=False)
        cand = (
            meta.loc[m & meta["beer_beerid"].astype("int64").isin(in_train), ["beer_beerid", "beer_name"]]
            .drop_duplicates()
            .head(20)
        )
        if len(cand) == 0:
            return pd.DataFrame({"error": [f"未找到包含 '{beer_name}' 的 beer_name"]})

        # 若多个候选，取第一条（保持简单）；同时把候选列表一起返回
        beer_id = int(cand.iloc[0]["beer_beerid"])
        out = self.similar_by_beerid(beer_id, topn=topn)
        out.attrs["name_candidates"] = cand  # 便于CLI展示
        return out

    def _similar_by_item_idx(self, item_idx: int, *, topn: int) -> pd.DataFrame:
        S = self.artifacts.S
        col = S.getcol(int(item_idx))
        if col.nnz == 0:
            return pd.DataFrame({"error": [f"物品 item_idx={item_idx} 没有相似邻居（可能过于冷门/被裁剪）"]})

        idx = col.indices.astype(np.int64, copy=False)
        sim = col.data.astype(np.float32, copy=False)
        if idx.size > topn:
            idx = idx[:topn]
            sim = sim[:topn]

        beer_ids = [self.artifacts.idx_to_beerid(int(i)) for i in idx.tolist()]
        df = pd.DataFrame({"beer_beerid": beer_ids, "similarity": sim.astype(float)})
        df = df.merge(self.artifacts.item_meta, on="beer_beerid", how="left")

        src_beerid = self.artifacts.idx_to_beerid(int(item_idx))
        df["source_beer_beerid"] = src_beerid
        return df[
            [
                "source_beer_beerid",
                "beer_beerid",
                "beer_name",
                "beer_style",
                "beer_abv",
                "brewery_name",
                "similarity",
            ]
        ]


