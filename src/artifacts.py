from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class Artifacts:
    X: sp.csr_matrix  # users x items
    S: sp.csc_matrix  # items x items (top-k)
    Su: Optional[sp.csc_matrix]  # users x users (top-k), optional
    id2user: np.ndarray  # object
    id2beer: np.ndarray  # int64 (beer_beerid)
    item_meta: pd.DataFrame
    popular: pd.DataFrame
    meta: dict

    def user_to_idx(self, user: str) -> Optional[int]:
        # for speed, build lazily via dict cache
        if not hasattr(self, "_user2idx"):
            self._user2idx = {u: i for i, u in enumerate(self.id2user.tolist())}  # type: ignore[attr-defined]
        return self._user2idx.get(user)  # type: ignore[attr-defined]

    def beerid_to_idx(self, beer_id: int) -> Optional[int]:
        if not hasattr(self, "_beerid2idx"):
            self._beerid2idx = {int(b): i for i, b in enumerate(self.id2beer.tolist())}  # type: ignore[attr-defined]
        return self._beerid2idx.get(int(beer_id))  # type: ignore[attr-defined]

    def idx_to_beerid(self, item_idx: int) -> int:
        return int(self.id2beer[item_idx])

    def idx_to_user(self, user_idx: int) -> str:
        return str(self.id2user[int(user_idx)])


def save_similarity(out_dir: str | Path, S: sp.csc_matrix) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "S_item_item_topk.npz", S)


def save_user_similarity(out_dir: str | Path, Su: sp.csc_matrix) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "Su_user_user_topk.npz", Su)


def load_artifacts(artifacts_dir: str | Path) -> Artifacts:
    d = Path(artifacts_dir)
    X = sp.load_npz(d / "X_train.npz").tocsr()
    S = sp.load_npz(d / "S_item_item_topk.npz").tocsc()
    su_path = d / "Su_user_user_topk.npz"
    Su = sp.load_npz(su_path).tocsc() if su_path.exists() else None
    id2user = np.load(d / "id2user.npy", allow_pickle=True)
    id2beer = np.load(d / "id2beer.npy")
    item_meta = pd.read_csv(d / "item_meta.csv")
    popular = pd.read_csv(d / "popular.csv")
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return Artifacts(X=X, S=S, Su=Su, id2user=id2user, id2beer=id2beer, item_meta=item_meta, popular=popular, meta=meta)


