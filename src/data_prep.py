from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

DedupStrategy = Literal["latest", "mean", "none"]


@dataclass
class PreparedData:
    X: sp.csr_matrix  # users x items
    id2user: np.ndarray  # dtype=object
    id2beer: np.ndarray  # dtype=np.int64 (beer_beerid)
    item_meta: pd.DataFrame  # columns: beer_beerid, beer_name, beer_style, beer_abv, brewery_id, brewery_name
    popular: pd.DataFrame  # columns: beer_beerid, item_idx, count, mean_rating, score


def _combine_key(u: int, i: int) -> int:
    # pack two uint32 into one uint64-ish python int
    return (u << 32) | i


def _split_key(k: int) -> Tuple[int, int]:
    return (k >> 32), (k & 0xFFFFFFFF)


def _iter_csv(
    csv_path: str | Path,
    chunksize: int,
    usecols: list[str],
    max_rows: Optional[int] = None,
) -> Iterable[pd.DataFrame]:
    read_rows = 0
    # 说明：不强制指定 dtype（原始 CSV 可能有缺失/混合类型），避免 read_csv 因类型不一致直接报错。
    # 性能关键路径在于 chunksize + dropna + itertuples(name=None)。
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize, low_memory=False):
        if max_rows is not None:
            remaining = max_rows - read_rows
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining].copy()
        read_rows += len(chunk)
        yield chunk


def build_interactions(
    csv_path: str | Path,
    *,
    chunksize: int = 200_000,
    max_rows: Optional[int] = None,
    dedup: DedupStrategy = "latest",
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
) -> PreparedData:
    """
    从 beer_reviews.csv 流式构建 user-item 稀疏矩阵。

    默认 dedup='latest'：同一用户对同一啤酒多条记录，按 review_time 取最新一条。
    注意：该策略需要在内存中保存 (user,item)->(time,rating)，对全量数据会占用一定内存。
    """
    csv_path = Path(csv_path)
    usecols = [
        "review_profilename",
        "beer_beerid",
        "review_time",
        "review_overall",
        "beer_name",
        "beer_style",
        "beer_abv",
        "brewery_id",
        "brewery_name",
    ]

    user2id: Dict[str, int] = {}
    item2id: Dict[int, int] = {}
    id2user: list[str] = []
    id2beer: list[int] = []

    # beer_beerid -> meta dict (use first non-null seen)
    meta: Dict[int, dict] = {}

    if dedup == "latest":
        # key -> (time, rating)
        latest: Dict[int, Tuple[int, float]] = {}
        for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
            chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_overall", "review_time"])
            # pandas 读入后的列顺序可能按原CSV排列；这里强制按 usecols 排序，保证 itertuples 解包顺序正确
            chunk = chunk[usecols]
            # itertuples(name=None) 比属性访问更快
            for (
                review_profilename,
                beer_beerid_raw,
                review_time_raw,
                review_overall_raw,
                beer_name,
                beer_style,
                beer_abv,
                brewery_id,
                brewery_name,
            ) in chunk.itertuples(index=False, name=None):
                user = str(review_profilename)
                beer_beerid = int(beer_beerid_raw)
                t = int(review_time_raw)
                r = float(review_overall_raw)

                uid = user2id.get(user)
                if uid is None:
                    uid = len(id2user)
                    user2id[user] = uid
                    id2user.append(user)

                iid = item2id.get(beer_beerid)
                if iid is None:
                    iid = len(id2beer)
                    item2id[beer_beerid] = iid
                    id2beer.append(beer_beerid)

                if beer_beerid not in meta:
                    meta[beer_beerid] = {
                        "beer_beerid": beer_beerid,
                        "beer_name": beer_name,
                        "beer_style": beer_style,
                        "beer_abv": beer_abv,
                        "brewery_id": brewery_id,
                        "brewery_name": brewery_name,
                    }

                k = _combine_key(uid, iid)
                prev = latest.get(k)
                if prev is None or t >= prev[0]:
                    latest[k] = (t, r)

        keys = np.fromiter(latest.keys(), dtype=np.uint64, count=len(latest))
        vals = np.fromiter((v[1] for v in latest.values()), dtype=np.float32, count=len(latest))
        rows = (keys >> np.uint64(32)).astype(np.int64)
        cols = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        X = sp.coo_matrix((vals, (rows, cols)), shape=(len(id2user), len(id2beer))).tocsr()

    elif dedup == "mean":
        rows_l: list[int] = []
        cols_l: list[int] = []
        vals_l: list[float] = []
        for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
            chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_overall"])
            chunk = chunk[usecols]
            for (
                review_profilename,
                beer_beerid_raw,
                _review_time_raw,
                review_overall_raw,
                beer_name,
                beer_style,
                beer_abv,
                brewery_id,
                brewery_name,
            ) in chunk.itertuples(index=False, name=None):
                user = str(review_profilename)
                beer_beerid = int(beer_beerid_raw)
                r = float(review_overall_raw)

                uid = user2id.get(user)
                if uid is None:
                    uid = len(id2user)
                    user2id[user] = uid
                    id2user.append(user)

                iid = item2id.get(beer_beerid)
                if iid is None:
                    iid = len(id2beer)
                    item2id[beer_beerid] = iid
                    id2beer.append(beer_beerid)

                if beer_beerid not in meta:
                    meta[beer_beerid] = {
                        "beer_beerid": beer_beerid,
                        "beer_name": beer_name,
                        "beer_style": beer_style,
                        "beer_abv": beer_abv,
                        "brewery_id": brewery_id,
                        "brewery_name": brewery_name,
                    }

                rows_l.append(uid)
                cols_l.append(iid)
                vals_l.append(r)

        coo = sp.coo_matrix(
            (np.asarray(vals_l, dtype=np.float32), (rows_l, cols_l)), shape=(len(id2user), len(id2beer))
        )
        # mean aggregate duplicates: sum / count
        summed = coo.tocsr()
        summed.sum_duplicates()
        counted = sp.csr_matrix((np.ones_like(coo.data, dtype=np.float32), (coo.row, coo.col)), shape=coo.shape)
        counted.sum_duplicates()
        inv_counted = counted.copy()
        inv_counted.data = 1.0 / inv_counted.data
        X = summed.multiply(inv_counted).tocsr()

    else:  # dedup == "none"
        rows_l: list[int] = []
        cols_l: list[int] = []
        vals_l: list[float] = []
        for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
            chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_overall"])
            chunk = chunk[usecols]
            for (
                review_profilename,
                beer_beerid_raw,
                _review_time_raw,
                review_overall_raw,
                beer_name,
                beer_style,
                beer_abv,
                brewery_id,
                brewery_name,
            ) in chunk.itertuples(index=False, name=None):
                user = str(review_profilename)
                beer_beerid = int(beer_beerid_raw)
                r = float(review_overall_raw)

                uid = user2id.get(user)
                if uid is None:
                    uid = len(id2user)
                    user2id[user] = uid
                    id2user.append(user)

                iid = item2id.get(beer_beerid)
                if iid is None:
                    iid = len(id2beer)
                    item2id[beer_beerid] = iid
                    id2beer.append(beer_beerid)

                if beer_beerid not in meta:
                    meta[beer_beerid] = {
                        "beer_beerid": beer_beerid,
                        "beer_name": beer_name,
                        "beer_style": beer_style,
                        "beer_abv": beer_abv,
                        "brewery_id": brewery_id,
                        "brewery_name": brewery_name,
                    }

                rows_l.append(uid)
                cols_l.append(iid)
                vals_l.append(r)

        X = sp.coo_matrix((np.asarray(vals_l, dtype=np.float32), (rows_l, cols_l)), shape=(len(id2user), len(id2beer))).tocsr()

    # 过滤稀疏用户/啤酒（迭代直到稳定）
    id2user_arr = np.asarray(id2user, dtype=object)
    id2beer_arr = np.asarray(id2beer, dtype=np.int64)
    X, id2user_arr, id2beer_arr = filter_min_interactions(
        X, id2user_arr, id2beer_arr, min_user_ratings=min_user_ratings, min_item_ratings=min_item_ratings
    )

    item_meta = pd.DataFrame(list(meta.values()))
    item_meta = item_meta.drop_duplicates(subset=["beer_beerid"]).reset_index(drop=True)

    popular = compute_popular(X, id2beer_arr)
    return PreparedData(X=X, id2user=id2user_arr, id2beer=id2beer_arr, item_meta=item_meta, popular=popular)


def filter_min_interactions(
    X: sp.csr_matrix,
    id2user: np.ndarray,
    id2beer: np.ndarray,
    *,
    min_user_ratings: int,
    min_item_ratings: int,
    max_iter: int = 10,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    X = X.tocsr()
    keep_users = np.ones(X.shape[0], dtype=bool)
    keep_items = np.ones(X.shape[1], dtype=bool)

    for _ in range(max_iter):
        user_cnt = np.asarray(X.getnnz(axis=1)).ravel()
        item_cnt = np.asarray(X.getnnz(axis=0)).ravel()

        new_keep_users = user_cnt >= min_user_ratings
        new_keep_items = item_cnt >= min_item_ratings

        if new_keep_users.sum() == keep_users.sum() and new_keep_items.sum() == keep_items.sum():
            keep_users = new_keep_users
            keep_items = new_keep_items
            break

        keep_users = new_keep_users
        keep_items = new_keep_items
        X = X[keep_users][:, keep_items].tocsr()
        id2user = id2user[keep_users]
        id2beer = id2beer[keep_items]

    return X, id2user, id2beer


def compute_popular(X: sp.csr_matrix, id2beer: np.ndarray) -> pd.DataFrame:
    X = X.tocsr()
    cnt = np.asarray(X.getnnz(axis=0)).ravel().astype(np.int64)
    s = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
    mean = np.divide(s, np.maximum(cnt, 1), dtype=np.float64)
    score = mean * np.log1p(cnt)

    df = pd.DataFrame(
        {
            "beer_beerid": id2beer.astype(np.int64),
            "item_idx": np.arange(len(id2beer), dtype=np.int64),
            "count": cnt,
            "mean_rating": mean,
            "score": score,
        }
    )
    df = df.sort_values(["score", "count"], ascending=False).reset_index(drop=True)
    return df


def save_prepared(out_dir: str | Path, prepared: PreparedData) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sp.save_npz(out_dir / "X_train.npz", prepared.X)
    np.save(out_dir / "id2user.npy", prepared.id2user, allow_pickle=True)
    np.save(out_dir / "id2beer.npy", prepared.id2beer)
    prepared.item_meta.to_csv(out_dir / "item_meta.csv", index=False)
    prepared.popular.to_csv(out_dir / "popular.csv", index=False)

    meta = {
        "n_users": int(prepared.X.shape[0]),
        "n_items": int(prepared.X.shape[1]),
        "nnz": int(prepared.X.nnz),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


