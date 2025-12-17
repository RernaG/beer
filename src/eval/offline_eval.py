from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data_prep import _combine_key, _iter_csv
from src.models.itemknn import build_item_item_similarity


@dataclass
class LeaveLastOutSplit:
    # user -> (time, beer_beerid)
    last_by_user: Dict[str, Tuple[int, int]]


def _build_leave_last_out_split(
    csv_path: str | Path,
    *,
    chunksize: int,
    max_rows: Optional[int],
) -> LeaveLastOutSplit:
    usecols = ["review_profilename", "beer_beerid", "review_time", "review_overall"]
    last: Dict[str, Tuple[int, int]] = {}
    for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
        chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_time"])
        for row in chunk.itertuples(index=False):
            user = str(row.review_profilename)
            beer_id = int(row.beer_beerid)
            t = int(row.review_time)
            prev = last.get(user)
            if prev is None or t >= prev[0]:
                last[user] = (t, beer_id)
    return LeaveLastOutSplit(last_by_user=last)


def _filter_matrix_with_masks(
    X: sp.csr_matrix,
    *,
    min_user_ratings: int,
    min_item_ratings: int,
    max_iter: int = 10,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    返回 (X_filt, keep_users_mask, keep_items_mask)；mask是相对原始X的。
    """
    X = X.tocsr()
    keep_users = np.ones(X.shape[0], dtype=bool)
    keep_items = np.ones(X.shape[1], dtype=bool)

    for _ in range(max_iter):
        user_cnt = np.asarray(X.getnnz(axis=1)).ravel()
        item_cnt = np.asarray(X.getnnz(axis=0)).ravel()
        new_keep_users_local = user_cnt >= min_user_ratings
        new_keep_items_local = item_cnt >= min_item_ratings

        # 映射到原mask空间
        ku_new = keep_users.copy()
        ki_new = keep_items.copy()
        ku_new[keep_users] = new_keep_users_local
        ki_new[keep_items] = new_keep_items_local

        if ku_new.sum() == keep_users.sum() and ki_new.sum() == keep_items.sum():
            keep_users = ku_new
            keep_items = ki_new
            break

        keep_users = ku_new
        keep_items = ki_new
        X = X[new_keep_users_local][:, new_keep_items_local].tocsr()

    X_filt = X
    return X_filt, keep_users, keep_items


def evaluate_leave_last_out(
    *,
    csv_path: str | Path,
    chunksize: int = 200_000,
    max_rows: Optional[int] = None,
    topk: int = 200,
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
    max_users: int = 20_000,
    k_list: list[int] = [10, 20, 50],
    block_size: int = 256,
) -> pd.DataFrame:
    """
    时间切分留一法评估：每个用户留最后一条交互作为测试。
    输出 HitRate@K / Recall@K（对单个测试物品二者等价）。
    """
    csv_path = Path(csv_path)
    split = _build_leave_last_out_split(csv_path, chunksize=chunksize, max_rows=max_rows)

    # pass2: build train interactions excluding held-out row (user,last_time,last_beer)
    usecols = ["review_profilename", "beer_beerid", "review_time", "review_overall"]

    user2id: Dict[str, int] = {}
    item2id: Dict[int, int] = {}
    id2user: list[str] = []
    id2beer: list[int] = []

    # train: (uid,iid) -> latest (time, rating)
    latest: Dict[int, Tuple[int, float]] = {}
    # holdout: uid -> iid (based on global mapping)
    holdout_uid_iid: Dict[int, int] = {}

    for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
        chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_time", "review_overall"])
        for row in chunk.itertuples(index=False):
            user = str(row.review_profilename)
            beer_id = int(row.beer_beerid)
            t = int(row.review_time)
            r = float(row.review_overall)

            uid = user2id.get(user)
            if uid is None:
                uid = len(id2user)
                user2id[user] = uid
                id2user.append(user)

            iid = item2id.get(beer_id)
            if iid is None:
                iid = len(id2beer)
                item2id[beer_id] = iid
                id2beer.append(beer_id)

            last_t, last_beer = split.last_by_user.get(user, (-1, -1))
            if t == last_t and beer_id == last_beer:
                holdout_uid_iid[uid] = iid
                continue

            k = _combine_key(uid, iid)
            prev = latest.get(k)
            if prev is None or t >= prev[0]:
                latest[k] = (t, r)

    if len(latest) == 0:
        return pd.DataFrame({"error": ["no interactions after split"]})

    keys = np.fromiter(latest.keys(), dtype=np.uint64, count=len(latest))
    vals = np.fromiter((v[1] for v in latest.values()), dtype=np.float32, count=len(latest))
    rows = (keys >> np.uint64(32)).astype(np.int64)
    cols = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(len(id2user), len(id2beer))).tocsr()

    # filter
    X_filt, keep_users, keep_items = _filter_matrix_with_masks(
        X, min_user_ratings=min_user_ratings, min_item_ratings=min_item_ratings
    )

    # build old->new index maps
    user_old_to_new = -np.ones(len(id2user), dtype=np.int64)
    item_old_to_new = -np.ones(len(id2beer), dtype=np.int64)
    user_old_to_new[np.where(keep_users)[0]] = np.arange(int(keep_users.sum()), dtype=np.int64)
    item_old_to_new[np.where(keep_items)[0]] = np.arange(int(keep_items.sum()), dtype=np.int64)

    # build similarity on filtered train
    S = build_item_item_similarity(X_filt, topk=topk, block_size=block_size)

    # evaluate up to max_users users that have holdout and are kept
    k_list_sorted = sorted(set(k_list))
    k_max = max(k_list_sorted)

    hits = {k: 0 for k in k_list_sorted}
    n_eval = 0

    # iterate users deterministically
    for uid_old, iid_old in holdout_uid_iid.items():
        uid_new = int(user_old_to_new[uid_old])
        iid_new = int(item_old_to_new[iid_old])
        if uid_new < 0 or iid_new < 0:
            continue

        user_row = X_filt.getrow(uid_new)
        rated_items = user_row.indices
        rated_scores = user_row.data.astype(np.float32, copy=False)
        if rated_items.size == 0:
            continue

        n_items = X_filt.shape[1]
        scores = np.zeros(n_items, dtype=np.float32)

        for item_idx, r in zip(rated_items, rated_scores):
            col = S.getcol(int(item_idx))
            if col.nnz == 0:
                continue
            idx = col.indices
            sim = col.data
            scores[idx] += sim * r

        scores[rated_items] = -np.inf
        # top-k_max
        if k_max >= n_items:
            rec_idx = np.argsort(-scores)
        else:
            rec_idx = np.argpartition(scores, -k_max)[-k_max:]
            rec_idx = rec_idx[np.argsort(-scores[rec_idx])]

        n_eval += 1
        rec_list = rec_idx[:k_max].tolist()
        for k in k_list_sorted:
            if iid_new in rec_list[:k]:
                hits[k] += 1

        if n_eval >= max_users:
            break

    if n_eval == 0:
        return pd.DataFrame({"error": ["no evaluable users after filtering"]})

    rows_out = []
    for k in k_list_sorted:
        hr = hits[k] / n_eval
        rows_out.append({"K": k, "n_eval_users": n_eval, "HitRate@K": hr, "Recall@K": hr})
    return pd.DataFrame(rows_out)


def evaluate_popular_leave_last_out(
    *,
    csv_path: str | Path,
    chunksize: int = 200_000,
    max_rows: Optional[int] = None,
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
    max_users: int = 20_000,
    k_list: list[int] = [10, 20, 50],
) -> pd.DataFrame:
    """
    热门榜 baseline：用训练集的全局热门Top-K，对每个用户的holdout物品做命中率评估。
    留一法时间切分与 evaluate_leave_last_out 保持一致。
    """
    csv_path = Path(csv_path)
    split = _build_leave_last_out_split(csv_path, chunksize=chunksize, max_rows=max_rows)

    # pass2: build train interactions excluding held-out
    usecols = ["review_profilename", "beer_beerid", "review_time", "review_overall"]

    user2id: Dict[str, int] = {}
    item2id: Dict[int, int] = {}
    id2user: list[str] = []
    id2beer: list[int] = []

    latest: Dict[int, Tuple[int, float]] = {}
    holdout_uid_iid: Dict[int, int] = {}

    for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
        chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_time", "review_overall"])
        for row in chunk.itertuples(index=False):
            user = str(row.review_profilename)
            beer_id = int(row.beer_beerid)
            t = int(row.review_time)
            r = float(row.review_overall)

            uid = user2id.get(user)
            if uid is None:
                uid = len(id2user)
                user2id[user] = uid
                id2user.append(user)

            iid = item2id.get(beer_id)
            if iid is None:
                iid = len(id2beer)
                item2id[beer_id] = iid
                id2beer.append(beer_id)

            last_t, last_beer = split.last_by_user.get(user, (-1, -1))
            if t == last_t and beer_id == last_beer:
                holdout_uid_iid[uid] = iid
                continue

            k = _combine_key(uid, iid)
            prev = latest.get(k)
            if prev is None or t >= prev[0]:
                latest[k] = (t, r)

    if len(latest) == 0:
        return pd.DataFrame({"error": ["no interactions after split"]})

    keys = np.fromiter(latest.keys(), dtype=np.uint64, count=len(latest))
    vals = np.fromiter((v[1] for v in latest.values()), dtype=np.float32, count=len(latest))
    rows = (keys >> np.uint64(32)).astype(np.int64)
    cols = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(len(id2user), len(id2beer))).tocsr()

    X_filt, keep_users, keep_items = _filter_matrix_with_masks(
        X, min_user_ratings=min_user_ratings, min_item_ratings=min_item_ratings
    )

    # old->new maps
    user_old_to_new = -np.ones(len(id2user), dtype=np.int64)
    item_old_to_new = -np.ones(len(id2beer), dtype=np.int64)
    user_old_to_new[np.where(keep_users)[0]] = np.arange(int(keep_users.sum()), dtype=np.int64)
    item_old_to_new[np.where(keep_items)[0]] = np.arange(int(keep_items.sum()), dtype=np.int64)

    # popular list from training
    pop_item_idx = np.argsort(-np.asarray(X_filt.getnnz(axis=0)).ravel())

    k_list_sorted = sorted(set(k_list))
    k_max = max(k_list_sorted)
    pop_topk = pop_item_idx[:k_max].tolist()
    pop_set_by_k = {k: set(pop_topk[:k]) for k in k_list_sorted}

    hits = {k: 0 for k in k_list_sorted}
    n_eval = 0

    for uid_old, iid_old in holdout_uid_iid.items():
        uid_new = int(user_old_to_new[uid_old])
        iid_new = int(item_old_to_new[iid_old])
        if uid_new < 0 or iid_new < 0:
            continue
        n_eval += 1
        for k in k_list_sorted:
            if iid_new in pop_set_by_k[k]:
                hits[k] += 1
        if n_eval >= max_users:
            break

    if n_eval == 0:
        return pd.DataFrame({"error": ["no evaluable users after filtering"]})

    rows_out = []
    for k in k_list_sorted:
        hr = hits[k] / n_eval
        rows_out.append({"K": k, "n_eval_users": n_eval, "HitRate@K": hr, "Recall@K": hr})
    return pd.DataFrame(rows_out)


