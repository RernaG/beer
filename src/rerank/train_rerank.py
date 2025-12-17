from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD

from src.data_prep import _combine_key, _iter_csv
from src.data_prep import compute_popular
from src.models.itemknn import build_item_item_similarity
from src.models.userknn import build_user_user_similarity
from src.rerank.features import FeatureBuilder, FeatureConfig, SVDCache
from src.rerank.torch_rerank import MLPReranker, TorchRerankArtifacts, save_rerank_pt


@dataclass
class Holdout:
    # user -> (time, beer_id, rating)
    last_by_user: Dict[str, Tuple[int, int, float]]


def _build_holdout(csv_path: str | Path, *, chunksize: int, max_rows: Optional[int]) -> Holdout:
    usecols = ["review_profilename", "beer_beerid", "review_time", "review_overall"]
    last: Dict[str, Tuple[int, int, float]] = {}
    for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
        chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_time", "review_overall"])
        for row in chunk.itertuples(index=False):
            user = str(row.review_profilename)
            beer_id = int(row.beer_beerid)
            t = int(row.review_time)
            r = float(row.review_overall)
            prev = last.get(user)
            if prev is None or t >= prev[0]:
                last[user] = (t, beer_id, r)
    return Holdout(last_by_user=last)


def _filter_matrix_with_masks(
    X: sp.csr_matrix,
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
        new_keep_users_local = user_cnt >= min_user_ratings
        new_keep_items_local = item_cnt >= min_item_ratings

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

    return X, keep_users, keep_items


def _label_from_rating(r: float) -> Optional[int]:
    # 显式阈值：>=4 正；<=2 负；=3 丢弃；其余丢弃（保持简单）
    if r >= 4.0:
        return 1
    if r <= 2.0:
        return 0
    return None


def _score_itemcf_user(X: sp.csr_matrix, S: sp.csc_matrix, uid: int, *, neighbor_topk: Optional[int], topm: int) -> tuple[np.ndarray, np.ndarray]:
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


def _score_usercf_user(X: sp.csr_matrix, Su: sp.csc_matrix, uid: int, *, topk_users: int, topm: int) -> tuple[np.ndarray, np.ndarray]:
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


def train_reranker(
    *,
    csv_path: str | Path,
    out_dir: str | Path,
    chunksize: int = 200_000,
    max_rows: Optional[int] = None,
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
    topk_items: int = 200,
    topk_users: int = 200,
    block_size: int = 256,
    cand_per_source: int = 200,
    neg_per_pos: int = 5,
    alpha: float = 0.7,
    max_users: int = 50_000,
    svd_dim: int = 32,
    style_dim: int = 64,
    random_seed: int = 42,
    epochs: int = 5,
    batch_size: int = 8192,
    lr: float = 1e-3,
    device: Optional[str] = None,
) -> Path:
    """
    训练两阶段重排器（MLP）：\n
    - 留一法：每个用户最后一条作为 holdout\n
    - 标签：>=4 正，<=2 负，=3 丢弃\n
    - 负采样：从召回候选中采难负样本（排除用户训练历史与正样本）\n
    """
    rng = np.random.default_rng(random_seed)
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hold = _build_holdout(csv_path, chunksize=chunksize, max_rows=max_rows)

    # 优先复用 out_dir 中已有的 artifacts 映射（保证训练/推断 item_idx、user_idx 一致）
    id2user_path = out_dir / "id2user.npy"
    id2beer_path = out_dir / "id2beer.npy"
    x_path = out_dir / "X_train.npz"
    use_existing_artifacts = id2user_path.exists() and id2beer_path.exists() and x_path.exists()

    usecols = ["review_profilename", "beer_beerid", "review_time", "review_overall"]

    if use_existing_artifacts:
        id2user_arr = np.load(id2user_path, allow_pickle=True)
        id2beer_arr = np.load(id2beer_path)
        user2idx = {str(u): i for i, u in enumerate(id2user_arr.tolist())}
        beer2idx = {int(b): i for i, b in enumerate(id2beer_arr.tolist())}

        latest: Dict[int, Tuple[int, float]] = {}
        holdout_uid_iid_label: Dict[int, Tuple[int, int]] = {}

        for chunk in _iter_csv(csv_path, chunksize=chunksize, usecols=usecols, max_rows=max_rows):
            chunk = chunk.dropna(subset=["review_profilename", "beer_beerid", "review_time", "review_overall"])
            for row in chunk.itertuples(index=False):
                user = str(row.review_profilename)
                beer_id = int(row.beer_beerid)
                t = int(row.review_time)
                r = float(row.review_overall)

                uid = user2idx.get(user)
                iid = beer2idx.get(beer_id)
                if uid is None or iid is None:
                    continue

                last_t, last_beer, last_r = hold.last_by_user.get(user, (-1, -1, np.nan))
                if t == last_t and beer_id == last_beer:
                    lab = _label_from_rating(last_r)
                    if lab is not None:
                        holdout_uid_iid_label[int(uid)] = (int(iid), int(lab))
                    continue

                k = _combine_key(int(uid), int(iid))
                prev = latest.get(k)
                if prev is None or t >= prev[0]:
                    latest[k] = (t, r)

        if len(latest) == 0:
            raise RuntimeError("no interactions after removing holdout (within artifacts mapping)")

        keys = np.fromiter(latest.keys(), dtype=np.uint64, count=len(latest))
        vals = np.fromiter((v[1] for v in latest.values()), dtype=np.float32, count=len(latest))
        rows = (keys >> np.uint64(32)).astype(np.int64)
        cols = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        X_filt = sp.coo_matrix((vals, (rows, cols)), shape=(len(id2user_arr), len(id2beer_arr))).tocsr()

        # sims：若已有就直接用，否则按当前 X_filt 重算
        s_path = out_dir / "S_item_item_topk.npz"
        if s_path.exists():
            S = sp.load_npz(s_path).tocsc()
            if S.shape != (X_filt.shape[1], X_filt.shape[1]):
                S = build_item_item_similarity(X_filt, topk=topk_items, block_size=block_size)
        else:
            S = build_item_item_similarity(X_filt, topk=topk_items, block_size=block_size)

        su_path = out_dir / "Su_user_user_topk.npz"
        if su_path.exists():
            Su = sp.load_npz(su_path).tocsc()
            if Su.shape != (X_filt.shape[0], X_filt.shape[0]):
                Su = build_user_user_similarity(X_filt, topk_users=topk_users, block_size=block_size)
        else:
            Su = build_user_user_similarity(X_filt, topk_users=topk_users, block_size=block_size)

        keep_users = np.ones(X_filt.shape[0], dtype=bool)
        keep_items = np.ones(X_filt.shape[1], dtype=bool)

    else:
        # fallback：无 artifacts 时，重建映射 + 过滤
        user2id: Dict[str, int] = {}
        item2id: Dict[int, int] = {}
        id2user: list[str] = []
        id2beer: list[int] = []

        latest: Dict[int, Tuple[int, float]] = {}
        holdout_uid_iid_label = {}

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

                last_t, last_beer, last_r = hold.last_by_user.get(user, (-1, -1, np.nan))
                if t == last_t and beer_id == last_beer:
                    lab = _label_from_rating(last_r)
                    if lab is not None:
                        holdout_uid_iid_label[int(uid)] = (int(iid), int(lab))
                    continue

                k = _combine_key(int(uid), int(iid))
                prev = latest.get(k)
                if prev is None or t >= prev[0]:
                    latest[k] = (t, r)

        if len(latest) == 0:
            raise RuntimeError("no interactions after removing holdout")

        keys = np.fromiter(latest.keys(), dtype=np.uint64, count=len(latest))
        vals = np.fromiter((v[1] for v in latest.values()), dtype=np.float32, count=len(latest))
        rows = (keys >> np.uint64(32)).astype(np.int64)
        cols = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        X = sp.coo_matrix((vals, (rows, cols)), shape=(len(id2user), len(id2beer))).tocsr()

        X_filt, keep_users, keep_items = _filter_matrix_with_masks(
            X, min_user_ratings=min_user_ratings, min_item_ratings=min_item_ratings
        )

        # remap holdout ids after filtering
        user_old_to_new = -np.ones(len(id2user), dtype=np.int64)
        item_old_to_new = -np.ones(len(id2beer), dtype=np.int64)
        user_old_to_new[np.where(keep_users)[0]] = np.arange(int(keep_users.sum()), dtype=np.int64)
        item_old_to_new[np.where(keep_items)[0]] = np.arange(int(keep_items.sum()), dtype=np.int64)
        holdout_uid_iid_label = {
            int(user_old_to_new[uid]): (int(item_old_to_new[iid]), int(lab))
            for uid, (iid, lab) in holdout_uid_iid_label.items()
            if int(user_old_to_new[uid]) >= 0 and int(item_old_to_new[iid]) >= 0
        }

        S = build_item_item_similarity(X_filt, topk=topk_items, block_size=block_size)
        Su = build_user_user_similarity(X_filt, topk_users=topk_users, block_size=block_size)

    # optional SVD factors
    feature_cfg = FeatureConfig(style_dim=style_dim, use_svd=True, svd_dim=svd_dim)
    svd_cache: Optional[SVDCache] = None
    if feature_cfg.use_svd:
        svd = TruncatedSVD(n_components=svd_dim, random_state=random_seed)
        user_f = svd.fit_transform(X_filt)  # (n_users, k)
        item_f = svd.components_.T.astype(np.float32, copy=False)  # (n_items, k)
        svd_cache = SVDCache(user_factors=user_f.astype(np.float32, copy=False), item_factors=item_f)

    # Build training samples
    # For each user:
    # - if holdout label exists after filtering: create one labeled instance for holdout item
    # - sample negatives from candidate set (hard negatives)
    n_items = X_filt.shape[1]

    # Need lightweight artifacts-like wrapper for feature builder
    if not use_existing_artifacts:
        id2beer_arr = np.asarray([id2beer[i] for i in np.where(keep_items)[0]], dtype=np.int64)
        id2user_arr = np.asarray([id2user[i] for i in np.where(keep_users)[0]], dtype=object)
    # else: already loaded id2user_arr/id2beer_arr above

    popular_df = compute_popular(X_filt, id2beer_arr)

    meta_path = out_dir / "item_meta.csv"
    if meta_path.exists():
        item_meta_df = pd.read_csv(meta_path)
        item_meta_df = item_meta_df[item_meta_df["beer_beerid"].isin(set(id2beer_arr.tolist()))].copy()
    else:
        item_meta_df = pd.DataFrame({"beer_beerid": id2beer_arr})

    from src.artifacts import Artifacts  # local import to avoid circular import

    art = Artifacts(X=X_filt, S=S, Su=Su, id2user=id2user_arr, id2beer=id2beer_arr, item_meta=item_meta_df, popular=popular_df, meta={})
    fb = FeatureBuilder(artifacts=art, cfg=feature_cfg, svd_cache=svd_cache)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    n_used = 0
    for uid, (iid, lab) in holdout_uid_iid_label.items():
        if int(uid) < 0 or int(iid) < 0:
            continue

        # candidate recall from both sources
        item_idx_i, item_sc_i = _score_itemcf_user(X_filt, S, uid, neighbor_topk=None, topm=cand_per_source)
        item_idx_u, item_sc_u = _score_usercf_user(X_filt, Su, uid, topk_users=topk_users, topm=cand_per_source)

        itemcf_map = {int(i): float(s) for i, s in zip(item_idx_i.tolist(), item_sc_i.tolist())}
        usercf_map = {int(i): float(s) for i, s in zip(item_idx_u.tolist(), item_sc_u.tolist())}

        cand = set(itemcf_map.keys()) | set(usercf_map.keys())
        cand.add(int(iid))  # ensure holdout present

        # pick negatives from candidates (hard negatives)
        # exclude user's train history and holdout positive (if any)
        user_hist = set(X_filt.getrow(uid).indices.tolist())
        neg_pool = [c for c in cand if c not in user_hist and c != int(iid)]

        # build one labeled sample for holdout item (pos or neg)
        x_pos = fb.build_one(
            user_idx=uid,
            item_idx=int(iid),
            itemcf_score=itemcf_map.get(int(iid), 0.0),
            usercf_score=usercf_map.get(int(iid), 0.0),
            alpha=alpha,
        )
        X_list.append(x_pos)
        y_list.append(int(lab))

        # if holdout is positive, sample negatives; if holdout is negative, still sample a few additional negatives to stabilize
        k_neg = int(neg_per_pos) if int(lab) == 1 else max(1, int(neg_per_pos // 2))
        if len(neg_pool) > 0 and k_neg > 0:
            if len(neg_pool) <= k_neg:
                neg_items = neg_pool
            else:
                neg_items = rng.choice(np.asarray(neg_pool, dtype=np.int64), size=k_neg, replace=False).tolist()

            for ni in neg_items:
                x_neg = fb.build_one(
                    user_idx=uid,
                    item_idx=int(ni),
                    itemcf_score=itemcf_map.get(int(ni), 0.0),
                    usercf_score=usercf_map.get(int(ni), 0.0),
                    alpha=alpha,
                )
                X_list.append(x_neg)
                y_list.append(0)

        n_used += 1
        if n_used >= max_users:
            break

    if len(X_list) == 0:
        raise RuntimeError("no training samples (check thresholds and filtering)")

    X_train = np.stack(X_list, axis=0).astype(np.float32)
    y_train = np.asarray(y_list, dtype=np.int64)

    # -------- PyTorch MLP training (GPU if available) --------
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)

    # standardize
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X_train - mean) / std

    Xt = torch.from_numpy(Xn.astype(np.float32, copy=False))
    yt = torch.from_numpy(y_train.astype(np.float32, copy=False))

    # simple train/val split
    n = Xt.shape[0]
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(0.1 * n))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]

    X_tr, y_tr = Xt[tr_idx], yt[tr_idx]
    X_val, y_val = Xt[val_idx], yt[val_idx]

    model = MLPReranker(in_dim=X_tr.shape[1], hidden1=256, hidden2=128, dropout=0.1).to(torch_device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    crit = torch.nn.BCEWithLogitsLoss()

    best_state = None
    best_val = float("inf")
    patience = 2
    bad = 0

    for _epoch in range(int(epochs)):
        model.train()
        # mini-batch
        perm = torch.randperm(X_tr.shape[0])
        for i in range(0, X_tr.shape[0], int(batch_size)):
            b = perm[i : i + int(batch_size)]
            xb = X_tr[b].to(torch_device)
            yb = y_tr[b].to(torch_device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        # val
        model.eval()
        with torch.no_grad():
            logits = model(X_val.to(torch_device))
            val_loss = float(crit(logits, y_val.to(torch_device)).detach().cpu().item())

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out_path = out_dir / "rerank_model.pt"
    art_out = TorchRerankArtifacts(
        feature_cfg=feature_cfg,
        alpha=float(alpha),
        scaler_mean=mean,
        scaler_std=std,
        model_state=best_state,
        in_dim=int(X_tr.shape[1]),
        hidden1=256,
        hidden2=128,
        dropout=0.1,
        svd_cache=svd_cache,
    )
    save_rerank_pt(out_path, art_out)
    return out_path


