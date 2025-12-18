from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def _topk_filter(
    idx: np.ndarray,
    sim: np.ndarray,
    *,
    k: int,
    min_sim: float,
) -> tuple[np.ndarray, np.ndarray]:
    if min_sim > 0:
        m = sim >= min_sim
        idx = idx[m]
        sim = sim[m]

    if idx.size == 0:
        return idx.astype(np.int32, copy=False), sim.astype(np.float32, copy=False)

    if idx.size > k:
        top = np.argpartition(sim, -k)[-k:]
        idx = idx[top]
        sim = sim[top]

    if idx.size > 1:
        order = np.argsort(-sim)
        idx = idx[order]
        sim = sim[order]

    return idx.astype(np.int32, copy=False), sim.astype(np.float32, copy=False)


def build_user_user_similarity(
    X: sp.csr_matrix,
    *,
    topk_users: int = 200,
    min_sim: float = 0.0,
    remove_self: bool = True,
    block_size: int = 256,
) -> sp.csc_matrix:
    """
    User-User 余弦相似度（分块 + Top-K裁剪）：

    - 将每个用户的评分向量做 L2 归一化：Xn = diag(1/||row||) * X
    - 分块计算：Sb = Xn @ Xn[block].T，得到 (n_users x block) 的相似度块
    - 对每个目标用户列即时保留 Top-K 相似用户，写入 CSC

    返回：Su (n_users x n_users) CSC，每列按相似度降序存储。
    """
    if topk_users <= 0:
        raise ValueError("topk_users must be > 0")
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    X = X.tocsr().astype(np.float32)
    n_users, _n_items = X.shape
    if n_users == 0:
        return sp.csc_matrix((0, 0), dtype=np.float32)

    # row normalize: Xn = D @ X
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=1)).ravel()).astype(np.float32)
    inv = 1.0 / np.maximum(norms, np.float32(1e-12))
    D = sp.diags(inv, offsets=0, format="csr", dtype=np.float32)
    Xn = (D @ X).tocsr()

    indptr = np.zeros(n_users + 1, dtype=np.int64)
    indices_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []
    nnz_total = 0

    for j0 in range(0, n_users, block_size):
        j1 = min(n_users, j0 + block_size)
        B = Xn[j0:j1, :].tocsr()
        Sb = (Xn @ B.T).tocsc()  # n_users x block

        for local_j in range(j1 - j0):
            j = j0 + local_j
            start, end = Sb.indptr[local_j], Sb.indptr[local_j + 1]
            idx = Sb.indices[start:end].astype(np.int64, copy=False)
            sim = Sb.data[start:end].astype(np.float32, copy=False)

            if remove_self and idx.size:
                m = idx != j
                idx = idx[m]
                sim = sim[m]

            idx2, sim2 = _topk_filter(idx, sim, k=topk_users, min_sim=min_sim)
            indices_chunks.append(idx2)
            data_chunks.append(sim2)
            nnz_total += int(idx2.size)
            indptr[j + 1] = nnz_total

    indices = np.concatenate(indices_chunks) if indices_chunks else np.array([], dtype=np.int32)
    data = np.concatenate(data_chunks) if data_chunks else np.array([], dtype=np.float32)
    return sp.csc_matrix((data, indices, indptr), shape=(n_users, n_users), dtype=np.float32)


@dataclass
class UserKNNModel:
    Su: sp.csc_matrix  # users x users

    def similar_users(self, user_idx: int, topn: int = 50) -> tuple[np.ndarray, np.ndarray]:
        col = self.Su.getcol(int(user_idx))
        if col.nnz == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        idx = col.indices.astype(np.int64, copy=False)
        sim = col.data.astype(np.float32, copy=False)
        if idx.size > topn:
            idx = idx[:topn]
            sim = sim[:topn]
        return idx, sim

    def save(self, path: str | Path) -> None:
        sp.save_npz(path, self.Su)

    @staticmethod
    def load(path: str | Path) -> "UserKNNModel":
        Su = sp.load_npz(path).tocsc()
        return UserKNNModel(Su=Su)




