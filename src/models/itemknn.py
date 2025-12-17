from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp


def normalize_columns_l2(X: sp.spmatrix) -> sp.csc_matrix:
    """
    对列做 L2 归一化（稀疏友好）。
    返回 CSC，便于后续列访问。
    """
    X = X.tocsr(copy=True).astype(np.float32)
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=0)).ravel()).astype(np.float32)
    inv = 1.0 / np.maximum(norms, np.float32(1e-12))
    D = sp.diags(inv, offsets=0, format="csr", dtype=np.float32)
    return (X @ D).tocsc()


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


def build_item_item_similarity(
    X: sp.csr_matrix,
    *,
    topk: int = 200,
    min_sim: float = 0.0,
    remove_self: bool = True,
    block_size: int = 256,
) -> sp.csc_matrix:
    """
    Item-Item 余弦相似度（可扩展实现）：

    - 先做列 L2 归一化：Xn = X * diag(1/||col||)
    - 再分块计算：Sb = Xn^T @ Xn[:, block]  (items x block)
    - 每列即时 Top-K 裁剪后写入 CSC，避免一次性生成完整 items×items 矩阵。

    参数：
    - X: users x items (CSR)
    - topk: 每个物品保留的相似邻居数
    - block_size: 分块列数，越大越快但峰值内存更高
    - 返回: items x items (CSC)，每列按相似度降序存储
    """
    if topk <= 0:
        raise ValueError("topk must be > 0")
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    X = X.tocsr().astype(np.float32)
    n_users, n_items = X.shape
    if n_items == 0:
        return sp.csc_matrix((0, 0), dtype=np.float32)

    # Xn = X * D (列归一化)
    norms = np.sqrt(np.asarray(X.power(2).sum(axis=0)).ravel()).astype(np.float32)
    inv = 1.0 / np.maximum(norms, np.float32(1e-12))
    D = sp.diags(inv, offsets=0, format="csr", dtype=np.float32)
    Xn = (X @ D).tocsr()
    Xt = Xn.T.tocsr()  # items x users

    indptr = np.zeros(n_items + 1, dtype=np.int64)
    indices_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []
    nnz_total = 0

    for j0 in range(0, n_items, block_size):
        j1 = min(n_items, j0 + block_size)
        B = Xn[:, j0:j1]  # users x block
        Sb = (Xt @ B).tocsc()  # items x block (CSC by columns within block)

        for local_j in range(j1 - j0):
            j = j0 + local_j
            start, end = Sb.indptr[local_j], Sb.indptr[local_j + 1]
            idx = Sb.indices[start:end].astype(np.int64, copy=False)
            sim = Sb.data[start:end].astype(np.float32, copy=False)

            if remove_self and idx.size:
                m = idx != j
                idx = idx[m]
                sim = sim[m]

            idx2, sim2 = _topk_filter(idx, sim, k=topk, min_sim=min_sim)
            indices_chunks.append(idx2)
            data_chunks.append(sim2)
            nnz_total += int(idx2.size)
            indptr[j + 1] = nnz_total

    indices = np.concatenate(indices_chunks) if indices_chunks else np.array([], dtype=np.int32)
    data = np.concatenate(data_chunks) if data_chunks else np.array([], dtype=np.float32)
    return sp.csc_matrix((data, indices, indptr), shape=(n_items, n_items), dtype=np.float32)


@dataclass
class ItemKNNModel:
    S: sp.csc_matrix  # items x items

    def similar_items(self, item_idx: int, topn: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """
        返回 (indices, similarities)；已按相似度降序。
        """
        col = self.S.getcol(item_idx)
        if col.nnz == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        idx = col.indices
        sim = col.data
        if idx.size > topn:
            idx = idx[:topn]
            sim = sim[:topn]
        return idx.astype(np.int64, copy=False), sim.astype(np.float32, copy=False)

    def save(self, path: str | Path) -> None:
        sp.save_npz(path, self.S)

    @staticmethod
    def load(path: str | Path) -> "ItemKNNModel":
        S = sp.load_npz(path).tocsc()
        return ItemKNNModel(S=S)


