from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.artifacts import Artifacts, load_artifacts
from src.recommenders.hybrid_recommender import HybridRecommender
from src.recommenders.item_recommender import ItemRecommender
from src.recommenders.user_recommender import UserRecommender
from src.recommenders.usercf_recommender import UserCFRecommender


@st.cache_resource(show_spinner=False)
def _load_artifacts_cached(artifacts_dir: str) -> Artifacts:
    return load_artifacts(artifacts_dir)


@st.cache_resource(show_spinner=False)
def _load_hybrid_cached(artifacts_dir: str) -> HybridRecommender:
    art = _load_artifacts_cached(artifacts_dir)
    return HybridRecommender.load(art, artifacts_dir=artifacts_dir)


def _safe_user_info(art: Artifacts, user: str) -> str:
    uid = art.user_to_idx(user)
    if uid is None:
        return "用户不在训练集合中"
    n_rated = int(art.X.getrow(uid).getnnz())
    return f"user_idx={uid} 历史交互数={n_rated}"


def _df_show(df: pd.DataFrame, *, height: int = 380) -> None:
    if df is None:
        st.info("无结果")
        return
    if "error" in df.columns:
        st.error(df["error"].iloc[0])
        return
    st.dataframe(df, use_container_width=True, height=height)


def _user_history_df(art: Artifacts, user: str, *, topn: int = 20) -> pd.DataFrame:
    uid = art.user_to_idx(user)
    if uid is None:
        return pd.DataFrame({"error": [f"用户 {user} 不在训练集合中"]})
    row = art.X.getrow(uid)
    if row.nnz == 0:
        return pd.DataFrame({"error": [f"用户 {user} 没有历史交互"]})

    item_idx = row.indices.astype(np.int64, copy=False)
    rating = row.data.astype(float, copy=False)
    beer_ids = [art.idx_to_beerid(int(i)) for i in item_idx.tolist()]
    df = pd.DataFrame({"beer_beerid": beer_ids, "rating": rating, "item_idx": item_idx})
    df = df.merge(art.item_meta, on="beer_beerid", how="left")
    df = df.sort_values(["rating"], ascending=False).head(int(topn)).reset_index(drop=True)
    return df[
        [
            "beer_beerid",
            "beer_name",
            "beer_style",
            "beer_abv",
            "brewery_name",
            "rating",
        ]
    ]


def _overlap_df(art: Artifacts, itemcf: Optional[pd.DataFrame], usercf: Optional[pd.DataFrame], hybrid: Optional[pd.DataFrame]) -> pd.DataFrame:
    def _get_ids(df: Optional[pd.DataFrame]) -> set[int]:
        if df is None or "error" in df.columns or "beer_beerid" not in df.columns:
            return set()
        return set(int(x) for x in df["beer_beerid"].tolist())

    a = _get_ids(itemcf)
    b = _get_ids(usercf)
    c = _get_ids(hybrid)
    all_ids = sorted(a | b | c)
    if not all_ids:
        return pd.DataFrame({"error": ["无可对比的推荐结果（可能缺少 Su_user_user_topk.npz 或 rerank_model.pt）"]})

    df = pd.DataFrame(
        {
            "beer_beerid": all_ids,
            "in_itemcf": [x in a for x in all_ids],
            "in_usercf": [x in b for x in all_ids],
            "in_hybrid": [x in c for x in all_ids],
        }
    )
    df = df.merge(art.item_meta[["beer_beerid", "beer_name", "beer_style", "brewery_name"]], on="beer_beerid", how="left")
    # sort: all-three first, then two-way, then one-way
    df["overlap_cnt"] = df[["in_itemcf", "in_usercf", "in_hybrid"]].sum(axis=1).astype(int)
    df = df.sort_values(["overlap_cnt", "beer_beerid"], ascending=[False, True]).reset_index(drop=True)
    return df[
        [
            "beer_beerid",
            "beer_name",
            "beer_style",
            "brewery_name",
            "in_itemcf",
            "in_usercf",
            "in_hybrid",
            "overlap_cnt",
        ]
    ]


def main() -> None:
    st.set_page_config(page_title="Beer Recommender Demo", layout="wide")
    st.title("Beer Recommender Demo")
    st.caption("ItemCF / UserCF / Hybrid（ItemCF+UserCF召回 + PyTorch重排）")

    with st.sidebar:
        st.header("配置")
        artifacts_dir = st.text_input("artifacts 目录", value="artifacts")
        topn = st.slider("Top-N", min_value=5, max_value=50, value=10, step=1)
        alpha = st.slider("Hybrid alpha（偏ItemCF）", min_value=0.0, max_value=1.0, value=0.7, step=0.05)
        cand_per_source = st.slider("每路召回候选数 cand_per_source", min_value=50, max_value=500, value=200, step=50)
        topk_users = st.slider("UserCF 相似用户 topk_users", min_value=20, max_value=500, value=200, step=20)
        neighbor_topk = st.selectbox("ItemCF 每个已评分物品使用的邻居上限（可选）", [None, 50, 100, 200], index=0)

        if st.button("清除缓存并重载"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.subheader("用户选择")
        user_query = st.text_input("搜索用户名（包含匹配）", value="")
        try:
            art0 = _load_artifacts_cached(artifacts_dir)
            all_users = [str(u) for u in art0.id2user.tolist()]
        except Exception:
            all_users = []

        candidates = all_users
        if user_query.strip():
            q = user_query.strip().lower()
            candidates = [u for u in all_users if q in u.lower()]
        candidates = candidates[:50]
        if candidates:
            picked = st.selectbox("候选用户（最多50个）", options=candidates, index=0)
            if st.button("使用该用户"):
                st.session_state["user_input"] = picked

        if st.button("随机挑一个用户"):
            try:
                u = str(np.random.default_rng().choice(art0.id2user))
                st.session_state["user_input"] = u
            except Exception as e:
                st.warning(f"加载 artifacts 失败：{e}")

    # Load artifacts
    try:
        art = _load_artifacts_cached(artifacts_dir)
    except Exception as e:
        st.error(f"无法加载 artifacts：{e}")
        st.stop()

    colA, colB = st.columns([1, 1])
    with colA:
        st.subheader("按用户推荐（对比）")
        user = st.text_input("用户名 review_profilename", value=st.session_state.get("user_input", "stcules"), key="user_input")
        st.caption(_safe_user_info(art, user))

        run = st.button("生成推荐", type="primary")

        if run:
            st.markdown("**用户历史（评分/交互）Top**")
            hist = _user_history_df(art, user, topn=20)
            _df_show(hist, height=260)

            c1, c2, c3 = st.columns(3)
            itemcf_df = None
            usercf_df = None
            hybrid_df = None
            with c1:
                st.markdown("**ItemCF**")
                rec = UserRecommender(artifacts=art)
                itemcf_df = rec.recommend(user, topn=topn, neighbor_topk=neighbor_topk)
                _df_show(itemcf_df)
            with c2:
                st.markdown("**UserCF**")
                if art.Su is None:
                    st.warning("未发现 Su_user_user_topk.npz，请先运行：python cli.py train-usercf ...")
                else:
                    rec = UserCFRecommender(artifacts=art)
                    usercf_df = rec.recommend(user, topn=topn, topk_users=topk_users)
                    _df_show(usercf_df)
            with c3:
                st.markdown("**Hybrid（PyTorch重排）**")
                try:
                    rec = _load_hybrid_cached(artifacts_dir)
                    hybrid_df = rec.recommend(
                        user,
                        topn=topn,
                        alpha=alpha,
                        cand_per_source=cand_per_source,
                        topk_users=topk_users,
                        neighbor_topk=neighbor_topk,
                    )
                    _df_show(hybrid_df)
                except FileNotFoundError:
                    st.warning("未发现 rerank_model.pt，请先运行：python cli.py train-rerank ...")
                except Exception as e:
                    st.error(f"Hybrid 失败：{e}")

            st.markdown("**三路推荐结果重合度（Overlap）**")
            ov = _overlap_df(art, itemcf_df, usercf_df, hybrid_df)
            _df_show(ov, height=320)

            if hybrid_df is not None and "error" not in hybrid_df.columns and "from_usercf" in hybrid_df.columns:
                st.caption(
                    f"Hybrid Top-{topn} 中：from_usercf={int(hybrid_df['from_usercf'].sum())}，from_itemcf={int(hybrid_df['from_itemcf'].sum())}"
                )

    with colB:
        st.subheader("相似啤酒")
        mode = st.radio("输入方式", ["beer_id", "beer_name"], horizontal=True)
        beer_id = None
        beer_name = None
        if mode == "beer_id":
            beer_id = st.number_input("beer_beerid", min_value=0, value=52159, step=1)
        else:
            beer_name = st.text_input("beer_name 包含", value="Caldera Ginger Beer")

        if st.button("查找相似啤酒"):
            rec = ItemRecommender(artifacts=art)
            if beer_id is not None:
                df = rec.similar_by_beerid(int(beer_id), topn=topn)
                _df_show(df)
            else:
                df = rec.similar_by_name(str(beer_name), topn=topn)
                cand = getattr(df, "attrs", {}).get("name_candidates")
                if cand is not None and isinstance(cand, pd.DataFrame) and len(cand) > 1:
                    st.info("名字匹配不唯一，已自动选第一个；候选如下：")
                    st.dataframe(cand, use_container_width=True, height=240)
                _df_show(df)


if __name__ == "__main__":
    main()


