from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import scipy.sparse as sp

from src.artifacts import load_artifacts, save_similarity, save_user_similarity
from src.data_prep import build_interactions, save_prepared
from src.models.itemknn import build_item_item_similarity
from src.models.userknn import build_user_user_similarity
from src.rerank.train_rerank import train_reranker
from src.recommenders.hybrid_recommender import HybridRecommender
from src.recommenders.item_recommender import ItemRecommender
from src.recommenders.usercf_recommender import UserCFRecommender
from src.recommenders.user_recommender import UserRecommender


def cmd_train(args: argparse.Namespace) -> None:
    prepared = build_interactions(
        args.csv,
        chunksize=args.chunksize,
        max_rows=args.max_rows,
        dedup=args.dedup,
        min_user_ratings=args.min_user_ratings,
        min_item_ratings=args.min_item_ratings,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_prepared(out_dir, prepared)
    S = build_item_item_similarity(prepared.X, topk=args.topk, min_sim=args.min_sim, block_size=args.block_size)
    save_similarity(out_dir, S)

    print(f"[OK] saved artifacts to: {out_dir}")
    print(f"     users={prepared.X.shape[0]} items={prepared.X.shape[1]} nnz={prepared.X.nnz}")


def cmd_recommend_user(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = UserRecommender(artifacts=art)
    df = rec.recommend(args.user, topn=args.topn, neighbor_topk=args.neighbor_topk)
    _print_df(df, limit=args.topn)


def cmd_train_usercf(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_path = out_dir / "X_train.npz"
    if x_path.exists():
        X = sp.load_npz(x_path).tocsr()
    else:
        prepared = build_interactions(
            args.csv,
            chunksize=args.chunksize,
            max_rows=args.max_rows,
            dedup=args.dedup,
            min_user_ratings=args.min_user_ratings,
            min_item_ratings=args.min_item_ratings,
        )
        save_prepared(out_dir, prepared)
        X = prepared.X

    Su = build_user_user_similarity(
        X,
        topk_users=args.topk_users,
        min_sim=args.min_sim,
        block_size=args.block_size,
    )
    save_user_similarity(out_dir, Su)
    print(f"[OK] saved user-user similarity to: {out_dir / 'Su_user_user_topk.npz'}")
    print(f"     users={X.shape[0]} nnz(Su)={Su.nnz}")


def cmd_recommend_usercf(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = UserCFRecommender(artifacts=art)
    df = rec.recommend(args.user, topn=args.topn, topk_users=args.topk_users)
    _print_df(df, limit=args.topn)


def cmd_train_rerank(args: argparse.Namespace) -> None:
    out_path = train_reranker(
        csv_path=args.csv,
        out_dir=args.out,
        chunksize=args.chunksize,
        max_rows=args.max_rows,
        min_user_ratings=args.min_user_ratings,
        min_item_ratings=args.min_item_ratings,
        topk_items=args.topk_items,
        topk_users=args.topk_users,
        block_size=args.block_size,
        cand_per_source=args.cand_per_source,
        neg_per_pos=args.neg_per_pos,
        alpha=args.alpha,
        max_users=args.max_users,
        svd_dim=args.svd_dim,
        style_dim=args.style_dim,
        random_seed=args.seed,
    )
    print(f"[OK] saved rerank model to: {out_path}")


def cmd_recommend_hybrid(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = HybridRecommender.load(art, artifacts_dir=args.artifacts)
    df = rec.recommend(
        args.user,
        topn=args.topn,
        alpha=args.alpha,
        cand_per_source=args.cand_per_source,
        topk_users=args.topk_users,
        neighbor_topk=args.neighbor_topk,
    )
    _print_df(df, limit=args.topn)


def cmd_similar_item(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = ItemRecommender(artifacts=art)

    if args.beer_id is not None:
        df = rec.similar_by_beerid(int(args.beer_id), topn=args.topn)
        _print_df(df, limit=args.topn)
        return

    if args.beer_name is not None:
        df = rec.similar_by_name(args.beer_name, topn=args.topn)
        # optional: print candidates
        cand = getattr(df, "attrs", {}).get("name_candidates")
        if cand is not None and isinstance(cand, pd.DataFrame) and len(cand) > 1:
            print("[info] multiple name candidates, using the first one. candidates:")
            _print_df(cand, limit=20)
            print("")
        _print_df(df, limit=args.topn)
        return

    raise SystemExit("Either --beer-id or --beer-name must be provided.")


def cmd_eval(args: argparse.Namespace) -> None:
    # 轻量留一法评估：为避免复杂依赖，这里直接调用离线评估模块
    from src.eval.offline_eval import evaluate_leave_last_out

    result = evaluate_leave_last_out(
        csv_path=args.csv,
        chunksize=args.chunksize,
        max_rows=args.max_rows,
        topk=args.topk,
        min_user_ratings=args.min_user_ratings,
        min_item_ratings=args.min_item_ratings,
        max_users=args.max_users,
        k_list=args.k_list,
        block_size=args.block_size,
    )
    print(result.to_string(index=False))


def cmd_eval_popular(args: argparse.Namespace) -> None:
    from src.eval.offline_eval import evaluate_popular_leave_last_out

    result = evaluate_popular_leave_last_out(
        csv_path=args.csv,
        chunksize=args.chunksize,
        max_rows=args.max_rows,
        min_user_ratings=args.min_user_ratings,
        min_item_ratings=args.min_item_ratings,
        max_users=args.max_users,
        k_list=args.k_list,
    )
    print(result.to_string(index=False))


def _print_df(df: pd.DataFrame, *, limit: int = 20) -> None:
    if df is None:
        print("No result.")
        return
    if "error" in df.columns:
        print(df.to_string(index=False))
        return
    out = df.head(limit).copy()
    with pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 160):
        print(out.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BeerReviews baseline recommender (Item-Item cosine).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train and export artifacts")
    p_train.add_argument("--csv", required=True, help="Path to beer_reviews.csv")
    p_train.add_argument("--out", required=True, help="Output artifacts directory")
    p_train.add_argument("--chunksize", type=int, default=200_000)
    p_train.add_argument("--max-rows", type=int, default=None)
    p_train.add_argument("--dedup", choices=["latest", "mean", "none"], default="latest")
    p_train.add_argument("--min-user-ratings", type=int, default=5)
    p_train.add_argument("--min-item-ratings", type=int, default=5)
    p_train.add_argument("--topk", type=int, default=200, help="Keep Top-K neighbors per item")
    p_train.add_argument("--min-sim", type=float, default=0.0, help="Filter similarities below this threshold")
    p_train.add_argument("--block-size", type=int, default=256, help="Block size for similarity computation (speed vs memory)")
    p_train.set_defaults(func=cmd_train)

    p_ru = sub.add_parser("recommend-user", help="Recommend Top-N beers for a user")
    p_ru.add_argument("--artifacts", required=True, help="Artifacts directory")
    p_ru.add_argument("--user", required=True, help="review_profilename")
    p_ru.add_argument("--topn", type=int, default=10)
    p_ru.add_argument("--neighbor-topk", type=int, default=None, help="Optional cap per rated-item neighbor usage")
    p_ru.set_defaults(func=cmd_recommend_user)

    p_tu = sub.add_parser("train-usercf", help="Train UserCF (user-user cosine) and export Su artifacts")
    p_tu.add_argument("--csv", required=True, help="Path to beer_reviews.csv (used if X_train.npz not found in --out)")
    p_tu.add_argument("--out", required=True, help="Artifacts directory (will save Su_user_user_topk.npz here)")
    p_tu.add_argument("--chunksize", type=int, default=200_000)
    p_tu.add_argument("--max-rows", type=int, default=None)
    p_tu.add_argument("--dedup", choices=["latest", "mean", "none"], default="latest")
    p_tu.add_argument("--min-user-ratings", type=int, default=5)
    p_tu.add_argument("--min-item-ratings", type=int, default=5)
    p_tu.add_argument("--topk-users", type=int, default=200)
    p_tu.add_argument("--min-sim", type=float, default=0.0)
    p_tu.add_argument("--block-size", type=int, default=256)
    p_tu.set_defaults(func=cmd_train_usercf)

    p_rucf = sub.add_parser("recommend-usercf", help="Recommend Top-N beers for a user (UserCF)")
    p_rucf.add_argument("--artifacts", required=True, help="Artifacts directory (must contain Su_user_user_topk.npz)")
    p_rucf.add_argument("--user", required=True, help="review_profilename")
    p_rucf.add_argument("--topn", type=int, default=10)
    p_rucf.add_argument("--topk-users", type=int, default=200)
    p_rucf.set_defaults(func=cmd_recommend_usercf)

    p_tr = sub.add_parser("train-rerank", help="Train MLP reranker (explicit thresholds + hard negatives)")
    p_tr.add_argument("--csv", required=True, help="Path to beer_reviews.csv")
    p_tr.add_argument("--out", required=True, help="Artifacts directory (save rerank_model.pt here)")
    p_tr.add_argument("--chunksize", type=int, default=200_000)
    p_tr.add_argument("--max-rows", type=int, default=None)
    p_tr.add_argument("--min-user-ratings", type=int, default=5)
    p_tr.add_argument("--min-item-ratings", type=int, default=5)
    p_tr.add_argument("--topk-items", type=int, default=200)
    p_tr.add_argument("--topk-users", type=int, default=200)
    p_tr.add_argument("--block-size", type=int, default=256)
    p_tr.add_argument("--cand-per-source", type=int, default=200)
    p_tr.add_argument("--neg-per-pos", type=int, default=5)
    p_tr.add_argument("--alpha", type=float, default=0.7)
    p_tr.add_argument("--max-users", type=int, default=50_000)
    p_tr.add_argument("--svd-dim", type=int, default=32)
    p_tr.add_argument("--style-dim", type=int, default=64)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.set_defaults(func=cmd_train_rerank)

    p_rh = sub.add_parser("recommend-hybrid", help="Hybrid recommend: ItemCF+UserCF recall + PyTorch MLP rerank")
    p_rh.add_argument("--artifacts", required=True, help="Artifacts directory (needs S, Su, rerank_model.pt)")
    p_rh.add_argument("--user", required=True, help="review_profilename")
    p_rh.add_argument("--topn", type=int, default=10)
    p_rh.add_argument("--alpha", type=float, default=0.7)
    p_rh.add_argument("--cand-per-source", type=int, default=200)
    p_rh.add_argument("--topk-users", type=int, default=200)
    p_rh.add_argument("--neighbor-topk", type=int, default=None)
    p_rh.set_defaults(func=cmd_recommend_hybrid)

    p_si = sub.add_parser("similar-item", help="Find similar beers")
    p_si.add_argument("--artifacts", required=True, help="Artifacts directory")
    p_si.add_argument("--beer-id", type=int, default=None, help="beer_beerid")
    p_si.add_argument("--beer-name", type=str, default=None, help="substring match on beer_name")
    p_si.add_argument("--topn", type=int, default=10)
    p_si.set_defaults(func=cmd_similar_item)

    p_ev = sub.add_parser("eval", help="Offline evaluation (leave-last-out by review_time)")
    p_ev.add_argument("--csv", required=True, help="Path to beer_reviews.csv")
    p_ev.add_argument("--chunksize", type=int, default=200_000)
    p_ev.add_argument("--max-rows", type=int, default=None)
    p_ev.add_argument("--topk", type=int, default=200)
    p_ev.add_argument("--min-user-ratings", type=int, default=5)
    p_ev.add_argument("--min-item-ratings", type=int, default=5)
    p_ev.add_argument("--max-users", type=int, default=20_000, help="Evaluate at most this many users")
    p_ev.add_argument("--k-list", type=int, nargs="+", default=[10, 20, 50])
    p_ev.add_argument("--block-size", type=int, default=256, help="Block size for similarity computation (speed vs memory)")
    p_ev.set_defaults(func=cmd_eval)

    p_ep = sub.add_parser("eval-popular", help="Offline evaluation baseline: Popular Top-K (leave-last-out)")
    p_ep.add_argument("--csv", required=True, help="Path to beer_reviews.csv")
    p_ep.add_argument("--chunksize", type=int, default=200_000)
    p_ep.add_argument("--max-rows", type=int, default=None)
    p_ep.add_argument("--min-user-ratings", type=int, default=5)
    p_ep.add_argument("--min-item-ratings", type=int, default=5)
    p_ep.add_argument("--max-users", type=int, default=20_000)
    p_ep.add_argument("--k-list", type=int, nargs="+", default=[10, 20, 50])
    p_ep.set_defaults(func=cmd_eval_popular)

    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()


