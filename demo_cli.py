from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.artifacts import load_artifacts
from src.recommenders.hybrid_recommender import HybridRecommender
from src.recommenders.item_recommender import ItemRecommender
from src.recommenders.user_recommender import UserRecommender
from src.recommenders.usercf_recommender import UserCFRecommender


def _print_df(df: pd.DataFrame, limit: int = 10) -> None:
    if df is None:
        print("No result.")
        return
    if "error" in df.columns:
        print(df.to_string(index=False))
        return
    with pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 180):
        print(df.head(limit).to_string(index=False))


def cmd_suggest(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rng = random.Random(args.seed)

    users = art.id2user.tolist()
    beers = art.id2beer.tolist()
    print(f"[artifacts] users={len(users)} items={len(beers)}")

    if args.users > 0:
        samp_u = rng.sample(users, k=min(args.users, len(users)))
        print("\nSample users:")
        for u in samp_u:
            print(f"- {u}")

    if args.beers > 0:
        samp_b = rng.sample(beers, k=min(args.beers, len(beers)))
        print("\nSample beer_beerid:")
        for b in samp_b:
            print(f"- {int(b)}")


def cmd_itemcf(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = UserRecommender(artifacts=art)
    df = rec.recommend(args.user, topn=args.topn, neighbor_topk=args.neighbor_topk)
    _print_df(df, limit=args.topn)


def cmd_usercf(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = UserCFRecommender(artifacts=art)
    df = rec.recommend(args.user, topn=args.topn, topk_users=args.topk_users)
    _print_df(df, limit=args.topn)


def cmd_hybrid(args: argparse.Namespace) -> None:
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


def cmd_similar(args: argparse.Namespace) -> None:
    art = load_artifacts(args.artifacts)
    rec = ItemRecommender(artifacts=art)
    if args.beer_id is not None:
        df = rec.similar_by_beerid(int(args.beer_id), topn=args.topn)
        _print_df(df, limit=args.topn)
        return
    if args.beer_name is not None:
        df = rec.similar_by_name(args.beer_name, topn=args.topn)
        cand = getattr(df, "attrs", {}).get("name_candidates")
        if cand is not None and isinstance(cand, pd.DataFrame) and len(cand) > 1:
            print("[info] multiple name candidates, using the first one. candidates:")
            _print_df(cand, limit=20)
            print("")
        _print_df(df, limit=args.topn)
        return
    raise SystemExit("Either --beer-id or --beer-name must be provided.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Beer recommender demo (ItemCF/UserCF/Hybrid)")
    p.add_argument("--artifacts", default="artifacts", help="Artifacts directory (default: artifacts)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("suggest", help="Show some sample users/beer ids from artifacts")
    p_s.add_argument("--users", type=int, default=10)
    p_s.add_argument("--beers", type=int, default=10)
    p_s.add_argument("--seed", type=int, default=42)
    p_s.set_defaults(func=cmd_suggest)

    p_i = sub.add_parser("itemcf", help="Recommend (ItemCF)")
    p_i.add_argument("--user", required=True)
    p_i.add_argument("--topn", type=int, default=10)
    p_i.add_argument("--neighbor-topk", type=int, default=None)
    p_i.set_defaults(func=cmd_itemcf)

    p_u = sub.add_parser("usercf", help="Recommend (UserCF)")
    p_u.add_argument("--user", required=True)
    p_u.add_argument("--topn", type=int, default=10)
    p_u.add_argument("--topk-users", type=int, default=200)
    p_u.set_defaults(func=cmd_usercf)

    p_h = sub.add_parser("hybrid", help="Recommend (ItemCF+UserCF recall + PyTorch rerank)")
    p_h.add_argument("--user", required=True)
    p_h.add_argument("--topn", type=int, default=10)
    p_h.add_argument("--alpha", type=float, default=0.7)
    p_h.add_argument("--cand-per-source", type=int, default=200)
    p_h.add_argument("--topk-users", type=int, default=200)
    p_h.add_argument("--neighbor-topk", type=int, default=None)
    p_h.set_defaults(func=cmd_hybrid)

    p_si = sub.add_parser("similar", help="Similar beers by beer_id or beer_name")
    p_si.add_argument("--beer-id", type=int, default=None)
    p_si.add_argument("--beer-name", type=str, default=None)
    p_si.add_argument("--topn", type=int, default=10)
    p_si.set_defaults(func=cmd_similar)

    return p


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    # allow relative artifacts path
    args.artifacts = str(Path(args.artifacts))
    args.func(args)


if __name__ == "__main__":
    main()




