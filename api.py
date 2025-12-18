from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.artifacts import Artifacts, load_artifacts
from src.recommenders.hybrid_recommender import HybridRecommender
from src.recommenders.item_recommender import ItemRecommender
from src.recommenders.user_recommender import UserRecommender
from src.recommenders.usercf_recommender import UserCFRecommender


def _env_artifacts_dir() -> str:
    return os.environ.get("ARTIFACTS_DIR", "artifacts")


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _norm_text(x: Any) -> str:
    return str(x or "").strip()


def _load_assets_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "beer_beerid",
                "beer_name_en",
                "beer_name_zh",
                "cn_source",
                "image_url",
                "image_path",
                "image_source",
                "updated_at",
            ]
        )
    df = pd.read_csv(path)
    if "beer_beerid" in df.columns:
        df["beer_beerid"] = pd.to_numeric(df["beer_beerid"], errors="coerce").astype("Int64")
    return df


def _assets_map(df: pd.DataFrame) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    if df is None or len(df) == 0 or "beer_beerid" not in df.columns:
        return out
    for _, r in df.iterrows():
        bid = _safe_int(r.get("beer_beerid"))
        if bid is None:
            continue
        out[bid] = {
            "beer_name_zh": r.get("beer_name_zh"),
            "image_url": r.get("image_url"),
            "image_path": r.get("image_path"),
            "image_source": r.get("image_source"),
            "cn_source": r.get("cn_source"),
            "updated_at": r.get("updated_at"),
        }
    return out


def _attach_assets(df: pd.DataFrame, amap: dict[int, dict[str, Any]]) -> pd.DataFrame:
    if df is None:
        return df
    if "error" in df.columns:
        return df
    if "beer_beerid" not in df.columns:
        return df

    beer_ids = []
    for x in df["beer_beerid"].tolist():
        bid = _safe_int(x)
        beer_ids.append(bid)

    zh = []
    img_url = []
    img_path = []
    for bid in beer_ids:
        a = amap.get(int(bid)) if bid is not None else None
        zh.append(a.get("beer_name_zh") if a else None)
        img_url.append(a.get("image_url") if a else None)
        img_path.append(a.get("image_path") if a else None)

    out = df.copy()
    out["beer_name_zh"] = zh
    out["image_url"] = img_url
    out["image_path"] = img_path
    return out


def _choose_display_name(row: dict[str, Any]) -> str:
    zh = _norm_text(row.get("beer_name_zh"))
    if zh:
        return zh
    en = _norm_text(row.get("beer_name"))
    return en


def _sanitize_for_json(x: Any) -> Any:
    """
    Starlette/FastAPI 的 JSON 序列化默认不允许 NaN/Inf。
    这里把所有 float 的 NaN/Inf 转为 None，并递归处理 list/dict。
    """
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _sanitize_for_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize_for_json(v) for v in x]
    return x


app = FastAPI(title="Beer Demo API", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    artifacts_dir = Path(_env_artifacts_dir())
    app.state.artifacts_dir = artifacts_dir
    app.state.art = load_artifacts(artifacts_dir)
    assets_df = _load_assets_csv(artifacts_dir / "beer_assets.csv")
    app.state.assets_df = assets_df
    app.state.assets_map = _assets_map(assets_df)

    # for beer search
    meta = app.state.art.item_meta.copy()
    meta["beer_beerid"] = pd.to_numeric(meta["beer_beerid"], errors="coerce").astype("Int64")
    meta = meta.dropna(subset=["beer_beerid"]).drop_duplicates(subset=["beer_beerid"]).reset_index(drop=True)
    app.state.item_meta_dedup = meta


def _get_artifacts() -> Artifacts:
    art = getattr(app.state, "art", None)
    if art is None:
        raise HTTPException(status_code=500, detail="artifacts not loaded")
    return art


def _get_assets_map() -> dict[int, dict[str, Any]]:
    return getattr(app.state, "assets_map", {}) or {}


@app.get("/api/health")
def health() -> dict[str, Any]:
    artifacts_dir: Path = getattr(app.state, "artifacts_dir", Path(_env_artifacts_dir()))
    art = _get_artifacts()
    amap = _get_assets_map()
    return {
        "ok": True,
        "artifacts_dir": str(artifacts_dir),
        "users": int(art.X.shape[0]),
        "items": int(art.X.shape[1]),
        "has_usercf": art.Su is not None,
        "assets_rows": int(len(amap)),
    }


@app.get("/api/users/search")
def users_search(q: str = Query("", min_length=0), limit: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
    art = _get_artifacts()
    q0 = (q or "").strip().lower()
    users = [str(u) for u in art.id2user.tolist()]
    if q0:
        users = [u for u in users if q0 in u.lower()]
    users = users[: int(limit)]
    return {"q": q, "count": len(users), "users": users}


@app.get("/api/beers/search")
def beers_search(q: str = Query("", min_length=0), limit: int = Query(20, ge=1, le=100)) -> dict[str, Any]:
    q0 = (q or "").strip().lower()
    meta: pd.DataFrame = getattr(app.state, "item_meta_dedup", _get_artifacts().item_meta)
    amap = _get_assets_map()

    rows = []
    for _, r in meta.iterrows():
        beer_id = _safe_int(r.get("beer_beerid"))
        if beer_id is None:
            continue
        name_en = _norm_text(r.get("beer_name"))
        brewery = _norm_text(r.get("brewery_name"))
        a = amap.get(beer_id, {})
        name_zh = _norm_text(a.get("beer_name_zh"))
        hay = f"{name_en} {name_zh}".lower()
        if q0 and q0 not in hay:
            continue
        rows.append(
            {
                "beer_beerid": beer_id,
                "beer_name": name_en,
                "beer_name_zh": name_zh or None,
                "brewery_name": brewery or None,
                "image_url": a.get("image_url"),
                "image_path": a.get("image_path"),
                "display_name": name_zh or name_en,
            }
        )
        if len(rows) >= int(limit):
            break
    return {"q": q, "count": len(rows), "beers": rows}


@app.get("/api/recommend")
def recommend(
    user: str = Query(..., min_length=1),
    topn: int = Query(10, ge=1, le=50),
    algo: str = Query("itemcf", pattern="^(itemcf|usercf|hybrid)$"),
    alpha: float = Query(0.7, ge=0.0, le=1.0),
) -> JSONResponse:
    art = _get_artifacts()
    amap = _get_assets_map()

    if algo == "itemcf":
        rec = UserRecommender(artifacts=art)
        df = rec.recommend(user, topn=int(topn))
    elif algo == "usercf":
        rec = UserCFRecommender(artifacts=art)
        df = rec.recommend(user, topn=int(topn))
    else:
        # hybrid requires rerank_model.pt and Su
        try:
            rec = HybridRecommender.load(art, artifacts_dir=str(getattr(app.state, "artifacts_dir", Path(_env_artifacts_dir()))))
            df = rec.recommend(user, topn=int(topn), alpha=float(alpha))
        except FileNotFoundError:
            df = pd.DataFrame({"error": ["未发现 rerank_model.pt，请先运行：python cli.py train-rerank ..."]})
        except Exception as e:
            df = pd.DataFrame({"error": [f"Hybrid 失败：{e}"]})

    df = _attach_assets(df, amap)
    if df is None:
        raise HTTPException(status_code=500, detail="no result")
    if "error" in df.columns:
        return JSONResponse({"ok": False, "algo": algo, "user": user, "error": str(df["error"].iloc[0])}, status_code=400)

    # add display_name for frontend convenience
    records = df.to_dict(orient="records")
    for r in records:
        r["display_name"] = _choose_display_name(r)
    return JSONResponse(_sanitize_for_json({"ok": True, "algo": algo, "user": user, "topn": int(topn), "items": records}))


@app.get("/api/similar")
def similar(
    topn: int = Query(10, ge=1, le=50),
    beer_id: Optional[int] = Query(None),
    q: Optional[str] = Query(None),
) -> JSONResponse:
    art = _get_artifacts()
    amap = _get_assets_map()
    rec = ItemRecommender(artifacts=art)

    if beer_id is not None:
        df = rec.similar_by_beerid(int(beer_id), topn=int(topn))
    else:
        if not q or not str(q).strip():
            raise HTTPException(status_code=400, detail="either beer_id or q must be provided")
        df = rec.similar_by_name(str(q), topn=int(topn))

    df = _attach_assets(df, amap)
    if "error" in df.columns:
        return JSONResponse({"ok": False, "error": str(df["error"].iloc[0])}, status_code=400)

    records = df.to_dict(orient="records")
    for r in records:
        r["display_name"] = _choose_display_name(r)
    return JSONResponse(_sanitize_for_json({"ok": True, "topn": int(topn), "items": records}))


@app.get("/assets/images/{beer_id}")
def serve_image(beer_id: int):
    amap = _get_assets_map()
    a = amap.get(int(beer_id))
    if not a:
        raise HTTPException(status_code=404, detail="no asset for beer_id")

    p = _norm_text(a.get("image_path"))
    if p:
        pp = Path(p)
        if pp.exists() and pp.is_file():
            # NOTE: do not guess mime here; FileResponse will set based on filename
            return FileResponse(str(pp))

    url = _norm_text(a.get("image_url"))
    if url:
        return RedirectResponse(url=url, status_code=302)

    raise HTTPException(status_code=404, detail="no image available")


# ---- Static frontend (same-origin, no CORS needed) ----
frontend_dir = Path(__file__).resolve().parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

