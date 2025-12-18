from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.artifacts import load_artifacts
from src.utils import ensure_dir


ASSETS_FILENAME = "beer_assets.csv"
IMAGES_DIRNAME = "images"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _clean_text(s: str) -> str:
    s = str(s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _load_existing_assets(path: Path) -> pd.DataFrame:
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


def _save_assets(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 保持列顺序稳定，便于 diff
    cols = [
        "beer_beerid",
        "beer_name_en",
        "beer_name_zh",
        "cn_source",
        "image_url",
        "image_path",
        "image_source",
        "updated_at",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    out = df[cols].copy()
    out = out.sort_values(["beer_beerid"], ascending=True, na_position="last").reset_index(drop=True)
    out.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def _try_build_translator(mode: str):
    mode = (mode or "deep").strip().lower()
    if mode in ("none", "off", "disable"):
        return None
    if mode not in ("deep", "deep-translator", "deept", "auto"):
        raise SystemExit(f"Unknown translator mode: {mode}")
    try:
        from deep_translator import GoogleTranslator  # type: ignore

        return GoogleTranslator(source="auto", target="zh-CN")
    except Exception:
        return None


def _translate_name(translator, text: str) -> tuple[Optional[str], str]:
    """
    Returns (translated_text, source_tag)
    """
    text = _clean_text(text)
    if not text:
        return None, "missing"
    if translator is None:
        return None, "no_translator"
    try:
        out = translator.translate(text)
        out = _clean_text(out)
        if not out:
            return None, "failed"
        return out, "deep_translator"
    except Exception:
        return None, "failed"


@dataclass
class WikiResult:
    image_url: Optional[str]
    image_source: str


def _http_client():
    try:
        import httpx  # type: ignore

        headers = {
            "User-Agent": os.environ.get(
                "BEER_ASSET_PREP_UA",
                "beer-demo/1.0 (asset_prep; contact: none)",
            )
        }
        return httpx.Client(timeout=15.0, headers=headers, follow_redirects=True)
    except Exception as e:
        raise SystemExit("Missing dependency httpx. Please install it (see requirements.txt).") from e


def _probe_wikipedia(client) -> tuple[bool, str]:
    """
    用一个很小的请求检测环境是否能访问 Wikipedia。
    """
    try:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": "Beer",
            "srlimit": "1",
            "format": "json",
        }
        r = client.get("https://en.wikipedia.org/w/api.php", params=params)
        r.raise_for_status()
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _wiki_search_title(client, query: str) -> Optional[str]:
    q = _clean_text(query)
    if not q:
        return None
    params = {
        "action": "query",
        "list": "search",
        "srsearch": q,
        "srlimit": "5",
        "format": "json",
    }
    r = client.get("https://en.wikipedia.org/w/api.php", params=params)
    r.raise_for_status()
    data = r.json()
    hits = (((data or {}).get("query") or {}).get("search") or [])
    if not hits:
        return None
    title = hits[0].get("title")
    return str(title) if title else None


def _wiki_summary_thumbnail(client, title: str) -> WikiResult:
    # Using REST summary endpoint for thumbnail
    t = str(title or "")
    t_enc = urllib.parse.quote(t, safe="")
    r = client.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{t_enc}")
    if r.status_code == 404:
        return WikiResult(image_url=None, image_source=f"wikipedia:summary:404:{t}")
    r.raise_for_status()
    data = r.json()
    thumb = (data or {}).get("thumbnail") or {}
    url = thumb.get("source")
    if url:
        return WikiResult(image_url=str(url), image_source=f"wikipedia:{t}")
    # sometimes originalimage exists but no thumbnail
    orig = (data or {}).get("originalimage") or {}
    url2 = orig.get("source")
    if url2:
        return WikiResult(image_url=str(url2), image_source=f"wikipedia:{t}:original")
    return WikiResult(image_url=None, image_source=f"wikipedia:{t}:no_image")


def _fetch_wikipedia_image(*, client, beer_name: str, brewery_name: str) -> WikiResult:
    beer_name = _clean_text(beer_name)
    brewery_name = _clean_text(brewery_name)

    queries = []
    if beer_name and brewery_name:
        queries.append(f"\"{beer_name}\" \"{brewery_name}\"")
    if beer_name:
        queries.append(f"\"{beer_name}\" beer")
        queries.append(beer_name)
    for q in queries:
        try:
            title = _wiki_search_title(client, q)
            if not title:
                continue
            res = _wiki_summary_thumbnail(client, title)
            if res.image_url:
                return res
        except Exception:
            continue
    return WikiResult(image_url=None, image_source="wikipedia:not_found")


def _guess_ext(url: str, content_type: Optional[str]) -> str:
    ct = (content_type or "").lower()
    if "image/jpeg" in ct or "image/jpg" in ct:
        return ".jpg"
    if "image/png" in ct:
        return ".png"
    if "image/webp" in ct:
        return ".webp"
    if "image/gif" in ct:
        return ".gif"
    # fallback by url path
    p = urllib.parse.urlparse(url).path.lower()
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        if p.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".jpg"


def _download_image(client, url: str, out_path_no_ext: Path) -> Optional[Path]:
    try:
        r = client.get(url)
        r.raise_for_status()
        ext = _guess_ext(url, r.headers.get("content-type"))
        out_path = out_path_no_ext.with_suffix(ext)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(r.content)
        return out_path
    except Exception:
        return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare beer assets (Chinese names + images) for the demo website.")
    p.add_argument("--artifacts", default="artifacts", help="Artifacts directory (default: artifacts)")
    p.add_argument("--out", default=None, help=f"Output assets csv (default: <artifacts>/{ASSETS_FILENAME})")
    p.add_argument("--limit", type=int, default=None, help="Process at most N beers (for quick dry run)")
    p.add_argument("--force", action="store_true", help="Recompute fields even if present")
    p.add_argument("--translator", default="deep", help="Translator mode: deep|none (default: deep)")
    p.add_argument("--download-images", action="store_true", help=f"Download images into <artifacts>/{IMAGES_DIRNAME}/")
    p.add_argument("--sleep", type=float, default=0.2, help="Sleep seconds between remote requests (default: 0.2)")
    p.add_argument("--prefer-popular", action="store_true", help="Prefer processing popular beers first (recommended for demo)")
    p.add_argument("--progress-every", type=int, default=50, help="Print progress every N items (default: 50)")
    p.add_argument("--checkpoint-every", type=int, default=100, help="Write beer_assets.csv every N items (default: 100)")
    p.add_argument("--debug", action="store_true", help="Print debug info for failures (network/search/download)")
    return p


def main() -> None:
    args = build_parser().parse_args()
    artifacts_dir = Path(args.artifacts)
    out_csv = Path(args.out) if args.out else (artifacts_dir / ASSETS_FILENAME)
    images_dir = artifacts_dir / IMAGES_DIRNAME
    if args.download_images:
        ensure_dir(images_dir)

    art = load_artifacts(artifacts_dir)
    meta = art.item_meta.copy()
    # normalize and dedup by beer_beerid
    if "beer_beerid" not in meta.columns or "beer_name" not in meta.columns:
        raise SystemExit("item_meta.csv missing required columns: beer_beerid / beer_name")
    meta["beer_beerid"] = pd.to_numeric(meta["beer_beerid"], errors="coerce").astype("Int64")
    meta["beer_name"] = meta["beer_name"].astype(str)
    if "brewery_name" not in meta.columns:
        meta["brewery_name"] = ""
    meta["brewery_name"] = meta["brewery_name"].astype(str)
    meta = meta.dropna(subset=["beer_beerid"]).drop_duplicates(subset=["beer_beerid"]).reset_index(drop=True)
    # NOTE: --limit 是“处理前 N 个啤酒”的快速跑通参数（不是“只下载 Top-N 推荐结果”）。
    # 若你只处理前 N 行，而推荐结果落在后面的 beer_id 上，就会看起来“图片全 404”。
    if args.prefer_popular:
        try:
            pop_ids = [int(x) for x in art.popular["beer_beerid"].head(5000).tolist()]
            pop_set = set(pop_ids)
            meta["__is_popular"] = meta["beer_beerid"].astype("int64").isin(pop_set)
            meta = meta.sort_values(["__is_popular"], ascending=False).drop(columns=["__is_popular"]).reset_index(drop=True)
        except Exception:
            pass
    if args.limit is not None:
        meta = meta.head(int(args.limit)).reset_index(drop=True)

    existing = _load_existing_assets(out_csv)
    existing_map: dict[int, dict[str, Any]] = {}
    if len(existing) > 0 and "beer_beerid" in existing.columns:
        for _, row in existing.iterrows():
            bid = _safe_int(row.get("beer_beerid"))
            if bid is None:
                continue
            existing_map[bid] = dict(row)

    translator = _try_build_translator(str(args.translator))
    client = _http_client()
    ok, msg = _probe_wikipedia(client)
    if not ok:
        print(f"[WARN] Wikipedia connectivity check failed: {msg}", file=sys.stderr)
        print("[WARN] 这通常意味着：环境无法访问 en.wikipedia.org，所以 image_url 会大面积为空，images/ 也不会有文件。", file=sys.stderr)
    else:
        if args.debug:
            print("[OK] Wikipedia connectivity: ok", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    stats = {
        "processed": 0,
        "cn_ok": 0,
        "cn_failed": 0,
        "img_url_ok": 0,
        "img_url_missing": 0,
        "img_dl_ok": 0,
        "img_dl_failed": 0,
    }
    n_total = int(len(meta))
    for i, r in meta.iterrows():
        beer_id = _safe_int(r["beer_beerid"])
        if beer_id is None:
            continue
        beer_name_en = _clean_text(r.get("beer_name", ""))
        brewery_name = _clean_text(r.get("brewery_name", ""))

        prev = existing_map.get(beer_id, {})
        out: dict[str, Any] = {
            "beer_beerid": beer_id,
            "beer_name_en": beer_name_en,
            "beer_name_zh": prev.get("beer_name_zh"),
            "cn_source": prev.get("cn_source"),
            "image_url": prev.get("image_url"),
            "image_path": prev.get("image_path"),
            "image_source": prev.get("image_source"),
            "updated_at": prev.get("updated_at"),
        }

        # chinese name
        need_cn = args.force or not _clean_text(str(out.get("beer_name_zh") or ""))
        if need_cn:
            zh, src = _translate_name(translator, beer_name_en)
            if zh:
                out["beer_name_zh"] = zh
                out["cn_source"] = src
                stats["cn_ok"] += 1
            else:
                # keep empty (frontend/backend will fallback to english)
                out["beer_name_zh"] = None
                out["cn_source"] = src
                stats["cn_failed"] += 1

        # image url (wikipedia)
        has_local = _clean_text(str(out.get("image_path") or ""))
        has_url = _clean_text(str(out.get("image_url") or ""))
        need_img = args.force or (not has_local and not has_url)
        if need_img:
            try:
                res = _fetch_wikipedia_image(client=client, beer_name=beer_name_en, brewery_name=brewery_name)
                out["image_url"] = res.image_url
                out["image_source"] = res.image_source
                if res.image_url:
                    stats["img_url_ok"] += 1
                else:
                    stats["img_url_missing"] += 1
                    if args.debug:
                        print(
                            json.dumps(
                                {"beer_id": beer_id, "step": "wiki_search", "result": "no_image", "source": res.image_source, "q": beer_name_en},
                                ensure_ascii=False,
                            ),
                            file=sys.stderr,
                        )
            except Exception as e:
                out["image_url"] = None
                out["image_source"] = f"wikipedia:error:{type(e).__name__}"
                stats["img_url_missing"] += 1
                if args.debug:
                    print(
                        json.dumps({"beer_id": beer_id, "step": "wiki_search", "error": f"{type(e).__name__}: {e}", "q": beer_name_en}, ensure_ascii=False),
                        file=sys.stderr,
                    )

        # download image if requested
        if args.download_images:
            # 如果已有本地文件且存在，就不重复下载（除非 force）
            prev_path = _clean_text(str(out.get("image_path") or ""))
            if prev_path and Path(prev_path).exists() and not args.force:
                pass
            else:
                url = _clean_text(str(out.get("image_url") or ""))
                if url:
                    p = _download_image(client, url, images_dir / str(beer_id))
                    if p is not None:
                        out["image_path"] = str(p)
                        stats["img_dl_ok"] += 1
                    else:
                        stats["img_dl_failed"] += 1
                        if args.debug:
                            print(
                                json.dumps({"beer_id": beer_id, "step": "download", "result": "failed", "url": url}, ensure_ascii=False),
                                file=sys.stderr,
                            )

        out["updated_at"] = _now_iso()
        rows.append(out)
        stats["processed"] += 1

        # progress
        pe = max(1, int(args.progress_every))
        if (stats["processed"] % pe == 0) or (i == n_total - 1):
            print(
                json.dumps(
                    {
                        "progress": f"{stats['processed']}/{n_total}",
                        "beer_id": beer_id,
                        "name": beer_name_en,
                        "stats": stats,
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )

        # checkpoint: write partial csv so你能看到“确实在产出”
        ce = max(1, int(args.checkpoint_every))
        if stats["processed"] % ce == 0:
            df_ckpt = pd.DataFrame(rows)
            _save_assets(out_csv, df_ckpt)
            if args.debug:
                print(f"[OK] checkpoint: wrote {out_csv} (rows={len(df_ckpt)})", file=sys.stderr)

        # be polite
        time.sleep(max(0.0, float(args.sleep)))

    client.close()
    df = pd.DataFrame(rows)
    _save_assets(out_csv, df)
    print(f"[OK] wrote: {out_csv} (rows={len(df)})")
    if args.download_images:
        print(f"[OK] images dir: {images_dir}")


if __name__ == "__main__":
    main()

