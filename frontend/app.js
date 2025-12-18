async function apiGet(path, params = {}) {
  const url = new URL(path, window.location.origin);
  Object.entries(params).forEach(([k, v]) => {
    if (v === undefined || v === null) return;
    const s = String(v).trim();
    if (!s) return;
    url.searchParams.set(k, s);
  });
  const res = await fetch(url.toString(), { headers: { Accept: "application/json" } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = data?.error || data?.detail || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data;
}

function setStatus(el, msg, isError = false) {
  el.textContent = msg || "";
  el.classList.toggle("error", !!isError);
}

function formatPill(label, value) {
  if (value === undefined || value === null || value === "") return "";
  return `<span class="pill">${label}: ${String(value)}</span>`;
}

function imageSrcFor(item) {
  // 优先用后端 /assets/images/{beer_id}，它会返回本地文件或 302 跳转到 image_url
  // 但如果后端没有资产记录（没有 image_url/image_path），不要发这个请求，避免大量 404。
  const hasAnyImage = !!(String(item?.image_url || "").trim() || String(item?.image_path || "").trim());
  if (hasAnyImage && item?.beer_beerid !== undefined && item?.beer_beerid !== null) {
    return `/assets/images/${item.beer_beerid}`;
  }
  return null;
}

function renderCards(container, items, mode) {
  if (!Array.isArray(items) || items.length === 0) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = items
    .map((it) => {
      const nameZh = (it.beer_name_zh || "").trim();
      const nameEn = (it.beer_name || "").trim();
      const display = (it.display_name || nameZh || nameEn || "").trim();
      const img = imageSrcFor(it);

      const metaPills = [
        formatPill("id", it.beer_beerid),
        formatPill("ABV", it.beer_abv),
        formatPill("相似度", mode === "similar" ? it.similarity : null),
        formatPill("分数", mode === "recommend" ? it.pred_score || it.rerank_score : null),
      ]
        .filter(Boolean)
        .join("");

      const metaText = [
        it.brewery_name ? `酒厂：${it.brewery_name}` : "",
        it.beer_style ? `风格：${it.beer_style}` : "",
      ]
        .filter(Boolean)
        .join("<br/>");

      const reason = (it.reason || "").trim();

      return `
        <div class="beerCard">
          <div class="beerImgWrap">
            ${
              img
                ? `<img class="beerImg" src="${img}" alt="${display}" loading="lazy" onerror="this.style.display='none'; this.parentElement.querySelector('.beerImgFallback').style.display='block';" />`
                : ""
            }
            <div class="beerImgFallback" style="display:${img ? "none" : "block"}">暂无图片</div>
          </div>
          <div class="beerBody">
            <div class="beerNameZh">${escapeHtml(display)}</div>
            <div class="beerNameEn">${escapeHtml(nameEn && nameZh ? nameEn : nameEn || "")}</div>
            <div class="pillRow">${metaPills}</div>
            <div class="beerMeta">${metaText}</div>
            ${reason ? `<div class="reason">${escapeHtml(reason)}</div>` : ""}
          </div>
        </div>
      `;
    })
    .join("");
}

function escapeHtml(s) {
  return String(s || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function init() {
  const healthEl = document.getElementById("healthText");
  try {
    const data = await apiGet("/api/health");
    healthEl.textContent = `OK | users=${data.users} items=${data.items} assets=${data.assets_rows} usercf=${data.has_usercf}`;
  } catch (e) {
    healthEl.textContent = `失败：${e.message}`;
  }

  const userInput = document.getElementById("userInput");
  const algoSelect = document.getElementById("algoSelect");
  const topnInput = document.getElementById("topnInput");
  const alphaInput = document.getElementById("alphaInput");
  const recStatus = document.getElementById("recStatus");
  const recGrid = document.getElementById("recGrid");
  const btnRecommend = document.getElementById("btnRecommend");

  const beerIdInput = document.getElementById("beerIdInput");
  const beerQNameInput = document.getElementById("beerQNameInput");
  const simTopnInput = document.getElementById("simTopnInput");
  const simStatus = document.getElementById("simStatus");
  const simGrid = document.getElementById("simGrid");
  const btnSimilar = document.getElementById("btnSimilar");

  // sensible defaults
  userInput.value = userInput.value || "stcules";
  beerIdInput.value = beerIdInput.value || "52159";

  btnRecommend.addEventListener("click", async () => {
    setStatus(recStatus, "加载中...");
    btnRecommend.disabled = true;
    try {
      const data = await apiGet("/api/recommend", {
        user: userInput.value,
        algo: algoSelect.value,
        topn: topnInput.value,
        alpha: alphaInput.value,
      });
      renderCards(recGrid, data.items || [], "recommend");
      setStatus(recStatus, `OK（返回 ${data.items?.length || 0} 条）`);
    } catch (e) {
      renderCards(recGrid, [], "recommend");
      setStatus(recStatus, `失败：${e.message}`, true);
    } finally {
      btnRecommend.disabled = false;
    }
  });

  btnSimilar.addEventListener("click", async () => {
    setStatus(simStatus, "加载中...");
    btnSimilar.disabled = true;
    try {
      const beerId = (beerIdInput.value || "").trim();
      const q = (beerQNameInput.value || "").trim();
      const params = { topn: simTopnInput.value };
      if (beerId) {
        params.beer_id = beerId;
      } else {
        params.q = q;
      }
      const data = await apiGet("/api/similar", params);
      renderCards(simGrid, data.items || [], "similar");
      setStatus(simStatus, `OK（返回 ${data.items?.length || 0} 条）`);
    } catch (e) {
      renderCards(simGrid, [], "similar");
      setStatus(simStatus, `失败：${e.message}`, true);
    } finally {
      btnSimilar.disabled = false;
    }
  });
}

window.addEventListener("DOMContentLoaded", init);

