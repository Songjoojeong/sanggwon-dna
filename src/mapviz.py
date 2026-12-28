# -*- coding: utf-8 -*-
"""시각화.

- risk_map_html : folium 인터랙티브 폐업 위험 지도 (설치 시)
- risk_heatmap_png : matplotlib 격자 히트맵 (folium 미설치 폴백 / 발표용 정적 그림)
- suitability : 창업 적합도 = 위험 점수의 역방향 정규화
- top_rankings : 위험/유망 상권 Top-N 표 저장
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

try:
    import folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

# 한글 폰트 등록 (있을 때만)
try:
    import matplotlib.font_manager as fm
    for _p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "C:/Windows/Fonts/malgun.ttf",
               "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
        try:
            fm.fontManager.addfont(_p)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_p).get_name()
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def add_suitability(scored: pd.DataFrame) -> pd.DataFrame:
    """창업 적합도 = 업종 내 위험 점수의 역방향 0~100 정규화."""
    out = scored.copy()

    def _norm(s: pd.Series) -> pd.Series:
        lo, hi = s.min(), s.max()
        if hi - lo < 1e-12:
            return pd.Series(50.0, index=s.index)
        return 100 * (1 - (s - lo) / (hi - lo))

    out["suitability"] = (
        out.groupby("industry")["risk_score"].transform(_norm)
    )
    return out


def risk_heatmap_png(scored: pd.DataFrame, industry: str,
                     value_col: str = "risk_score",
                     fname: str | None = None) -> str:
    """업종별 격자 히트맵 PNG (정적 — 발표자료·README 용)."""
    sub = scored[scored["industry"] == industry]
    grid = sub.pivot_table(index="row", columns="col", values=value_col)
    fig, ax = plt.subplots(figsize=(8, 6.4), dpi=150)
    im = ax.imshow(grid.to_numpy(), origin="lower", cmap="RdYlGn_r",
                   aspect="auto")
    ko = config.INDUSTRY_KO.get(industry, industry)
    title = "폐업 위험" if value_col == "risk_score" else "창업 적합도"
    if value_col == "suitability":
        im.set_cmap("RdYlGn")
    ax.set_title(f"{ko} — 격자 {title} 지도", fontsize=13, fontweight="bold")
    ax.set_xlabel("격자 열 (서→동)"); ax.set_ylabel("격자 행 (남→북)")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label(title)
    fname = fname or f"{value_col}_{industry}.png"
    path = config.OUT_FIGURES / fname
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[mapviz] saved: {path}")
    return str(path)


def risk_map_html(scored: pd.DataFrame, industry: str,
                  value_col: str = "risk_score",
                  fname: str | None = None) -> str | None:
    """folium 인터랙티브 지도 (격자 사각형 + 팝업). folium 미설치 시 None."""
    if not HAS_FOLIUM:
        print("[mapviz] folium 미설치 — risk_heatmap_png 로 대체하세요.")
        return None

    sub = scored[scored["industry"] == industry].copy()
    center = [sub["lat"].mean(), sub["lon"].mean()]
    m = folium.Map(location=center, zoom_start=12, tiles="cartodbpositron")

    vmin, vmax = sub[value_col].min(), sub[value_col].max()
    span = max(vmax - vmin, 1e-12)

    def color(v: float) -> str:
        t = (v - vmin) / span
        if value_col == "suitability":
            t = 1 - t
        # 초록(안전) → 노랑 → 빨강(위험)
        r = int(255 * min(1, 2 * t))
        g = int(255 * min(1, 2 * (1 - t)))
        return f"#{r:02x}{g:02x}40"

    half_lat = config.DEG_LAT_500M / 2
    half_lon = config.DEG_LON_500M / 2
    for _, r in sub.iterrows():
        folium.Rectangle(
            bounds=[[r.lat - half_lat, r.lon - half_lon],
                    [r.lat + half_lat, r.lon + half_lon]],
            color=None, fill=True, fill_color=color(r[value_col]),
            fill_opacity=0.55,
            popup=folium.Popup(
                f"<b>{r.grid_id}</b><br>"
                f"{config.INDUSTRY_KO.get(industry, industry)}<br>"
                f"{value_col}: {r[value_col]:.3f}<br>"
                f"경쟁밀도: {r.store_density:.1f} / 임대부담: {r.rent_burden:.2f}",
                max_width=220),
        ).add_to(m)

    fname = fname or f"{value_col}_{industry}.html"
    path = config.OUT_MAPS / fname
    m.save(str(path))
    print(f"[mapviz] saved: {path}")
    return str(path)


def importance_bar_png(imp: pd.DataFrame, fname: str = "feature_importance.png") -> str:
    """전역 피처 중요도 바 차트."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    d = imp.iloc[::-1]
    ax.barh(d["feature"], d["importance"], color="#0E7C86")
    method = imp.attrs.get("method", "")
    ax.set_title(f"위험 요인 전역 중요도 ({method})", fontsize=13, fontweight="bold")
    ax.set_xlabel("importance")
    path = config.OUT_FIGURES / fname
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[mapviz] saved: {path}")
    return str(path)


def top_rankings(scored: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """위험 상위 / 유망(적합도 상위) Top-N 저장."""
    risk_top = (scored.sort_values("risk_score", ascending=False)
                .head(n)[["grid_id", "industry", "risk_score",
                          "store_density", "rent_burden"]]
                .assign(rank_type="위험 상위"))
    suit_top = (scored.sort_values("suitability", ascending=False)
                .head(n)[["grid_id", "industry", "suitability",
                          "store_density", "rent_burden"]]
                .assign(rank_type="창업 유망"))
    out = pd.concat([risk_top, suit_top], ignore_index=True)
    path = config.OUT_MAPS / "top_rankings.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[mapviz] saved: {path}")
    return out
