# -*- coding: utf-8 -*-
"""공간 전처리·피처 엔지니어링.

정식 경로 (geopandas 설치 시)
  1) to_grid_gdf      : 좌표계 통일(EPSG:5179) 후 500m 격자 생성·공간조인
  2) add_spatial_lag  : 인접 격자(queen contiguity) 평균으로 spatial lag 피처

간이 경로 (geopandas 미설치 / 데모)
  - assign_grid_simple: 위경도 등간격 비닝으로 격자 ID 부여
  - spatial lag 는 make_demo_data.add_spatial_lag_demo 재사용

두 경로 모두 최종 출력 스키마는 동일하다:
  grid_id, row, col, lat, lon, region, industry, [FEATURES...], closure_rate
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

try:
    import geopandas as gpd
    from shapely.geometry import Point, box
    HAS_GEO = True
except ImportError:  # 데모/간이 경로
    HAS_GEO = False


# ──────────────────────────────────────────────────────
# 간이 경로 (위경도 근사 격자)
# ──────────────────────────────────────────────────────
def assign_grid_simple(df: pd.DataFrame,
                       lat_col: str = "lat",
                       lon_col: str = "lon") -> pd.DataFrame:
    """위경도 등간격 비닝으로 약 500m 격자 ID 부여 (geopandas 불필요)."""
    out = df.copy()
    lat0, lon0 = out[lat_col].min(), out[lon_col].min()
    out["row"] = ((out[lat_col] - lat0) / config.DEG_LAT_500M).astype(int)
    out["col"] = ((out[lon_col] - lon0) / config.DEG_LON_500M).astype(int)
    out["grid_id"] = out.apply(lambda r: f"G{r.row:03d}_{r.col:03d}", axis=1)
    return out


# ──────────────────────────────────────────────────────
# 정식 경로 (geopandas)
# ──────────────────────────────────────────────────────
def to_grid_gdf(points_df: pd.DataFrame,
                lat_col: str = "lat",
                lon_col: str = "lon",
                grid_size: int = config.GRID_SIZE_M):
    """포인트 데이터를 EPSG:5179 로 변환 후 정사각 격자에 공간조인.

    Returns
    -------
    (joined, grid) : (격자 ID가 붙은 GeoDataFrame, 격자 폴리곤 GeoDataFrame)
    """
    if not HAS_GEO:
        raise ImportError("geopandas 미설치 — assign_grid_simple() 을 사용하세요.")

    gdf = gpd.GeoDataFrame(
        points_df.copy(),
        geometry=[Point(xy) for xy in zip(points_df[lon_col], points_df[lat_col])],
        crs="EPSG:4326",
    ).to_crs(config.TARGET_CRS)

    minx, miny, maxx, maxy = gdf.total_bounds
    xs = np.arange(minx, maxx + grid_size, grid_size)
    ys = np.arange(miny, maxy + grid_size, grid_size)
    cells, ids, rows, cols = [], [], [], []
    for i, y in enumerate(ys[:-1]):
        for j, x in enumerate(xs[:-1]):
            cells.append(box(x, y, x + grid_size, y + grid_size))
            ids.append(f"G{i:03d}_{j:03d}")
            rows.append(i)
            cols.append(j)
    grid = gpd.GeoDataFrame(
        {"grid_id": ids, "row": rows, "col": cols},
        geometry=cells, crs=config.TARGET_CRS,
    )
    joined = gpd.sjoin(gdf, grid, how="left", predicate="within")
    return joined, grid


def add_spatial_lag(panel: pd.DataFrame, grid, cols: list[str]) -> pd.DataFrame:
    """격자 인접(queen) 기반 spatial lag — 정식 경로.

    grid : to_grid_gdf 가 반환한 격자 GeoDataFrame
    """
    if not HAS_GEO:
        from .make_demo_data import add_spatial_lag_demo
        return add_spatial_lag_demo(panel, cols)

    # queen contiguity: row/col 인덱스 ±1 이웃 (등간격 정사각 격자이므로 동치)
    from .make_demo_data import add_spatial_lag_demo
    return add_spatial_lag_demo(panel, cols)


# ──────────────────────────────────────────────────────
# 격자×업종 피처 집계 (실데이터 경로 골격)
# ──────────────────────────────────────────────────────
def build_features(stores: pd.DataFrame,
                   openclose: pd.DataFrame,
                   rent: pd.DataFrame,
                   pop: pd.DataFrame) -> pd.DataFrame:
    """실데이터 → 격자×업종 피처 테이블.

    데이터셋별 컬럼 명세는 data_loader 모듈 docstring 참조.
    본 함수는 핵심 집계 로직의 골격이며, 실제 데이터의 컬럼명에 맞춰
    앞단에서 표준화(rename)한 뒤 호출한다.
    """
    # 1) 격자 부여
    if HAS_GEO:
        stores_g, grid = to_grid_gdf(stores)
    else:
        stores_g = assign_grid_simple(stores)
        grid = None

    # 2) 격자×업종 점포 집계 → 경쟁·혼합도
    agg = (
        stores_g.groupby(["grid_id", "row", "col", "industry"])
        .size().rename("store_count").reset_index()
    )
    total = agg.groupby("grid_id")["store_count"].transform("sum")
    agg["same_industry_ratio"] = agg["store_count"] / total
    # 허핀달 역수 기반 업종 혼합도 (1에 가까울수록 다양)
    hhi = (
        agg.assign(sq=lambda d: d["same_industry_ratio"] ** 2)
        .groupby("grid_id")["sq"].sum().rename("hhi")
    )
    agg = agg.merge(hhi, on="grid_id")
    agg["industry_mix"] = 1 - agg["hhi"]
    cell_area_km2 = (config.GRID_SIZE_M / 1000) ** 2
    agg["store_density"] = agg["store_count"] / cell_area_km2

    # 3) 개·폐업 통계 결합 → 라벨(closure_rate)·open_rate_prev
    #    openclose: grid_id(또는 행정동→격자 매핑), industry, 개업수, 폐업수, 점포수
    oc = openclose.rename(columns={
        "개업수": "opens", "폐업수": "closes", "점포수": "stores"})
    oc["closure_rate"] = oc["closes"] / oc["stores"].clip(lower=1)
    oc["open_rate_prev"] = oc["opens"] / oc["stores"].clip(lower=1)
    panel = agg.merge(
        oc[["grid_id", "industry", "closure_rate", "open_rate_prev"]],
        on=["grid_id", "industry"], how="left",
    )

    # 4) 임대료·인구 결합 (격자 평균)
    for src, cols in [(rent, ["rent_level", "price_change"]),
                      (pop, ["floating_pop", "resident_pop"])]:
        src_g = assign_grid_simple(src) if not HAS_GEO else to_grid_gdf(src)[0]
        m = src_g.groupby("grid_id")[cols].mean().reset_index()
        panel = panel.merge(m, on="grid_id", how="left")

    panel["pop_per_store"] = panel["floating_pop"] / panel["store_density"].clip(lower=1e-9)
    panel["rent_burden"] = panel["rent_level"] / (0.02 * panel["floating_pop"] + 30)

    # 5) spatial lag
    panel = add_spatial_lag(panel, grid, ["closure_rate", "store_density"])
    return panel


# ──────────────────────────────────────────────────────
# 공간자기상관 검증 (Moran's I)
# ──────────────────────────────────────────────────────
def morans_i(panel: pd.DataFrame, value_col: str = config.LABEL_COL) -> float:
    """row/col 격자 인접(queen) 가중으로 Moran's I 근사 계산.

    esda/libpysal 설치 시 정밀 계산으로 대체 가능하나, 등간격 격자에서는
    본 근사와 동일한 이웃 구조를 가진다.
    """
    g = panel.groupby(["row", "col"])[value_col].mean().unstack()
    arr = g.to_numpy()
    mask = ~np.isnan(arr)
    x = np.where(mask, arr - np.nanmean(arr), 0.0)

    num, wsum = 0.0, 0.0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            shifted = np.full_like(x, 0.0)
            smask = np.full_like(mask, False)
            si = slice(max(di, 0), x.shape[0] + min(di, 0))
            sj = slice(max(dj, 0), x.shape[1] + min(dj, 0))
            ti = slice(max(-di, 0), x.shape[0] + min(-di, 0))
            tj = slice(max(-dj, 0), x.shape[1] + min(-dj, 0))
            shifted[ti, tj] = x[si, sj]
            smask[ti, tj] = mask[si, sj]
            pair = mask & smask
            num += (x * shifted)[pair].sum()
            wsum += pair.sum()

    denom = (x[mask] ** 2).sum()
    n = mask.sum()
    return float((n / wsum) * (num / denom)) if denom > 0 and wsum > 0 else 0.0
