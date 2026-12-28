# -*- coding: utf-8 -*-
"""합성 데모 데이터 생성기.

실제 공공데이터(상권정보·실거래가) 다운로드 없이 전체 파이프라인을
검증할 수 있도록, '격자 × 업종' 구조의 합성 패널을 생성한다.

설계 원칙
- 공간적으로 상관된 잠재 요인(임대료·유동인구)을 가우시안 필드 근사로 생성
- 폐업률은 해석 가능한 구조식(경쟁↑·임대료 부담↑ → 위험↑, 수요↑ → 위험↓)
  + 노이즈로 생성하여, 모델·SHAP이 의미 있는 패턴을 복원하는지 검증 가능
- 컬럼 스키마는 실데이터 파이프라인(spatial_features.build_features)의
  출력과 동일하게 맞춘다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _smooth2d(field: np.ndarray, passes: int = 6) -> np.ndarray:
    """이웃 평균 반복으로 공간 자기상관을 부여하는 간단한 평활화."""
    f = field.copy()
    for _ in range(passes):
        f = (
            f
            + np.roll(f, 1, 0) + np.roll(f, -1, 0)
            + np.roll(f, 1, 1) + np.roll(f, -1, 1)
        ) / 5.0
    return f


def make_demo_panel(
    n_rows: int = 30,
    n_cols: int = 30,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """격자(n_rows×n_cols) × 업종 데모 패널 생성."""
    rng = np.random.default_rng(seed)
    industries = config.INDUSTRIES

    # ── 공간 잠재 요인 (격자 공통) ─────────────────────
    rent_f = _smooth2d(rng.normal(size=(n_rows, n_cols)))       # 임대료 필드
    pop_f = _smooth2d(rng.normal(size=(n_rows, n_cols)))        # 유동인구 필드
    res_f = _smooth2d(rng.normal(size=(n_rows, n_cols)))        # 거주인구 필드

    def norm(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    rent_f, pop_f, res_f = norm(rent_f), norm(pop_f), norm(res_f)

    # 도심(중앙)일수록 임대료·유동인구가 높은 경향 부여
    yy, xx = np.mgrid[0:n_rows, 0:n_cols]
    center = np.exp(-(((yy - n_rows / 2) ** 2 + (xx - n_cols / 2) ** 2)
                      / (2 * (n_rows / 3) ** 2)))
    rent_f = norm(rent_f + 1.2 * center)
    pop_f = norm(pop_f + 1.5 * center)

    records = []
    base_lat, base_lon = 37.40, 126.65  # 인천 근방 데모 좌표

    for i in range(n_rows):
        for j in range(n_cols):
            grid_id = f"G{i:03d}_{j:03d}"
            lat = base_lat + i * config.DEG_LAT_500M
            lon = base_lon + j * config.DEG_LON_500M
            region = f"region_{i // (n_rows // 3)}"  # 지역 홀드아웃용 3분할

            rent = 50 + 30 * rent_f[i, j] + rng.normal(0, 3)
            fpop = np.exp(8 + 0.8 * pop_f[i, j] + rng.normal(0, 0.1))
            rpop = np.exp(7.5 + 0.6 * res_f[i, j] + rng.normal(0, 0.1))

            for ind in industries:
                store_density = max(
                    1.0,
                    8 + 5 * pop_f[i, j] + rng.normal(0, 2)
                    + {"restaurant": 4, "cafe": 2}.get(ind, 0),
                )
                same_ratio = float(np.clip(
                    0.2 + 0.1 * rng.normal() + 0.05 * pop_f[i, j], 0.02, 0.8))
                mix = float(np.clip(0.6 + 0.15 * rng.normal(), 0.1, 1.0))
                pop_per_store = fpop / store_density
                rent_burden = float(np.clip(
                    rent / (0.02 * fpop + 30) + 0.05 * rng.normal(), 0.1, 3.0))
                price_change = 0.02 + 0.03 * rent_f[i, j] + rng.normal(0, 0.01)
                open_prev = float(np.clip(
                    0.08 + 0.04 * pop_f[i, j] + rng.normal(0, 0.02), 0.0, 0.4))

                # ── 폐업률 구조식 (검증 가능한 정답 패턴) ──
                logit = (
                    -1.2
                    + 1.1 * rent_burden               # 임대료 부담 ↑ → 위험 ↑
                    + 0.05 * store_density            # 경쟁 밀도 ↑ → 위험 ↑
                    + 1.5 * same_ratio                # 동일 업종 포화 ↑ → 위험 ↑
                    - 0.35 * np.log(pop_per_store)    # 배후 수요 ↑ → 위험 ↓
                    + 1.2 * open_prev                 # 직전 과열 진입 ↑ → 위험 ↑
                    - 0.4 * mix                       # 업종 다양성 ↑ → 위험 ↓
                    + rng.normal(0, 0.35)
                )
                closure = float(1 / (1 + np.exp(-logit)))
                closure = float(np.clip(0.25 * closure + rng.normal(0, 0.01),
                                        0.0, 0.6))

                records.append({
                    "grid_id": grid_id,
                    "row": i, "col": j,
                    "lat": lat, "lon": lon,
                    "region": region,
                    "industry": ind,
                    "store_density": store_density,
                    "same_industry_ratio": same_ratio,
                    "industry_mix": mix,
                    "floating_pop": fpop,
                    "resident_pop": rpop,
                    "pop_per_store": pop_per_store,
                    "rent_level": rent,
                    "rent_burden": rent_burden,
                    "price_change": price_change,
                    "open_rate_prev": open_prev,
                    "closure_rate": closure,
                })

    df = pd.DataFrame.from_records(records)

    # ── spatial lag 피처 (인접 8방향 평균) ─────────────
    df = add_spatial_lag_demo(df, ["closure_rate", "store_density"])
    return df


def add_spatial_lag_demo(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """row/col 인덱스 기반 인접 8방향 평균으로 spatial lag 피처 생성 (데모 경로).

    실데이터 경로에서는 spatial_features.add_spatial_lag(geopandas)를 사용한다.
    """
    out = df.copy()
    for col in cols:
        pivot = out.pivot_table(index=["row", "col"], columns="industry",
                                values=col)
        lag_frames = {}
        for ind in pivot.columns:
            grid = pivot[ind].unstack()  # row × col 매트릭스
            arr = grid.to_numpy()
            acc = np.zeros_like(arr, dtype=float)
            cnt = np.zeros_like(arr, dtype=float)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    shifted = np.full_like(arr, np.nan, dtype=float)
                    si = slice(max(di, 0), arr.shape[0] + min(di, 0))
                    sj = slice(max(dj, 0), arr.shape[1] + min(dj, 0))
                    ti = slice(max(-di, 0), arr.shape[0] + min(-di, 0))
                    tj = slice(max(-dj, 0), arr.shape[1] + min(-dj, 0))
                    shifted[ti, tj] = arr[si, sj]
                    valid = ~np.isnan(shifted)
                    acc[valid] += shifted[valid]
                    cnt[valid] += 1
            lag = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
            lag_df = pd.DataFrame(lag, index=grid.index, columns=grid.columns)
            lag_frames[ind] = lag_df.stack()
        lag_long = pd.concat(lag_frames, names=["industry"]).rename(f"lag_{col}")
        lag_long = lag_long.reset_index()
        out = out.merge(lag_long, on=["industry", "row", "col"], how="left")
        # 이웃이 없는 격자: 자기 값으로 채우면 lag_closure_rate 가 타깃 그대로가 되어
        # 라벨 누수가 생기므로, 업종 평균으로 채운다.
        out[f"lag_{col}"] = out[f"lag_{col}"].fillna(
            out.groupby("industry")[col].transform("mean"))
    return out


def main() -> None:
    df = make_demo_panel()
    path = config.DATA_PROCESSED / "grid_panel_demo.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[make_demo_data] saved: {path}  shape={df.shape}")


if __name__ == "__main__":
    main()
