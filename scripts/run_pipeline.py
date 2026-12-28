# -*- coding: utf-8 -*-
"""상권 DNA 전체 파이프라인 실행.

사용법
  python scripts/run_pipeline.py --demo      # 합성 데모 데이터로 end-to-end 실행
  python scripts/run_pipeline.py             # data/raw/ 실데이터로 실행

산출물
  outputs/models/   risk_model.pkl, 성능 지표 JSON
  outputs/figures/  위험 히트맵·적합도 지도·요인 중요도 PNG
  outputs/maps/     folium HTML(설치 시), Top-N 랭킹 CSV, LLM 브리핑
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, data_loader, llm_briefing, mapviz, model, spatial_features


def main(demo: bool = True) -> None:
    # ── 1. 데이터 ──────────────────────────────────────
    if demo:
        print("=== [1/5] 데모 패널 로드 ===")
        panel = data_loader.load_demo_panel()
    else:
        print("=== [1/5] 실데이터 로드·피처 구축 ===")
        panel = spatial_features.build_features(
            stores=data_loader.load_raw_stores(),
            openclose=data_loader.load_raw_openclose(),
            rent=data_loader.load_raw_rent(),
            pop=data_loader.load_raw_population(),
        )
    print(f"panel: {panel.shape[0]:,} rows (격자×업종), {panel['grid_id'].nunique():,} grids")

    # ── 2. 공간자기상관 검증 ──────────────────────────
    print("\n=== [2/5] 공간자기상관 검증 ===")
    mi = spatial_features.morans_i(panel)
    print(f"Moran's I (closure_rate) = {mi:.3f}  → spatial lag 피처 사용 근거")

    # ── 3. 지역 홀드아웃 교차검증 ─────────────────────
    print("\n=== [3/5] 지역 홀드아웃 교차검증 ===")
    metrics = model.region_holdout_cv(panel)
    metrics["morans_i"] = mi
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # ── 4. 최종 학습·설명 ─────────────────────────────
    print("\n=== [4/5] 최종 모델 학습·요인 분해 ===")
    m, scored = model.fit_full(panel)
    model.save_model(m, metrics)
    imp = model.explain(m, panel)
    print(imp.head(6).to_string(index=False))
    mapviz.importance_bar_png(imp)

    # ── 5. 지도·랭킹·브리핑 ───────────────────────────
    print("\n=== [5/5] 지도·랭킹·LLM 브리핑 ===")
    scored = mapviz.add_suitability(scored)
    for ind in ("restaurant", "cafe"):
        mapviz.risk_heatmap_png(scored, ind, "risk_score")
        mapviz.risk_heatmap_png(scored, ind, "suitability")
        mapviz.risk_map_html(scored, ind, "risk_score")
    mapviz.top_rankings(scored)

    worst = scored.sort_values("risk_score", ascending=False).iloc[0]
    factors = model.local_factors(m, worst, importance=imp)
    payload = llm_briefing.build_payload(worst, factors)
    print(llm_briefing.generate(payload))

    print("\n완료 — outputs/ 폴더를 확인하세요.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="합성 데모 데이터로 실행")
    args = ap.parse_args()
    main(demo=args.demo)
