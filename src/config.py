# -*- coding: utf-8 -*-
"""상권 DNA 프로젝트 전역 설정."""
from pathlib import Path

# ── 경로 ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUT_MAPS = ROOT / "outputs" / "maps"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_MODELS = ROOT / "outputs" / "models"

for _d in (DATA_RAW, DATA_PROCESSED, OUT_MAPS, OUT_FIGURES, OUT_MODELS):
    _d.mkdir(parents=True, exist_ok=True)

# ── 공간 설정 ──────────────────────────────────────────
TARGET_CRS = "EPSG:5179"   # 한국 표준 좌표계 (실데이터 경로에서 사용)
GRID_SIZE_M = 500          # 격자 한 변 (m)

# 데모/간이 격자용: 위경도 → 대략 500m 격자 (서울 위도 기준 근사)
DEG_LAT_500M = 0.0045
DEG_LON_500M = 0.0057

# ── 모델 설정 ──────────────────────────────────────────
LABEL_COL = "closure_rate"          # 격자×업종 폐업률 (예측 타깃)
RISK_THRESHOLD = None               # None이면 상위 25% 분위로 이진 라벨 생성
REGION_COL = "region"               # 지역 홀드아웃 교차검증 기준 컬럼
RANDOM_STATE = 42

FEATURES = [
    "store_density",        # 점포 밀도 (경쟁)
    "same_industry_ratio",  # 동일 업종 비율 (직접 경쟁)
    "industry_mix",         # 업종 혼합도 (다양성)
    "floating_pop",         # 유동인구
    "resident_pop",         # 거주인구
    "pop_per_store",        # 점포당 배후 수요
    "rent_level",           # 임대료 수준
    "rent_burden",          # 임대료 부담률 (임대료/추정매출)
    "price_change",         # 지가 변화율
    "open_rate_prev",       # 직전 기간 개업률 (상권 과열 신호)
    "lag_closure_rate",     # 인접 격자 폐업률 (spatial lag)
    "lag_store_density",    # 인접 격자 점포 밀도 (spatial lag)
]

INDUSTRIES = ["restaurant", "cafe", "retail", "service", "beauty"]
INDUSTRY_KO = {
    "restaurant": "음식점",
    "cafe": "카페",
    "retail": "소매",
    "service": "생활서비스",
    "beauty": "미용",
}
