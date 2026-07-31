# -*- coding: utf-8 -*-
"""데이터 로더.

두 가지 경로를 제공한다.
1. 데모 경로  : data/processed/grid_panel_demo.csv (make_demo_data.py 산출)
2. 실데이터 경로: data/raw/ 에 아래 공공데이터를 내려받은 뒤 사용

실데이터 준비 (data/raw/)
- sbiz_stores.csv   : 소상공인시장진흥공단 상권정보 (상가업소 목록)
    공공데이터포털 "소상공인시장진흥공단_상가(상권)정보" CSV
    필수 컬럼: 상가업소번호, 상권업종대분류명, 경도, 위도, (인허가/폐업 구분 가능 시 상태)
- sbiz_openclose.csv: 상권정보 개·폐업 통계 (분기)
    필수 컬럼: 행정동/격자 식별자, 업종, 개업수, 폐업수, 점포수
- rtms_rent.csv     : 국토교통부 실거래가(상업용 임대/매매)
    필수 컬럼: 주소 또는 좌표, 거래금액/임대료, 계약연월
- pop.csv           : KOSIS/지자체 유동·거주인구
    필수 컬럼: 행정동 또는 좌표, 유동인구, 거주인구

KODATA(KO-DLab) 데이터는 본선 단계에서 kodata_firms.csv 로 추가 결합한다.
"""
from __future__ import annotations

import pandas as pd

from . import config


def load_demo_panel() -> pd.DataFrame:
    """데모 격자 패널 로드 (없으면 즉석 생성)."""
    path = config.DATA_PROCESSED / "grid_panel_demo.csv"
    if not path.exists():
        from . import make_demo_data
        make_demo_data.main()
    return pd.read_csv(path)


def load_raw_stores() -> pd.DataFrame:
    """상가업소 원본 로드 (실데이터 경로)."""
    path = config.DATA_RAW / "sbiz_stores.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 없음 — 공공데이터포털에서 상가(상권)정보 CSV를 내려받아 "
            f"data/raw/sbiz_stores.csv 로 저장하세요."
        )
    df = pd.read_csv(path, low_memory=False)
    # 좌표 컬럼 표준화
    rename = {}
    for cand, std in [("경도", "lon"), ("위도", "lat"),
                      ("상권업종대분류명", "industry_raw")]:
        if cand in df.columns:
            rename[cand] = std
    return df.rename(columns=rename)


def load_raw_openclose() -> pd.DataFrame:
    path = config.DATA_RAW / "sbiz_openclose.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 — 상권정보 개·폐업 통계를 저장하세요.")
    return pd.read_csv(path, low_memory=False)


def load_raw_rent() -> pd.DataFrame:
    path = config.DATA_RAW / "rtms_rent.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 — 국토부 실거래가 CSV를 저장하세요.")
    return pd.read_csv(path, low_memory=False)


def load_raw_population() -> pd.DataFrame:
    path = config.DATA_RAW / "pop.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 — 인구 통계 CSV를 저장하세요.")
    return pd.read_csv(path, low_memory=False)


def load_kodata_firms() -> pd.DataFrame:
    """KODATA 기업 데이터 (본선 KO-DLab 결합용)."""
    path = config.DATA_RAW / "kodata_firms.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 없음 — 본선 단계에서 KO-DLab 데이터를 저장한 뒤 사용하세요."
        )
    return pd.read_csv(path, low_memory=False)
