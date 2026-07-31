# 상권 DNA — 공간 데이터로 읽는 소상공인 생존·창업 인텔리전스

> 재무제표가 놓치는 '공간 신호'를 학습해, 어디서 기업이 살아남고 어디에 창업해야 하는지를
> 격자(500m)×업종 단위로 예측하는 지도형 의사결정 시스템

**2026 제1회 KODATA × BDAI AI·데이터 활용 금융 아이디어 공모전 출품작**

## 문제의식

- 소상공인 여신·보증 부실의 상당수는 **폐업**에서 비롯되지만, 재무제표는 실적이 이미 악화된 뒤에야 신호를 보내는 **후행 지표**다.
- 예비창업자는 입지를 감(感)과 임대료 중심으로 결정해 높은 실패율에 노출된다.
- 두 문제는 같은 질문으로 수렴한다 — **"이 위치에서, 이 업종이 살아남을 수 있는가?"**

기존 상권분석 서비스는 현황 통계 집계에 머무른다. 상권 DNA는 **폐업이라는 결과(label)를 지도학습**해
미래를 예측하고, 하나의 모델에서 **여신 조기경보(위험 지도)** 와 **창업 입지 추천(적합도 지도)** 두 출력을 제공한다.

## 빠른 시작

```bash
pip install -r requirements.txt

# 합성 데모 데이터로 전체 파이프라인 실행 (데이터 다운로드 불필요)
python scripts/run_pipeline.py --demo
```

데모 실행 결과 (지역 홀드아웃 3-fold, sklearn 폴백 기준):

| 지표 | 값 | 의미 |
|---|---|---|
| Moran's I | 0.53 | 폐업률의 공간 군집성 → spatial lag 피처의 정량 근거 |
| AUC | 0.82 | 위험 상위 25% 분위 판별력 (지역 홀드아웃) |
| 위험 상위 10% 리프트 | 1.81배 | 예측 상위 10% 격자의 실제 폐업률이 평균 대비 1.8배 |
| MAE | 0.012 | 폐업률 예측 오차 |

요인 중요도 상위: **임대료 부담률 > 점포당 배후 수요 > 임대료 수준 > 동일 업종 비율** —
데모 데이터에 심어둔 구조식(경쟁·임대 부담↑ → 위험↑, 수요↑ → 위험↓)을 모델이 정확히 복원함을 확인.

## 프로젝트 구조

```
sanggwon-dna/
├── data/
│   ├── raw/                  # 원본 공공데이터 (다운로드 안내: data/raw/README.md)
│   └── processed/            # 격자×업종 피처 테이블
├── notebooks/
│   ├── 01_eda.ipynb                    # 탐색적 분석
│   ├── 02_preprocess_spatial_join.ipynb # 좌표계 통일·격자 생성·공간조인
│   ├── 03_modeling.ipynb               # 지역 홀드아웃 검증·학습·SHAP
│   └── 04_visualization.ipynb          # 위험/적합도 지도·랭킹·LLM 브리핑
├── src/
│   ├── config.py             # 경로·격자·피처 정의
│   ├── make_demo_data.py     # 합성 데모 패널 생성 (공간 상관 부여)
│   ├── data_loader.py        # 데모/실데이터 로더 (스키마 문서 포함)
│   ├── spatial_features.py   # 격자 생성·공간조인·spatial lag·Moran's I
│   ├── model.py              # XGBoost/sklearn 폴백·지역 홀드아웃·SHAP
│   ├── mapviz.py             # folium 지도·정적 히트맵·랭킹
│   └── llm_briefing.py       # SHAP→근거 명시형 자연어 브리핑 (LLM)
├── scripts/run_pipeline.py   # end-to-end 실행
├── outputs/                  # 지도·그림·모델 산출물
└── requirements.txt
```

## 파이프라인 (입력 → 처리 → 출력)

1. **입력** — 소상공인 상권정보(개·폐업 통계, 점포 현황), 국토부 실거래가, KOSIS 인구 + *(본선)* KODATA 기업 재무·휴폐업(KO-DLab)
2. **처리** — EPSG:5179 통일 → 500m 격자 공간조인 → 경쟁 밀도·임대료 부담·spatial lag 피처 → Cox/XGBoost 예측 → SHAP·Moran's I·지역 홀드아웃 검증
3. **출력** — 폐업 위험 히트맵(여신), 창업 적합도 지도(입지), 위험/유망 Top-N, LLM 상권 브리핑

## 설계 원칙

- **데이터 확보 리스크 차단**: 예선은 공공데이터만으로 완성, 본선에서 KODATA 결합 강화. 데모 모드로 다운로드 없이 즉시 재현 가능.
- **공간 누수 통제**: 지역 단위 GroupKFold — 같은 지역 격자가 train/test에 섞이지 않음.
- **의존성 유연성**: geopandas·XGBoost·SHAP·folium 미설치 환경에서도 sklearn/matplotlib 폴백으로 전 파이프라인 작동.
- **윤리적 사용 범위**: 격자 단위 1차 스크리닝 도구. 결과는 대출 배제가 아닌 컨설팅·우대·우선지원의 근거로만 활용.

## 실데이터 연결

`data/raw/README.md` 의 안내에 따라 아래 파일을 배치한 뒤 `python scripts/run_pipeline.py` 실행:

| 파일 | 출처 |
|---|---|
| `sbiz_stores.csv` | 공공데이터포털 — 소상공인시장진흥공단 상가(상권)정보 |
| `sbiz_openclose.csv` | 상권정보 개·폐업 통계 |
| `rtms_rent.csv` | 국토교통부 실거래가 공개시스템 |
| `pop.csv` | KOSIS / 지자체 유동·거주인구 |
| `kodata_firms.csv` | *(본선)* KODATA KO-DLab |

## 데이터 출처·라이선스

- 소상공인시장진흥공단 상가(상권)정보 — 공공데이터포털, 공공누리 제1유형
- 국토교통부 실거래가 — 공공데이터포털 Open API
- KOSIS 국가통계포털 — 통계청
- KODATA 기업 데이터 — 본선 KO-DLab 제공분에 한해 사용
- 오픈소스: pandas, scikit-learn, geopandas, XGBoost, lifelines, SHAP, folium (각 라이선스 준수)

## 한계

격자 단위 예측이므로 개별 기업·점포 판단이 아니다. 예측은 상관 기반이며 SHAP 설명을 항상 함께 제공해
과신을 방지한다. 폐업 라벨은 공공 개·폐업 통계 기반 집계이며 본선에서 KODATA 휴·폐업 데이터로 정밀화한다.
