# data/raw/ — 원본 데이터 배치 안내

아래 파일명으로 저장하면 `scripts/run_pipeline.py` (데모 플래그 없이)가 자동 인식합니다.
컬럼 상세는 `src/data_loader.py` docstring 참조.

| 파일명 | 데이터 | 다운로드 |
|---|---|---|
| `sbiz_stores.csv` | 상가(상권)정보 업소 목록 | 공공데이터포털 → "소상공인시장진흥공단_상가(상권)정보" |
| `sbiz_openclose.csv` | 개·폐업 통계 | 상권정보시스템(sg.sbiz.or.kr) 상권 분석 통계 |
| `rtms_rent.csv` | 상업용 실거래가/임대료 | 국토교통부 실거래가 공개시스템(rt.molit.go.kr) |
| `pop.csv` | 유동·거주인구 | KOSIS 또는 지자체 열린데이터 |
| `kodata_firms.csv` | (본선) 기업 재무·휴폐업 | KODATA KO-DLab |

이 폴더의 CSV는 용량·라이선스 문제로 git에 커밋하지 않습니다(.gitignore 처리).
