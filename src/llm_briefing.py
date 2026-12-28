# -*- coding: utf-8 -*-
"""LLM 상권 브리핑.

SHAP 요인 분해 결과(JSON)를 입력으로, 실무자용 자연어 브리핑을 생성한다.
- build_payload : 격자×업종의 위험 점수·상위 요인을 JSON 페이로드로 구성
- build_prompt  : 근거 명시형 브리핑 프롬프트 생성 (수치 없는 주장 금지 제약 포함)
- generate      : ANTHROPIC_API_KEY 설정 시 API 호출, 미설정 시 프롬프트 파일만 저장

API 키 없이도 파이프라인이 깨지지 않도록 설계되어 있다.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from . import config

FEATURE_KO = {
    "store_density": "점포 밀도(경쟁)",
    "same_industry_ratio": "동일 업종 비율",
    "industry_mix": "업종 혼합도",
    "floating_pop": "유동인구",
    "resident_pop": "거주인구",
    "pop_per_store": "점포당 배후 수요",
    "rent_level": "임대료 수준",
    "rent_burden": "임대료 부담률",
    "price_change": "지가 변화율",
    "open_rate_prev": "직전 개업률(과열)",
    "lag_closure_rate": "인접 상권 폐업률",
    "lag_store_density": "인접 상권 점포 밀도",
}


def build_payload(row: pd.Series, factors: list[dict]) -> dict:
    basis = sorted({f.get("basis", "unknown") for f in factors}) or ["none"]
    return {
        "grid_id": row["grid_id"],
        "industry": config.INDUSTRY_KO.get(row["industry"], row["industry"]),
        "risk_score": round(float(row["risk_score"]), 4),
        "suitability": round(float(row.get("suitability", float("nan"))), 1),
        "factor_basis": ", ".join(basis),
        "top_factors": [
            {
                "factor": FEATURE_KO.get(f["feature"], f["feature"]),
                "value": round(f["value"], 3),
                "contribution": (round(f["contribution"], 4)
                                 if f["contribution"] is not None else None),
            }
            for f in factors
        ],
    }


def build_prompt(payload: dict) -> str:
    return f"""당신은 상권 리스크 분석 결과를 금융기관 여신 담당자와 예비창업자에게 설명하는 애널리스트입니다.

아래 JSON은 특정 격자(500m)×업종의 폐업 위험 예측 결과와 상위 요인입니다.
factor_basis 가 "shap" 이면 이 격자 고유의 SHAP 기여도이고, "global_..." 이면 모델 전체의 전역 중요도
순서이므로 이 격자에 대한 인과·기여 설명으로 표현하지 마세요.

{json.dumps(payload, ensure_ascii=False, indent=2)}

다음 규칙을 반드시 지켜 3~4문장의 브리핑을 작성하세요.
1. 모든 주장에는 JSON의 수치 근거를 함께 명시할 것 (근거 없는 문장 생성 금지)
2. 위험 요인 상위 1~2개를 중심으로 '왜 위험한가/유망한가'를 설명할 것
3. 마지막 문장은 여신 담당자 관점의 한 줄 시사점으로 마무리할 것
4. 이 결과는 격자 단위 1차 스크리닝이며 개별 기업 판단이 아님을 한 문장으로 명시할 것"""


def generate(payload: dict, model: str = "claude-sonnet-4-6") -> str:
    """API 키가 있으면 LLM 호출, 없으면 프롬프트를 파일로 저장하고 안내 반환."""
    prompt = build_prompt(payload)
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if not api_key:
        path = config.OUT_MAPS / f"briefing_prompt_{payload['grid_id']}.txt"
        path.write_text(prompt, encoding="utf-8")
        return (f"[llm_briefing] ANTHROPIC_API_KEY 미설정 — 프롬프트를 저장했습니다: {path}\n"
                f"API 키 설정 후 재실행하면 자동으로 브리핑이 생성됩니다.")

    import anthropic  # 선택 의존성: pip install anthropic

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    path = config.OUT_MAPS / f"briefing_{payload['grid_id']}.txt"
    path.write_text(text, encoding="utf-8")
    return text
