# -*- coding: utf-8 -*-
"""폐업 위험 예측 모델 학습·평가.

- 회귀: 격자×업종 폐업률(closure_rate) 예측 → 위험 점수
- 분류 지표: 상위 분위(기본 25%) 이진화 후 AUC 로 판별력 검증
- 검증: 지역 홀드아웃(region 단위 GroupKFold) — 공간 누수 통제
- 모델: XGBoost 우선, 미설치 시 sklearn HistGradientBoosting 폴백
- 설명: SHAP(TreeExplainer) 설치 시 요인 분해, 미설치 시 permutation importance
"""
from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold

from . import config

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def _new_model():
    if HAS_XGB:
        return XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            random_state=config.RANDOM_STATE, n_jobs=-1,
        )
    return HistGradientBoostingRegressor(
        max_iter=400, max_depth=5, learning_rate=0.05,
        random_state=config.RANDOM_STATE,
    )


def region_holdout_cv(panel: pd.DataFrame,
                      features: list[str] | None = None,
                      n_splits: int = 3) -> dict:
    """지역(region) 단위 GroupKFold 교차검증.

    같은 지역의 격자가 train/test 에 동시에 들어가는 공간 누수를 차단한다.
    """
    features = features or config.FEATURES
    X = panel[features].to_numpy()
    y = panel[config.LABEL_COL].to_numpy()
    groups = panel[config.REGION_COL].to_numpy()

    thr = np.quantile(y, 0.75) if config.RISK_THRESHOLD is None \
        else config.RISK_THRESHOLD

    gkf = GroupKFold(n_splits=n_splits)
    maes, aucs = [], []
    oof = np.zeros_like(y, dtype=float)
    for tr, te in gkf.split(X, y, groups):
        m = _new_model()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        oof[te] = pred
        maes.append(mean_absolute_error(y[te], pred))
        y_bin = (y[te] >= thr).astype(int)
        if y_bin.min() != y_bin.max():
            aucs.append(roc_auc_score(y_bin, pred))

    # 위험 상위 10% 리프트: 예측 상위 10% 격자의 실제 폐업률 / 전체 평균
    k = max(1, int(len(y) * 0.10))
    top_idx = np.argsort(-oof)[:k]
    lift = float(y[top_idx].mean() / y.mean()) if y.mean() > 0 else float("nan")

    return {
        "model": "XGBoost" if HAS_XGB else "HistGradientBoosting(sklearn)",
        "n_splits": n_splits,
        "mae_mean": float(np.mean(maes)),
        "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
        "risk_threshold": float(thr),
        "top10pct_lift": lift,
    }


def fit_full(panel: pd.DataFrame,
             features: list[str] | None = None):
    """전체 데이터로 최종 모델 학습 + 위험 점수 부여."""
    features = features or config.FEATURES
    model = _new_model()
    model.fit(panel[features], panel[config.LABEL_COL])
    scored = panel.copy()
    scored["risk_score"] = model.predict(panel[features])
    return model, scored


def explain(model, panel: pd.DataFrame,
            features: list[str] | None = None) -> pd.DataFrame:
    """전역 피처 중요도.

    SHAP 설치 시 mean(|SHAP|), 미설치 시 permutation importance.
    Returns: DataFrame[feature, importance] (내림차순)
    """
    features = features or config.FEATURES
    X = panel[features]
    if HAS_SHAP:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        imp = np.abs(sv).mean(axis=0)
        method = "shap"
    else:
        r = permutation_importance(
            model, X, panel[config.LABEL_COL],
            n_repeats=5, random_state=config.RANDOM_STATE)
        imp = r.importances_mean
        method = "permutation"
    out = (pd.DataFrame({"feature": features, "importance": imp})
           .sort_values("importance", ascending=False)
           .reset_index(drop=True))
    out.attrs["method"] = method
    return out


def local_factors(model, row: pd.Series,
                  features: list[str] | None = None,
                  top_n: int = 3,
                  importance: pd.DataFrame | None = None) -> list[dict]:
    """단일 격자×업종의 위험 기여 상위 요인 (LLM 브리핑 입력용).

    importance : explain() 결과. SHAP 미설치 시 이 전역 중요도 순서로 요인을 고른다.
    반환 dict 의 "basis" 는 요인 선정 근거("shap" / "global_importance").
    """
    features = features or config.FEATURES
    X = row[features].to_frame().T.astype(float)
    if HAS_SHAP:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)[0]
        order = np.argsort(-np.abs(sv))[:top_n]
        return [
            {"feature": features[i], "value": float(X.iloc[0, i]),
             "contribution": float(sv[i]), "basis": "shap"}
            for i in order
        ]
    # SHAP 미설치 시: 이 격자 고유의 기여도가 아니라 전역 중요도 상위 피처를 사용.
    # (이전 코드는 config.FEATURES 앞 3개를 그대로 반환해 실제 중요도와 무관했음)
    if importance is None:
        warnings.warn("SHAP 미설치이고 importance 가 없어 국소 요인을 산출하지 않습니다. "
                      "model.explain() 결과를 importance= 로 넘기세요.")
        return []
    method = importance.attrs.get("method", "importance")
    ranked = [f for f in importance["feature"] if f in features][:top_n]
    return [{"feature": f, "value": float(X.iloc[0][f]), "contribution": None,
             "basis": f"global_{method}"}
            for f in ranked]


def save_model(model, metrics: dict, name: str = "risk_model") -> None:
    with open(config.OUT_MODELS / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(config.OUT_MODELS / f"{name}_metrics.json", "w",
              encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[model] saved: {config.OUT_MODELS / name}.pkl")
