
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go


from typing import Any, TypedDict

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Insurance Fraud Agentic AI",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("🛡️ Insurance Fraud Agentic AI")
st.caption(
    "LangGraph tabanlı çok ajanlı sigorta dolandırıcılığı "
    "risk analiz sistemi"
)


# ============================================================
# OPENAI
# ============================================================

# API anahtarı önce Windows ortam değişkeninden okunur.
# Bulunamazsa Streamlit Secrets kontrol edilir.

import os

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    try:
        OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
    except Exception:
        OPENAI_API_KEY = None


if not OPENAI_API_KEY:

    st.warning(
        "OPENAI_API_KEY bulunamadı. "
        "Önce Streamlit Secrets yapılandırılmalıdır."
    )

    st.stop()


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    api_key=OPENAI_API_KEY
)


# ============================================================
# AGENT STATE
# ============================================================

class AgentState(TypedDict, total=False):

    raw_data: Any
    target: str

    preprocessing_plan: dict
    processed_data: Any
    preprocessing_summary: dict

    model_results: Any
    cv_results: Any
    optimized_model: Any
    optimized_metrics: dict
    feature_importance: Any
    confusion_matrix: Any

    executive_report: dict

    messages: list
    errors: list


# ============================================================
# PREPROCESSING FUNCTION
# ============================================================

def preprocess_claim_data(df, plan, target):

    data = df.copy()

    # Drop columns
    columns_to_drop = plan.get(
        "columns_to_drop",
        []
    )

    data = data.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Invalid values
    invalid_values = plan.get(
        "invalid_values",
        {}
    )

    for column, values in invalid_values.items():

        if column in data.columns:

            for value in values:

                data[column] = data[column].replace(
                    value,
                    np.nan
                )

    X = data.drop(
        columns=[target]
    )

    y = data[target]

    numeric_features = [
        col for col in plan["numeric_features"]
        if col in X.columns
    ]

    ordinal_features = [
        col for col in plan["ordinal_features"]
        if col in X.columns
    ]

    categorical_features = [
        col for col in plan["categorical_features"]
        if col in X.columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "categorical",
                categorical_pipeline,
                ordinal_features + categorical_features
            )
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    X_processed = pd.DataFrame(
        X_processed,
        columns=feature_names,
        index=X.index
    )

    return (
        X_processed,
        y,
        preprocessor
    )


# ============================================================
# AGENT 1
# ============================================================

def agent1_node(state):

    try:

        data = state["raw_data"]
        plan = state["preprocessing_plan"]
        target_column = state["target"]

        X_processed, y_processed, preprocessor = (
            preprocess_claim_data(
                data,
                plan,
                target_column
            )
        )

        preprocessing_summary = {

            "original_rows": len(data),

            "processed_rows": len(X_processed),

            "original_columns": len(data.columns),

            "processed_features": X_processed.shape[1],

            "missing_after_processing":
                int(X_processed.isna().sum().sum()),

            "dropped_columns":
                plan.get(
                    "columns_to_drop",
                    []
                )
        }

        return {

            "processed_data": {
                "X": X_processed,
                "y": y_processed,
                "preprocessor": preprocessor
            },

            "preprocessing_summary":
                preprocessing_summary,

            "messages": [
                "Agent 1 preprocessing tamamlandı."
            ]
        }

    except Exception as e:

        return {

            "errors": [
                f"Agent 1 hatası: {str(e)}"
            ]
        }


# ============================================================
# AGENT 2
# ============================================================

def agent2_node(state):

    try:

        processed_data = state["processed_data"]

        X = processed_data["X"]
        y = processed_data["y"]

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )
        )

        negative_count = (
            y_train == 0
        ).sum()

        positive_count = (
            y_train == 1
        ).sum()

        scale_pos_weight = (
            negative_count /
            positive_count
        )

        rf_model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )

        xgb_model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )

        lgbm_model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        )

        models = {

            "Random Forest":
                rf_model,

            "XGBoost":
                xgb_model,

            "LightGBM":
                lgbm_model
        }

        for model in models.values():

            model.fit(
                X_train,
                y_train
            )

        results = []

        for model_name, model in models.items():

            y_pred = model.predict(X_test)

            y_prob = model.predict_proba(
                X_test
            )[:, 1]

            results.append({

                "Model": model_name,

                "Accuracy":
                    accuracy_score(
                        y_test,
                        y_pred
                    ),

                "Precision":
                    precision_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    ),

                "Recall":
                    recall_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    ),

                "F1":
                    f1_score(
                        y_test,
                        y_pred,
                        zero_division=0
                    ),

                "ROC-AUC":
                    roc_auc_score(
                        y_test,
                        y_prob
                    )
            })

        results_df = pd.DataFrame(
            results
        )

        # ----------------------------------------------------
        # CROSS VALIDATION
        # ----------------------------------------------------

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

        cv_results = []

        for model_name, model in models.items():

            scoring = {

                "accuracy":
                    "accuracy",

                "precision":
                    "precision",

                "recall":
                    "recall",

                "f1":
                    "f1",

                "roc_auc":
                    "roc_auc"
            }

            scores = cross_validate(
                model,
                X,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=-1
            )

            cv_results.append({

                "Model":
                    model_name,

                "CV Accuracy":
                    scores[
                        "test_accuracy"
                    ].mean(),

                "CV Precision":
                    scores[
                        "test_precision"
                    ].mean(),

                "CV Recall":
                    scores[
                        "test_recall"
                    ].mean(),

                "CV F1":
                    scores[
                        "test_f1"
                    ].mean(),

                "CV ROC-AUC":
                    scores[
                        "test_roc_auc"
                    ].mean()
            })

        cv_results_df = pd.DataFrame(
            cv_results
        )

        # ----------------------------------------------------
        # XGBOOST OPTIMIZATION
        # ----------------------------------------------------

        xgb_base = XGBClassifier(

            scale_pos_weight=
                scale_pos_weight,

            random_state=42,

            eval_metric="logloss",

            n_jobs=-1
        )

        param_grid = {

            "n_estimators":
                [200, 300],

            "max_depth":
                [3, 6],

            "learning_rate":
                [0.05, 0.1],

            "subsample":
                [0.8],

            "colsample_bytree":
                [0.8]
        }

        grid_search = GridSearchCV(

            estimator=xgb_base,

            param_grid=param_grid,

            scoring="f1",

            cv=3,

            n_jobs=-1
        )

        grid_search.fit(
            X_train,
            y_train
        )

        best_xgb_model = (
            grid_search.best_estimator_
        )

        best_pred = (
            best_xgb_model.predict(
                X_test
            )
        )

        best_prob = (
            best_xgb_model
            .predict_proba(X_test)[:, 1]
        )

        optimized_metrics = {

            "Accuracy":
                accuracy_score(
                    y_test,
                    best_pred
                ),

            "Precision":
                precision_score(
                    y_test,
                    best_pred,
                    zero_division=0
                ),

            "Recall":
                recall_score(
                    y_test,
                    best_pred,
                    zero_division=0
                ),

            "F1":
                f1_score(
                    y_test,
                    best_pred,
                    zero_division=0
                ),

            "ROC-AUC":
                roc_auc_score(
                    y_test,
                    best_prob
                )
        }

        cm = confusion_matrix(
            y_test,
            best_pred
        )

        feature_importance = pd.DataFrame({

            "Feature":
                X_train.columns,

            "Importance":
                best_xgb_model
                .feature_importances_
        }).sort_values(
            "Importance",
            ascending=False
        ).reset_index(
            drop=True
        )

        return {

            "model_results":
                results_df,

            "cv_results":
                cv_results_df,

            "optimized_model":
                best_xgb_model,

            "optimized_metrics":
                optimized_metrics,

            "feature_importance":
                feature_importance,

            "confusion_matrix":
                cm,

            "messages": [
                "Agent 2 model training, CV ve optimization tamamlandı."
            ]
        }

    except Exception as e:

        return {

            "errors": [
                f"Agent 2 hatası: {str(e)}"
            ]
        }


# ============================================================
# AGENT 3
# ============================================================

def agent3_node(state):

    try:

        model_results = (
            state["model_results"]
        )

        cv_results = (
            state["cv_results"]
        )

        optimized_metrics = (
            state["optimized_metrics"]
        )

        feature_importance = (
            state["feature_importance"]
        )

        cm = (
            state["confusion_matrix"]
        )

        model_results_text = (
            model_results
            .to_string(index=False)
        )

        cv_results_text = (
            cv_results
            .to_string(index=False)
        )

        optimized_text = "\n".join([

            f"Accuracy: {optimized_metrics['Accuracy']:.4f}",

            f"Precision: {optimized_metrics['Precision']:.4f}",

            f"Recall: {optimized_metrics['Recall']:.4f}",

            f"F1: {optimized_metrics['F1']:.4f}",

            f"ROC-AUC: {optimized_metrics['ROC-AUC']:.4f}"
        ])

        tn, fp, fn, tp = cm.ravel()

        confusion_text = f"""
True Negative: {tn}
False Positive: {fp}
False Negative: {fn}
True Positive: {tp}
"""

        top_features = (
            feature_importance
            .head(15)
        )

        feature_text = ""

        for _, row in top_features.iterrows():

            feature_text += (
                f"- {row['Feature']}: "
                f"{row['Importance']:.6f}\n"
            )

        prompt = f"""
Sen bir sigorta analitiği ve yapay zeka danışmanısın.

Sigorta hasarlarında dolandırıcılık riskini tahmin etmek
amacıyla üç farklı sınıflandırma modeli değerlendirilmiştir.

Test sonuçları:

{model_results_text}

5-Fold Cross Validation:

{cv_results_text}

Optimize edilmiş XGBoost:

{optimized_text}

Confusion Matrix:

{confusion_text}

Top Feature Importance:

{feature_text}

Kurallar:

- Accuracy tek başına yeterli değildir.
- Fraud azınlık sınıfıdır.
- Precision ve recall trade-off'unu açıkla.
- False positive operasyonel maliyet yaratabilir.
- False negative gerçek fraud vakalarının kaçırılmasıdır.
- Feature importance nedensellik değildir.
- Tek bir modeli koşulsuz olarak en iyi ilan etme.
- Model seçimi iş hedeflerine ve hata maliyetlerine bağlıdır.
- Verilmeyen bilgi üretme.

Özellikle optimize XGBoost ile başlangıç XGBoost'u
karşılaştır ve optimization sonrasında accuracy, precision,
recall, F1 ve ROC-AUC değişimlerini doğru şekilde açıkla.

Sadece geçerli JSON döndür.

Format:

{{
    "executive_summary": "...",
    "model_performance_interpretation": "...",
    "cross_validation_interpretation": "...",
    "fraud_risk_interpretation": "...",
    "optimized_model_interpretation": "...",
    "confusion_matrix_interpretation": "...",
    "feature_importance_interpretation": "...",
    "business_implications": "...",
    "recommendations": ["...", "...", "..."],
    "limitations": ["...", "..."],
    "next_steps": ["...", "...", "..."]
}}
"""

        response = llm.invoke(
            prompt
        )

        response_text = (
            response.content
            .strip()
        )

        if response_text.startswith(
            "```json"
        ):

            response_text = (
                response_text
                .replace(
                    "```json",
                    "",
                    1
                )
                .replace(
                    "```",
                    ""
                )
                .strip()
            )

        executive_report = json.loads(
            response_text
        )

        return {

            "executive_report":
                executive_report,

            "messages": [
                "Agent 3 LLM executive report tamamlandı."
            ]
        }

    except Exception as e:

        return {

            "errors": [
                f"Agent 3 hatası: {str(e)}"
            ]
        }


# ============================================================
# LANGGRAPH
# ============================================================

workflow = StateGraph(
    AgentState
)

workflow.add_node(
    "agent1_preprocessing",
    agent1_node
)

workflow.add_node(
    "agent2_modeling",
    agent2_node
)

workflow.add_node(
    "agent3_reporting",
    agent3_node
)

workflow.add_edge(
    START,
    "agent1_preprocessing"
)

workflow.add_edge(
    "agent1_preprocessing",
    "agent2_modeling"
)

workflow.add_edge(
    "agent2_modeling",
    "agent3_reporting"
)

workflow.add_edge(
    "agent3_reporting",
    END
)

graph = workflow.compile()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("⚙️ Proje Ayarları")

uploaded_file = st.sidebar.file_uploader(
    "CSV dosyası yükle",
    type=["csv"]
)


# ============================================================
# MAIN APPLICATION
# ============================================================

if uploaded_file is None:

    st.info(
        "Başlamak için sol taraftan bir CSV dosyası yükleyin."
    )

    st.markdown(
        """
        ### 🤖 Agentic AI Pipeline

        **Agent 1:** Data Preprocessing & Feature Engineering

        **Agent 2:** Model Building, Cross Validation & Optimization

        **Agent 3:** LLM Insight & Executive Reporting
        """
    )

    st.stop()


# ============================================================
# DATA LOAD
# ============================================================

df = pd.read_csv(
    uploaded_file
)

st.subheader("📄 Veri Seti")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Satır",
    f"{df.shape[0]:,}"
)

col2.metric(
    "Kolon",
    f"{df.shape[1]}"
)

col3.metric(
    "Eksik Değer",
    f"{df.isna().sum().sum():,}"
)

with st.expander(
    "Veri Önizleme"
):

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# ============================================================
# TARGET
# ============================================================

target = st.selectbox(
    "Target kolonu",
    df.columns,
    index=(
        list(df.columns).index("FraudFound_P")
        if "FraudFound_P" in df.columns
        else 0
    )
)


# ============================================================
# PREPROCESSING PLAN
# ============================================================

preprocessing_plan = {

    "columns_to_drop": [
        "PolicyNumber"
    ],

    "numeric_features": [
        "WeekOfMonth",
        "WeekOfMonthClaimed",
        "Age",
        "RepNumber",
        "Deductible",
        "DriverRating",
        "Year"
    ],

    "ordinal_features": [
        "Days_Policy_Accident",
        "Days_Policy_Claim",
        "PastNumberOfClaims",
        "AgeOfVehicle",
        "AgeOfPolicyHolder",
        "NumberOfSuppliments",
        "NumberOfCars"
    ],

    "categorical_features": [
        "Month",
        "DayOfWeek",
        "Make",
        "AccidentArea",
        "DayOfWeekClaimed",
        "MonthClaimed",
        "Sex",
        "MaritalStatus",
        "Fault",
        "PolicyType",
        "VehicleCategory",
        "VehiclePrice",
        "PoliceReportFiled",
        "WitnessPresent",
        "AgentType",
        "BasePolicy"
    ],

    "invalid_values": {

        "DayOfWeekClaimed": [
            "0",
            0
        ],

        "MonthClaimed": [
            "0",
            0
        ]
    }
}


# ============================================================
# RUN BUTTON
# ============================================================

run_analysis = st.button(
    "🚀 Agentic AI Analizini Başlat",
    type="primary",
    use_container_width=True
)


if run_analysis:

    initial_state = {

        "raw_data": df,

        "target": target,

        "preprocessing_plan":
            preprocessing_plan,

        "messages": [],

        "errors": []
    }

    with st.spinner(
        "Agentic AI workflow çalışıyor..."
    ):

        result = graph.invoke(
            initial_state
        )

    if result.get("errors"):

        st.error(
            result["errors"]
        )

        st.stop()

    st.success(
        "✅ 3-Agent workflow tamamlandı."
    )

    # ========================================================
    # AGENT STATUS
    # ========================================================

    st.subheader(
        "🤖 Agent Pipeline"
    )

    a1, a2, a3 = st.columns(3)

    a1.success(
        "✅ Agent 1\n\nPreprocessing"
    )

    a2.success(
        "✅ Agent 2\n\nModeling"
    )

    a3.success(
        "✅ Agent 3\n\nLLM Reporting"
    )

    # ========================================================
    # PREPROCESSING SUMMARY
    # ========================================================

    st.subheader(
        "🧹 Agent 1 — Preprocessing Özeti"
    )

    preprocessing_summary = result.get(
        "preprocessing_summary",
        {}
    )

    if preprocessing_summary:

        p1, p2, p3, p4 = st.columns(4)

        p1.metric(
            "Orijinal Satır",
            f"{preprocessing_summary.get('original_rows', 0):,}"
        )

        p2.metric(
            "İşlenmiş Satır",
            f"{preprocessing_summary.get('processed_rows', 0):,}"
        )

        p3.metric(
            "Model Özelliği",
            f"{preprocessing_summary.get('processed_features', 0):,}"
        )

        p4.metric(
            "Eksik Değer",
            f"{preprocessing_summary.get('missing_after_processing', 0):,}"
        )

        with st.expander("Preprocessing detayları"):

            st.write(
                "**Dropped columns:**",
                preprocessing_summary.get(
                    "dropped_columns",
                    []
                )
            )

    # ========================================================
    # MODEL RESULTS
    # ========================================================

    st.subheader(
        "📊 Model Performansı"
    )

    st.dataframe(
        result["model_results"],
        use_container_width=True
    )

    # ========================================================
    # MODEL PERFORMANCE CHART
    # ========================================================

    st.markdown(
        "### 📈 Model Performans Karşılaştırması"
    )

    chart_df = result["model_results"].copy()

    chart_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC"
    ]

    chart_long = chart_df.melt(
        id_vars=["Model"],
        value_vars=chart_metrics,
        var_name="Metric",
        value_name="Score"
    )

    fig_model = px.bar(
        chart_long,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1],
        title="Model Performans Karşılaştırması"
    )

    fig_model.update_layout(
        yaxis_title="Score",
        xaxis_title="Model"
    )

    st.plotly_chart(
        fig_model,
        use_container_width=True
    )

    # ========================================================
    # CV
    # ========================================================

    st.subheader(
        "🔄 5-Fold Cross Validation"
    )

    st.dataframe(
        result["cv_results"],
        use_container_width=True
    )

    # ========================================================
    # OPTIMIZED MODEL
    # ========================================================

    st.subheader(
        "⚙️ Optimized XGBoost"
    )

    metrics = result[
        "optimized_metrics"
    ]

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        "Accuracy",
        f"{metrics['Accuracy']:.3f}"
    )

    m2.metric(
        "Precision",
        f"{metrics['Precision']:.3f}"
    )

    m3.metric(
        "Recall",
        f"{metrics['Recall']:.3f}"
    )

    m4.metric(
        "F1",
        f"{metrics['F1']:.3f}"
    )

    m5.metric(
        "ROC-AUC",
        f"{metrics['ROC-AUC']:.3f}"
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "🔲 Confusion Matrix"
    )

    st.dataframe(
        pd.DataFrame(
            result["confusion_matrix"],
            index=["Actual Not Fraud", "Actual Fraud"],
            columns=["Predicted Not Fraud", "Predicted Fraud"]
        )
    )

    # ========================================================
    # CONFUSION MATRIX CHART
    # ========================================================

    cm = result["confusion_matrix"]

    cm_fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[
                "Predicted Not Fraud",
                "Predicted Fraud"
            ],
            y=[
                "Actual Not Fraud",
                "Actual Fraud"
            ],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 18},
            colorscale="Blues",
            showscale=True
        )
    )

    cm_fig.update_layout(
        title="Optimized XGBoost — Confusion Matrix",
        xaxis_title="Prediction",
        yaxis_title="Actual"
    )

    st.plotly_chart(
        cm_fig,
        use_container_width=True
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    st.subheader(
        "🔎 Top Feature Importance"
    )

    st.dataframe(
        result["feature_importance"]
        .head(15),
        use_container_width=True
    )

    # ========================================================
    # FEATURE IMPORTANCE CHART
    # ========================================================

    st.markdown(
        "### 📈 Top 15 Feature Importance"
    )

    feature_chart_df = (
        result["feature_importance"]
        .head(15)
        .sort_values(
            "Importance",
            ascending=True
        )
    )

    fig_features = px.bar(
        feature_chart_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Optimized XGBoost — Top 15 Features"
    )

    fig_features.update_layout(
        yaxis_title="Feature",
        xaxis_title="Importance"
    )

    st.plotly_chart(
        fig_features,
        use_container_width=True
    )

    # ========================================================
    # EXECUTIVE REPORT
    # ========================================================

    report = result[
        "executive_report"
    ]

    # ========================================================
    # LLM REASONING PANEL
    # ========================================================

    with st.expander(
        "🧠 LLM Reasoning — Agentic AI Karar Noktaları",
        expanded=False
    ):

        st.markdown(
            """
            **1️⃣ Görev Planlama**

            Agent 1, veri yapısını ve preprocessing ihtiyaçlarını
            analiz ederek modelleme için preprocessing planı oluşturur.

            **2️⃣ Sonuçların Yorumlanması**

            Agent 3, model sonuçlarını, cross-validation metriklerini
            ve fraud-risk göstergelerini LLM ile yorumlar.

            **3️⃣ İş İçgörüsü ve Aksiyon**

            Agent 3, teknik model sonuçlarını iş diline çevirerek
            öneriler, sınırlamalar ve sonraki adımları üretir.
            """
        )

    # ========================================================
    # EXECUTIVE REPORT
    # ========================================================

    st.subheader(
        "🧠 Executive Report"
    )

    st.markdown(
        "### 📌 Yönetici Özeti"
    )

    st.write(
        report["executive_summary"]
    )

    st.markdown(
        "### 📊 Model Performansı"
    )

    st.write(
        report[
            "model_performance_interpretation"
        ]
    )

    st.markdown(
        "### 🔄 Cross Validation"
    )

    st.write(
        report[
            "cross_validation_interpretation"
        ]
    )

    st.markdown(
        "### 🚨 Fraud Risk"
    )

    st.write(
        report[
            "fraud_risk_interpretation"
        ]
    )

    st.markdown(
        "### ⚙️ Optimized Model"
    )

    st.write(
        report[
            "optimized_model_interpretation"
        ]
    )

    st.markdown(
        "### 💼 Business Implications"
    )

    st.write(
        report[
            "business_implications"
        ]
    )

    st.markdown(
        "### 💡 Recommendations"
    )

    for recommendation in report[
        "recommendations"
    ]:

        st.write(
            f"• {recommendation}"
        )

    st.markdown(
        "### ⚠️ Limitations"
    )

    for limitation in report[
        "limitations"
    ]:

        st.write(
            f"• {limitation}"
        )

    st.markdown(
        "### 🚀 Next Steps"
    )

    for step in report[
        "next_steps"
    ]:

        st.write(
            f"• {step}"
        )

    # ========================================================
    # DOWNLOAD REPORT
    # ========================================================

    st.subheader(
        "📥 Export"
    )

    report_json = json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    )

    st.download_button(
        "📄 Executive Report'u indir",
        data=report_json,
        file_name="executive_report.json",
        mime="application/json"
    )

    # --------------------------------------------------------
    # CV RESULTS EXPORT
    # --------------------------------------------------------

    cv_csv = (
        result["cv_results"]
        .to_csv(index=False)
    )

    st.download_button(
        "🔄 CV sonuçlarını indir",
        data=cv_csv,
        file_name="cv_results.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # FEATURE IMPORTANCE EXPORT
    # --------------------------------------------------------

    feature_csv = (
        result["feature_importance"]
        .to_csv(index=False)
    )

    st.download_button(
        "📈 Feature Importance indir",
        data=feature_csv,
        file_name="feature_importance.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX EXPORT
    # --------------------------------------------------------

    confusion_csv = pd.DataFrame(
        result["confusion_matrix"],
        index=[
            "Actual Not Fraud",
            "Actual Fraud"
        ],
        columns=[
            "Predicted Not Fraud",
            "Predicted Fraud"
        ]
    ).to_csv()

    st.download_button(
        "🔲 Confusion Matrix indir",
        data=confusion_csv,
        file_name="confusion_matrix.csv",
        mime="text/csv"
    )

    model_csv = (
        result["model_results"]
        .to_csv(index=False)
    )

    st.download_button(
        "📊 Model sonuçlarını indir",
        data=model_csv,
        file_name="model_results.csv",
        mime="text/csv"
    )
