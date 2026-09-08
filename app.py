"""
Streamlit Web Application: Real-Time Credit Card Fraud Risk Intelligence System.
Interactive transaction scoring, batch fraud audit, and cost-sensitive threshold lab.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from src.fraud_detection.data import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    generate_synthetic_credit_data,
)
from src.fraud_detection.predict import FraudPredictor

# Page Configuration
st.set_page_config(
    page_title="FraudGuard | AI Credit Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    /* Global Styles */
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .metric-card {
        background: linear-gradient(135deg, #1E222D 0%, #262C3A 100%);
        border: 1px solid #363D4E;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .risk-badge {
        display: inline-block;
        padding: 6px 14px;
        font-weight: 700;
        font-size: 0.95rem;
        border-radius: 20px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .tier-low { background-color: rgba(16, 185, 129, 0.2); color: #10B981; border: 1px solid #10B981; }
    .tier-medium { background-color: rgba(245, 158, 11, 0.2); color: #F59E0B; border: 1px solid #F59E0B; }
    .tier-high { background-color: rgba(239, 68, 68, 0.2); color: #EF4444; border: 1px solid #EF4444; }
    .tier-critical { background-color: rgba(153, 27, 27, 0.3); color: #F87171; border: 1px solid #F87171; }
    
    .scenario-btn {
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor():
    """Load or initialize the fraud predictor and cached metrics."""
    artifacts_dir = Path("artifacts")
    model_path = artifacts_dir / "model.joblib"
    scaler_path = artifacts_dir / "scaler.joblib"
    metrics_path = artifacts_dir / "metrics.json"

    # If artifacts do not exist, run training automatically
    if not model_path.exists() or not scaler_path.exists():
        with st.spinner("Initializing and training baseline ML models... please wait."):
            from src.fraud_detection.train import train_and_benchmark
            train_and_benchmark(artifacts_dir="artifacts", n_synthetic=30000)

    predictor = FraudPredictor(
        model_path=model_path,
        scaler_path=scaler_path,
        metrics_path=metrics_path,
    )

    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    threshold_curve = []
    thresh_file = artifacts_dir / "threshold_curve.json"
    if thresh_file.exists():
        with open(thresh_file) as f:
            threshold_curve = json.load(f)

    return predictor, metrics, threshold_curve


try:
    predictor, metrics, threshold_curve = load_predictor()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# Header
col_header, col_status = st.columns([3, 1])
with col_header:
    st.title("🛡️ FraudGuard AI | Risk Intelligence Platform")
    st.caption("Production Machine Learning for Credit Card Fraud Scoring & Cost-Sensitive Risk Mitigation")

with col_status:
    opt_thresh = metrics.get("optimal_threshold", 0.5)
    champion_name = metrics.get("champion_model", "Random Forest")
    st.markdown(
        f"""
        <div style="text-align: right; padding-top: 10px;">
            <span style="background: #1F2937; padding: 6px 12px; border-radius: 8px; font-size: 0.85rem; border: 1px solid #374151;">
                Active Model: <strong>{champion_name}</strong>
            </span><br>
            <span style="font-size: 0.8rem; color: #9CA3AF;">Calibrated Threshold: <strong>{opt_thresh:.2f}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# Sidebar Controls
st.sidebar.header("⚙️ Decision Engine Config")
decision_threshold = st.sidebar.slider(
    "Decision Cutoff Threshold (τ)",
    min_value=0.01,
    max_value=0.99,
    value=float(opt_thresh),
    step=0.01,
    help="Transactions with predicted fraud probability >= τ are flagged for DECLINE / MANUAL REVIEW.",
)

cost_fn = st.sidebar.number_input(
    "False Negative Cost ($)",
    value=250.0,
    step=25.0,
    help="Direct financial chargeback & operational loss for missed fraud.",
)
cost_fp = st.sidebar.number_input(
    "False Positive Cost ($)",
    value=5.0,
    step=1.0,
    help="Customer friction, customer support call, or SMS verification cost.",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Project Info**
    - 👨‍💻 **Author**: Ankush Pal
    - 📁 **Repository**: [GitHub](https://github.com/ankush0545/credit-card-fraud-prediction)
    - ⚡ **Architecture**: RobustScaler + Imbalance-Tuned RF/GBM
    """
)

# Main Application Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Real-Time Transaction Scorer",
    "📊 Batch CSV Auditor",
    "📈 Cost & Threshold Lab",
    "🏆 Model Benchmarks & Explainability",
])

# -------------------------------------------------------------
# TAB 1: Real-Time Transaction Scorer
# -------------------------------------------------------------
with tab1:
    st.subheader("Simulate & Score Individual Transactions")
    st.markdown("Select a real-world scenario preset or manually adjust transaction parameters below.")

    # Presets
    preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

    if "feature_state" not in st.session_state:
        # Default legitimate state
        st.session_state.feature_state = {
            "Amount": 28.50,
            "Time": 43200.0,  # 12:00 PM
            "V14": -0.15,
            "V17": 0.20,
            "V12": 0.05,
            "V10": -0.10,
            "V4": 0.30,
            "V11": -0.20,
        }
        for i in range(1, 29):
            col = f"V{i}"
            if col not in st.session_state.feature_state:
                st.session_state.feature_state[col] = 0.0

    with preset_col1:
        if st.button("☕ Legitimate Coffee Shop", use_container_width=True):
            st.session_state.feature_state["Amount"] = 4.75
            st.session_state.feature_state["Time"] = 32400.0  # 9:00 AM
            st.session_state.feature_state["V14"] = 0.1
            st.session_state.feature_state["V17"] = 0.2
            st.session_state.feature_state["V12"] = 0.0
            st.session_state.feature_state["V10"] = 0.1
            st.session_state.feature_state["V4"] = 0.2
            st.session_state.feature_state["V11"] = -0.1

    with preset_col2:
        if st.button("💻 Legitimate Tech Purchase", use_container_width=True):
            st.session_state.feature_state["Amount"] = 689.00
            st.session_state.feature_state["Time"] = 54000.0  # 3:00 PM
            st.session_state.feature_state["V14"] = -0.3
            st.session_state.feature_state["V17"] = -0.1
            st.session_state.feature_state["V12"] = 0.2
            st.session_state.feature_state["V10"] = -0.2
            st.session_state.feature_state["V4"] = 0.4
            st.session_state.feature_state["V11"] = 0.1

    with preset_col3:
        if st.button("🚨 Suspected Midnight Fraud", use_container_width=True):
            st.session_state.feature_state["Amount"] = 1240.00
            st.session_state.feature_state["Time"] = 10800.0  # 3:00 AM
            st.session_state.feature_state["V14"] = -6.2
            st.session_state.feature_state["V17"] = -6.8
            st.session_state.feature_state["V12"] = -5.4
            st.session_state.feature_state["V10"] = -4.9
            st.session_state.feature_state["V4"] = 4.8
            st.session_state.feature_state["V11"] = 4.1

    with preset_col4:
        if st.button("💳 Fraud Card Testing ($1.99)", use_container_width=True):
            st.session_state.feature_state["Amount"] = 1.99
            st.session_state.feature_state["Time"] = 7200.0  # 2:00 AM
            st.session_state.feature_state["V14"] = -5.1
            st.session_state.feature_state["V17"] = -4.9
            st.session_state.feature_state["V12"] = -4.2
            st.session_state.feature_state["V10"] = -3.8
            st.session_state.feature_state["V4"] = 3.9
            st.session_state.feature_state["V11"] = 3.5

    st.markdown("#### Transaction Parameters")
    param_col1, param_col2, param_col3 = st.columns(3)

    with param_col1:
        amount_input = st.number_input(
            "Transaction Amount ($)",
            min_value=0.01,
            max_value=25000.0,
            value=float(st.session_state.feature_state["Amount"]),
            step=10.0,
        )
        time_seconds = st.slider(
            "Transaction Time (Seconds in 48h period)",
            min_value=0,
            max_value=172800,
            value=int(st.session_state.feature_state["Time"]),
            help="Elapsed seconds since start of transaction logging window.",
        )

    with param_col2:
        st.markdown("**Top Negative Fraud Predictors**")
        v14 = st.slider("V14 (Strong negative correlation with fraud)", -15.0, 10.0, float(st.session_state.feature_state["V14"]), 0.1)
        v17 = st.slider("V17 (Strong negative correlation with fraud)", -15.0, 10.0, float(st.session_state.feature_state["V17"]), 0.1)
        v12 = st.slider("V12 (Strong negative correlation with fraud)", -15.0, 10.0, float(st.session_state.feature_state["V12"]), 0.1)
        v10 = st.slider("V10 (Strong negative correlation with fraud)", -15.0, 10.0, float(st.session_state.feature_state["V10"]), 0.1)

    with param_col3:
        st.markdown("**Top Positive Fraud Predictors**")
        v4 = st.slider("V4 (Strong positive correlation with fraud)", -10.0, 15.0, float(st.session_state.feature_state["V4"]), 0.1)
        v11 = st.slider("V11 (Strong positive correlation with fraud)", -10.0, 15.0, float(st.session_state.feature_state["V11"]), 0.1)

    with st.expander("🔧 Advanced: Inspect and Tweak All Other PCA Features (V1 to V28)"):
        adv_cols = st.columns(4)
        advanced_features = {}
        for idx, f_name in enumerate(FEATURE_COLUMNS):
            if f_name in ["V14", "V17", "V12", "V10", "V4", "V11"]:
                continue
            col_target = adv_cols[idx % 4]
            current_val = float(st.session_state.feature_state.get(f_name, 0.0))
            advanced_features[f_name] = col_target.number_input(
                f"{f_name}",
                value=current_val,
                step=0.2,
                format="%.2f",
            )

    # Assemble full transaction dictionary
    transaction_dict = {
        "Time": float(time_seconds),
        "Amount": float(amount_input),
        "V14": float(v14),
        "V17": float(v17),
        "V12": float(v12),
        "V10": float(v10),
        "V4": float(v4),
        "V11": float(v11),
    }
    transaction_dict.update(advanced_features)
    for col in FEATURE_COLUMNS:
        if col not in transaction_dict:
            transaction_dict[col] = float(st.session_state.feature_state.get(col, 0.0))

    st.markdown("---")
    if st.button("🚀 Score Transaction Now", type="primary", use_container_width=True):
        res = predictor.predict_single(transaction_dict, custom_threshold=decision_threshold)

        res_col1, res_col2, res_col3, res_col4 = st.columns(4)
        prob = res["fraud_probability"]
        tier = res["risk_tier"]

        tier_class = f"tier-{tier.lower()}"

        with res_col1:
            st.metric("Fraud Probability", f"{res['fraud_percentage']:.1f}%")
        with res_col2:
            st.markdown(
                f"""
                <div style="padding-top: 15px;">
                    <span class="risk-badge {tier_class}">{tier} RISK</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with res_col3:
            decision_color = "#EF4444" if res["is_fraud"] else "#10B981"
            st.markdown(
                f"""
                <div style="padding-top: 15px;">
                    <span style="font-size: 1.3rem; font-weight: bold; color: {decision_color};">
                        {res['decision']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with res_col4:
            st.markdown(f"**Action:** `{res['recommended_action']}`")
            st.caption(res["tier_description"])

        # Visual Probability Bar
        st.progress(min(1.0, prob))
        st.caption(
            f"Decision threshold set at {decision_threshold:.2f}. "
            f"Transactions exceeding {decision_threshold:.2f} are declined or flagged for review."
        )

# -------------------------------------------------------------
# TAB 2: Batch CSV Auditor
# -------------------------------------------------------------
with tab2:
    st.subheader("Batch Transaction Auditor & Anomaly Scanner")
    st.write("Upload a transaction dataset (CSV) or generate a batch to audit hundreds of transactions simultaneously.")

    upload_col1, upload_col2 = st.columns([2, 1])

    with upload_col1:
        uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

    with upload_col2:
        st.markdown("<div style='padding-top: 28px;'></div>", unsafe_allow_html=True)
        generate_sample_batch = st.button("⚡ Generate 100 Sample Transactions")

    batch_data = None
    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.success(f"Loaded {len(batch_data):,} transactions from uploaded file.")
        except Exception as e:
            st.error(f"Error parsing uploaded CSV: {e}")
    elif generate_sample_batch:
        batch_data = generate_synthetic_credit_data(n_samples=100, fraud_ratio=0.08, random_state=42)
        st.info("Generated 100 test transactions with high-signal fraud samples.")

    if batch_data is not None:
        # Check required columns
        missing = [c for c in ALL_COLUMNS[:-1] if c not in batch_data.columns]
        if missing:
            st.error(f"Missing required columns in batch data: {missing}")
        else:
            with st.spinner("Scoring batch transactions..."):
                scored_batch = predictor.predict_batch(batch_data, custom_threshold=decision_threshold)

            flagged_count = int(scored_batch["is_fraud_predicted"].sum())
            total_count = len(scored_batch)
            total_amt = scored_batch["Amount"].sum()
            flagged_amt = scored_batch[scored_batch["is_fraud_predicted"] == 1]["Amount"].sum()

            b_col1, b_col2, b_col3, b_col4 = st.columns(4)
            b_col1.metric("Total Transactions", f"{total_count:,}")
            b_col2.metric("Flagged Fraud", f"{flagged_count:,}", f"{(flagged_count/total_count*100):.1f}%")
            b_col3.metric("Total Volume Audited", f"${total_amt:,.2f}")
            b_col4.metric("Prevented Fraud Losses", f"${flagged_amt:,.2f}")

            # Risk Tier Distribution
            st.markdown("#### Flagged Transactions Overview")
            st.dataframe(
                scored_batch[["Time", "Amount", "fraud_probability", "risk_tier", "is_fraud_predicted", "recommended_action"]],
                use_container_width=True,
            )

            # Download Enriched Results
            csv_export = scored_batch.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Enriched Audit Report (CSV)",
                data=csv_export,
                file_name="fraud_audit_report.csv",
                mime="text/csv",
            )

# -------------------------------------------------------------
# TAB 3: Cost & Threshold Lab
# -------------------------------------------------------------
with tab3:
    st.subheader("Financial Impact & Cost-Sensitive Threshold Lab")
    st.markdown(
        """
        Standard machine learning models default to a `0.5` decision cutoff. 
        In financial fraud, missing a fraudulent transaction costs significantly more than 
        momentarily inconveniencing a legitimate customer:
        - **False Negative (Missed Fraud)**: Financial loss + chargeback penalty ($250 avg).
        - **False Positive (False Alarm)**: Customer SMS / friction ($5 avg).
        """
    )

    if threshold_curve:
        curve_df = pd.DataFrame(threshold_curve)

        cost_col1, cost_col2 = st.columns([2, 1])

        with cost_col1:
            st.markdown("#### Expected Financial Loss vs Threshold (τ)")
            # Recalculate cost based on user-inputted unit costs
            custom_costs = (curve_df["false_negatives"] * cost_fn) + (curve_df["false_positives"] * cost_fp)
            curve_df["custom_total_cost"] = custom_costs

            chart_data = curve_df.set_index("threshold")[["custom_total_cost"]]
            st.line_chart(chart_data)

        with cost_col2:
            st.markdown("#### Optimal Threshold Point")
            best_row = curve_df.loc[curve_df["custom_total_cost"].idxmin()]
            st.metric("Optimal Threshold (τ*)", f"{best_row['threshold']:.2f}")
            st.metric("Minimum Expected Loss", f"${best_row['custom_total_cost']:,.0f}")
            st.metric("Recall at Optimal τ", f"{best_row['recall']*100:.1f}%")
            st.metric("Precision at Optimal τ", f"{best_row['precision']*100:.1f}%")

        st.markdown("---")
        st.markdown("#### Precision-Recall Trade-off Curve")
        pr_chart_data = curve_df.set_index("threshold")[["precision", "recall", "f1"]]
        st.line_chart(pr_chart_data)

# -------------------------------------------------------------
# TAB 4: Model Benchmarks & Explainability
# -------------------------------------------------------------
with tab4:
    st.subheader("Model Benchmarks & Production Architecture")

    benchmarks_data = metrics.get("benchmarks", {})
    if benchmarks_data:
        st.markdown("#### Model Performance Comparison")
        rows = []
        for m_name, m_data in benchmarks_data.items():
            opt_eval = m_data.get("optimal_evaluation", {})
            rows.append({
                "Model": m_name,
                "ROC-AUC": f"{opt_eval.get('roc_auc', 0):.4f}",
                "PR-AUC": f"{opt_eval.get('pr_auc', 0):.4f}",
                "F1 Score": f"{opt_eval.get('f1', 0):.4f}",
                "Precision": f"{opt_eval.get('precision', 0):.4f}",
                "Recall": f"{opt_eval.get('recall', 0):.4f}",
                "Calibrated Threshold": f"{opt_eval.get('threshold_used', 0.5):.2f}",
            })
        st.table(pd.DataFrame(rows))

    feature_importances = metrics.get("feature_importances", {})
    if feature_importances:
        st.markdown("#### Top 10 Fraud Feature Drivers")
        top_10 = dict(list(feature_importances.items())[:10])
        feat_df = pd.DataFrame(list(top_10.items()), columns=["Feature", "Importance"]).set_index("Feature")
        st.bar_chart(feat_df)
        st.caption("PCA components V14, V17, V12, and V10 consistently carry the strongest separation signals between legitimate and fraudulent transactions.")
