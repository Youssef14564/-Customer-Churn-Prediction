from __future__ import annotations
from pathlib import Path
from typing import Any
import altair as alt
import pandas as pd
import streamlit as st
from model.predict import inference, load_artifacts
from model.preprocess import (
    CORE_CATEGORICAL_FEATURES,
    RAW_NUMERICAL_FEATURES,
    TARIFF_RATES,
    VALID_AREA_CODES,
)

st.set_page_config(
    page_title="Telecom customer churn prediction",
    page_icon=":material/analytics:",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "Typical loyal subscriber": {
        "Account length": 105,
        "Area code": "415",
        "International plan": "No",
        "Voice mail plan": "Yes",
        "Number vmail messages": 26,
        "Total day minutes": 162.0,
        "Total day calls": 102,
        "Total eve minutes": 195.0,
        "Total eve calls": 100,
        "Total night minutes": 205.0,
        "Total night calls": 98,
        "Total intl minutes": 10.2,
        "Total intl calls": 4,
        "Customer service calls": 1,
    },
    "High-friction support caller": {
        "Account length": 94,
        "Area code": "415",
        "International plan": "No",
        "Voice mail plan": "No",
        "Number vmail messages": 0,
        "Total day minutes": 152.0,
        "Total day calls": 104,
        "Total eve minutes": 225.0,
        "Total eve calls": 99,
        "Total night minutes": 198.0,
        "Total night calls": 101,
        "Total intl minutes": 10.5,
        "Total intl calls": 4,
        "Customer service calls": 5,
    },
    "Heavy daytime bill-shock user": {
        "Account length": 118,
        "Area code": "510",
        "International plan": "No",
        "Voice mail plan": "No",
        "Number vmail messages": 0,
        "Total day minutes": 308.0,
        "Total day calls": 112,
        "Total eve minutes": 258.0,
        "Total eve calls": 105,
        "Total night minutes": 212.0,
        "Total night calls": 96,
        "Total intl minutes": 11.0,
        "Total intl calls": 4,
        "Customer service calls": 2,
    },
    "At-risk international subscriber": {
        "Account length": 112,
        "Area code": "408",
        "International plan": "Yes",
        "Voice mail plan": "No",
        "Number vmail messages": 0,
        "Total day minutes": 236.0,
        "Total day calls": 98,
        "Total eve minutes": 210.0,
        "Total eve calls": 102,
        "Total night minutes": 196.0,
        "Total night calls": 100,
        "Total intl minutes": 14.2,
        "Total intl calls": 2,
        "Customer service calls": 2,
    },
}


@st.cache_resource
def get_model_bundle() -> tuple[Any, dict[str, Any]]:
    return load_artifacts()


@st.cache_data(ttl="30m", max_entries=5)
def load_sample_holdout_dataframe() -> pd.DataFrame:
    for candidate in (
        PROJECT_ROOT / "data" / "churn-bigml-20.csv",
        PROJECT_ROOT / "churn-bigml-20.csv",
    ):
        if candidate.exists():
            return pd.read_csv(candidate)
    return pd.DataFrame(list(PRESET_PROFILES.values()))


def _widget_key(feature_name: str) -> str:
    return f"input_{feature_name.lower().replace(' ', '_')}"


def apply_preset_profile(profile_name: str) -> None:
    profile = PRESET_PROFILES[profile_name]
    for feat, val in profile.items():
        st.session_state[_widget_key(feat)] = val


try:
    _, model_metadata = get_model_bundle()
except FileNotFoundError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

calibrated_threshold = float(model_metadata.get("decision_threshold", 0.50))

st.session_state.setdefault("decision_threshold", calibrated_threshold)
st.session_state.setdefault("use_sample_batch", False)
for _feat, _default_val in PRESET_PROFILES["Typical loyal subscriber"].items():
    st.session_state.setdefault(_widget_key(_feat), _default_val)


def reset_threshold() -> None:
    st.session_state["decision_threshold"] = calibrated_threshold

with st.sidebar:
    st.subheader("Prediction settings", icon=":material/tune:")
    active_threshold = st.slider(
        "Churn decision threshold",
        min_value=0.15,
        max_value=0.85,
        step=0.01,
        key="decision_threshold",
        help="Subscribers with predicted churn probability at or above this cutoff are flagged as Churn.",
    )
    st.button(
        f"Reset to calibrated ({calibrated_threshold:.2f})",
        icon=":material/restart_alt:",
        on_click=reset_threshold,
        width="stretch",
    )

    st.space("small")
    with st.container(border=True):
        st.badge("Production pipeline", icon=":material/verified:", color="green")
        st.markdown(f"**{model_metadata.get('model_name', 'XGBoost Classifier')}**")
        holdout_stats = model_metadata.get("holdout_metrics", {})
        ds_stats = model_metadata.get("dataset_summary", {})
        st.caption(
            f"Trained on {ds_stats.get('train_rows', 2666):,} subscribers (`churn-bigml-80.csv`) "
            f"and verified on {ds_stats.get('test_rows', 667):,} unseen hold-out subscribers (`churn-bigml-20.csv`)."
        )
        if holdout_stats:
            st.table(
                {
                    "Hold-out F1": f"{holdout_stats.get('f1', 0.0):.2%}",
                    "Hold-out recall": f"{holdout_stats.get('recall', 0.0):.2%}",
                    "Hold-out precision": f"{holdout_stats.get('precision', 0.0):.2%}",
                    "Hold-out ROC-AUC": f"{holdout_stats.get('roc_auc', 0.0):.4f}",
                    "Hold-out PR-AUC": f"{holdout_stats.get('pr_auc', 0.0):.4f}",
                },
                border="horizontal",
                alt="Summary of hold-out evaluation metrics on unseen test set",
            )

st.title("Telecom customer churn prediction", icon=":material/cell_tower:")
st.caption(
    "Predict subscriber churn risk, inspect customer-level risk drivers, and score batch subscriber cohorts "
    "using the Orange Telecom Churn dataset."
)

tab_single, tab_batch, tab_insights = st.tabs(
    [
        ":material/person_search: Single customer prediction",
        ":material/upload_file: Batch CSV prediction",
        ":material/monitoring: Model performance & insights",
    ]
)

with tab_single:
    st.markdown("**Load a sample subscriber profile**")
    with st.container(horizontal=True):
        for preset_label, preset_icon in [
            ("Typical loyal subscriber", ":material/verified_user:"),
            ("High-friction support caller", ":material/support_agent:"),
            ("Heavy daytime bill-shock user", ":material/trending_up:"),
            ("At-risk international subscriber", ":material/public:"),
        ]:
            st.button(
                preset_label,
                icon=preset_icon,
                key=f"preset_btn_{preset_label}",
                on_click=apply_preset_profile,
                args=(preset_label,),
            )

    with st.container(border=True):
        st.subheader("Subscriber account & usage inputs", icon=":material/edit_note:")
        st.caption(
            "Note: Redundant billing columns (`Total day/eve/night/intl charge`, r = 1.0 with call minutes) "
            "are excluded from model inputs to prevent multicollinearity and are calculated automatically from call minutes."
        )

        col_acct, col_day_eve, col_night_intl = st.columns(3)

        with col_acct:
            st.markdown("**Account & service plans**")
            account_length = st.number_input(
                "Account length (months)",
                min_value=1,
                max_value=300,
                step=1,
                key=_widget_key("Account length"),
            )
            area_code_sel = st.segmented_control(
                "Area code (categorical)",
                options=VALID_AREA_CODES,
                key=_widget_key("Area code"),
            )
            intl_plan_sel = st.segmented_control(
                "International plan",
                options=["No", "Yes"],
                key=_widget_key("International plan"),
            )
            vmail_plan_sel = st.segmented_control(
                "Voice mail plan",
                options=["No", "Yes"],
                key=_widget_key("Voice mail plan"),
            )
            vmail_messages = st.number_input(
                "Number of voice mail messages",
                min_value=0,
                max_value=60,
                step=1,
                key=_widget_key("Number vmail messages"),
            )
            service_calls = st.slider(
                "Customer service calls",
                min_value=0,
                max_value=10,
                step=1,
                key=_widget_key("Customer service calls"),
            )

        with col_day_eve:
            st.markdown("**Daytime & evening usage**")
            day_minutes = st.number_input(
                f"Total day minutes (${TARIFF_RATES['day']:.2f}/min)",
                min_value=0.0,
                max_value=450.0,
                step=1.0,
                format="%.1f",
                key=_widget_key("Total day minutes"),
            )
            day_calls = st.number_input(
                "Total day calls",
                min_value=0,
                max_value=220,
                step=1,
                key=_widget_key("Total day calls"),
            )
            eve_minutes = st.number_input(
                f"Total evening minutes (${TARIFF_RATES['eve']:.3f}/min)",
                min_value=0.0,
                max_value=450.0,
                step=1.0,
                format="%.1f",
                key=_widget_key("Total eve minutes"),
            )
            eve_calls = st.number_input(
                "Total evening calls",
                min_value=0,
                max_value=220,
                step=1,
                key=_widget_key("Total eve calls"),
            )

        with col_night_intl:
            st.markdown("**Night & international usage**")
            night_minutes = st.number_input(
                f"Total night minutes (${TARIFF_RATES['night']:.3f}/min)",
                min_value=0.0,
                max_value=450.0,
                step=1.0,
                format="%.1f",
                key=_widget_key("Total night minutes"),
            )
            night_calls = st.number_input(
                "Total night calls",
                min_value=0,
                max_value=220,
                step=1,
                key=_widget_key("Total night calls"),
            )
            intl_minutes = st.number_input(
                f"Total international minutes (${TARIFF_RATES['intl']:.2f}/min)",
                min_value=0.0,
                max_value=40.0,
                step=0.5,
                format="%.1f",
                key=_widget_key("Total intl minutes"),
            )
            intl_calls = st.number_input(
                "Total international calls",
                min_value=0,
                max_value=30,
                step=1,
                key=_widget_key("Total intl calls"),
            )

    area_code_val = area_code_sel or "415"
    intl_plan_val = intl_plan_sel or "No"
    vmail_plan_val = vmail_plan_sel or "No"

    if vmail_plan_val == "No" and vmail_messages > 0:
        st.caption(
            ":orange-badge[Input note] Voice mail plan is set to 'No' while voice mail messages > 0. "
            "In Orange Telecom records, non-plan subscribers normally carry 0 voice mail messages."
        )

    customer_payload: dict[str, Any] = {
        "Account length": int(account_length),
        "Area code": str(area_code_val),
        "International plan": str(intl_plan_val),
        "Voice mail plan": str(vmail_plan_val),
        "Number vmail messages": int(vmail_messages),
        "Total day minutes": float(day_minutes),
        "Total day calls": int(day_calls),
        "Total eve minutes": float(eve_minutes),
        "Total eve calls": int(eve_calls),
        "Total night minutes": float(night_minutes),
        "Total night calls": int(night_calls),
        "Total intl minutes": float(intl_minutes),
        "Total intl calls": int(intl_calls),
        "Customer service calls": int(service_calls),
    }

    prediction_result = inference(customer_payload, threshold=active_threshold)
    assert isinstance(prediction_result, dict)

    churn_prob = float(prediction_result["churn_probability"])
    is_churn = bool(prediction_result["churn"])
    risk_tier = str(prediction_result["risk_tier"])

    tier_colors = {
        "Low risk": "green",
        "Moderate risk": "orange",
        "High risk": "red",
        "Critical risk": "red",
    }
    tier_icons = {
        "Low risk": ":material/check_circle:",
        "Moderate risk": ":material/info:",
        "High risk": ":material/warning:",
        "Critical risk": ":material/priority_high:",
    }

    st.subheader("Prediction outcome & risk diagnostics", icon=":material/clinical_notes:")
    st.badge(
        f"{risk_tier} — Predicted {prediction_result['label']}",
        icon=tier_icons.get(risk_tier, ":material/info:"),
        color=tier_colors.get(risk_tier, "blue"),
    )

    with st.container(horizontal=True):
        st.metric(
            "Predicted class",
            prediction_result["label"],
            delta="Retention action needed" if is_churn else "Likely to stay",
            delta_color="inverse" if is_churn else "normal",
            border=True,
        )
        prob_diff_pp = (churn_prob - active_threshold) * 100.0
        st.metric(
            "Churn probability",
            f"{churn_prob:.1%}",
            delta=f"{prob_diff_pp:+.1f} pp vs. {active_threshold:.0%} threshold",
            delta_color="inverse",
            border=True,
        )
        st.metric(
            "Decision confidence",
            f"{float(prediction_result['confidence']):.1%}",
            border=True,
        )
        st.metric(
            "Implied monthly bill",
            f"${float(prediction_result['estimated_monthly_charge']):.2f}",
            border=True,
        )

    prob_bar_df = pd.DataFrame(
        [
            {
                "Metric": "Churn probability",
                "Probability": churn_prob,
                "Status": "Above threshold (Churn)" if is_churn else "Below threshold (Non-Churn)",
            }
        ]
    )
    threshold_rule_df = pd.DataFrame([{"Threshold": active_threshold}])

    bar_layer = (
        alt.Chart(prob_bar_df)
        .mark_bar(height=28, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title="Predicted churn probability"),
            ),
            y=alt.Y("Metric:N", axis=alt.Axis(title=None, labels=False, ticks=False)),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Below threshold (Non-Churn)", "Above threshold (Churn)"],
                    range=["#1a7f37", "#cf222e"],
                ),
                legend=None,
            ),
            tooltip=[alt.Tooltip("Probability:Q", format=".2%"), "Status:N"],
        )
    )
    rule_layer = (
        alt.Chart(threshold_rule_df)
        .mark_rule(color="#1f2328", strokeDash=[5, 4], size=2)
        .encode(
            x="Threshold:Q",
            tooltip=[alt.Tooltip("Threshold:Q", format=".0%", title="Active decision threshold")],
        )
    )
    st.altair_chart(
        (bar_layer + rule_layer).properties(height=85),
        alt="Horizontal gauge comparing subscriber churn probability against the active decision threshold",
    )

    col_drivers, col_actions = st.columns(2)
    with col_drivers:
        with st.container(border=True):
            st.subheader("Subscriber risk & protective drivers", icon=":material/psychology:")
            if prediction_result["risk_factors"]:
                st.markdown("**Risk factors elevating churn probability**")
                for factor in prediction_result["risk_factors"]:
                    st.markdown(f"- :red-badge[Risk] {factor}")
            else:
                st.markdown("- :green-badge[Clean] No elevated churn risk triggers detected.")

            if prediction_result["protective_factors"]:
                st.markdown("**Protective retention factors**")
                for p_factor in prediction_result["protective_factors"]:
                    st.markdown(f"- :green-badge[Protective] {p_factor}")

            breakdown = prediction_result["charge_breakdown"]
            st.markdown("**Implied tariff billing breakdown**")
            st.table(
                {
                    "Daytime charge ($0.17/min)": f"${breakdown['day']:.2f}",
                    "Evening charge ($0.085/min)": f"${breakdown['evening']:.2f}",
                    "Night charge ($0.045/min)": f"${breakdown['night']:.2f}",
                    "International charge ($0.27/min)": f"${breakdown['international']:.2f}",
                    "Estimated monthly total": f"**${breakdown['total']:.2f}**",
                },
                border="horizontal",
                alt="Implied monthly charge breakdown across daytime, evening, night, and international usage",
            )

    with col_actions:
        with st.container(border=True):
            st.subheader("Recommended retention playbook", icon=":material/handshake:")
            for idx, action_item in enumerate(prediction_result["recommended_actions"], start=1):
                st.markdown(f"**{idx}.** {action_item}")

with tab_batch:
    st.subheader("Batch subscriber churn scoring", icon=":material/dataset:")
    st.caption(
        "Upload a customer CSV containing the 14 core usage and plan features (raw 19/20-column Orange Telecom CSVs "
        "containing `State`, `* charge` columns, or `Churn` are also supported automatically)."
    )

    sample_holdout_df = load_sample_holdout_dataframe()
    template_cols = RAW_NUMERICAL_FEATURES + CORE_CATEGORICAL_FEATURES
    template_csv_bytes = sample_holdout_df[template_cols].head(10).to_csv(index=False).encode("utf-8")

    with st.container(horizontal=True, vertical_alignment="center"):
        use_sample_toggle = st.toggle(
            "Preview with 30 hold-out test subscribers (`churn-bigml-20.csv`)",
            key="use_sample_batch",
        )
        st.download_button(
            "Download 10-row CSV template",
            data=template_csv_bytes,
            file_name="orange_telecom_batch_template.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    uploaded_file = st.file_uploader(
        "Upload subscriber CSV file",
        type=["csv"],
    )

    batch_input_df: pd.DataFrame | None = None
    batch_source_label = ""

    if uploaded_file is not None:
        try:
            batch_input_df = pd.read_csv(uploaded_file)
            batch_source_label = f"Uploaded file `{uploaded_file.name}` ({len(batch_input_df):,} rows)"
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not parse uploaded CSV: {exc}", icon=":material/error:")
    elif use_sample_toggle:
        batch_input_df = sample_holdout_df.head(30).copy()
        batch_source_label = "Sample 30 subscribers from `data/churn-bigml-20.csv`"

    if batch_input_df is not None:
        try:
            scored_df = inference(batch_input_df, threshold=active_threshold)
            assert isinstance(scored_df, pd.DataFrame)

            st.caption(f"Scored source: {batch_source_label}")

            total_rows = len(scored_df)
            flagged_churners = int((scored_df["prediction"] == 1).sum())
            flagged_pct = (flagged_churners / total_rows * 100.0) if total_rows else 0.0
            revenue_at_risk = float(
                scored_df.loc[scored_df["prediction"] == 1, "estimated_monthly_charge"].sum()
            )

            with st.container(horizontal=True):
                st.metric("Subscribers scored", f"{total_rows:,}", border=True)
                st.metric("Flagged churners", f"{flagged_churners:,}", border=True)
                st.metric("Predicted churn rate", f"{flagged_pct:.1f}%", border=True)
                st.metric("Monthly billings at risk", f"${revenue_at_risk:,.2f}", border=True)

            tier_filter = st.pills(
                "Filter results by risk tier",
                options=["Critical risk", "High risk", "Moderate risk", "Low risk"],
                default=["Critical risk", "High risk", "Moderate risk", "Low risk"],
                selection_mode="multi",
                key="batch_tier_filter",
            )
            active_tiers = tier_filter or ["Critical risk", "High risk", "Moderate risk", "Low risk"]
            filtered_scored = scored_df[scored_df["risk_tier"].isin(active_tiers)].sort_values(
                "churn_probability", ascending=False
            )

            display_priority_cols = [
                "predicted_label",
                "churn_probability",
                "risk_tier",
                "estimated_monthly_charge",
                "top_risk_driver",
            ] + [c for c in scored_df.columns if c not in {
                "predicted_label",
                "churn_probability",
                "risk_tier",
                "estimated_monthly_charge",
                "top_risk_driver",
                "prediction",
                "confidence",
            }]

            st.dataframe(
                filtered_scored[display_priority_cols],
                hide_index=True,
                column_config={
                    "predicted_label": st.column_config.TextColumn("Prediction"),
                    "churn_probability": st.column_config.ProgressColumn(
                        "Churn probability",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.3f",
                    ),
                    "risk_tier": st.column_config.TextColumn("Risk tier"),
                    "estimated_monthly_charge": st.column_config.NumberColumn(
                        "Est. monthly bill",
                        format="$%.2f",
                    ),
                    "top_risk_driver": st.column_config.TextColumn("Primary driver"),
                },
                alt="Scored batch subscriber table sorted by predicted churn probability",
            )

            scored_csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download full scored predictions CSV",
                data=scored_csv_bytes,
                file_name="churn_predictions_scored.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
            )
        except (ValueError, TypeError) as exc:
            st.error(str(exc), icon=":material/error:")

with tab_insights:
    st.subheader("Unseen hold-out evaluation (`churn-bigml-20.csv`)", icon=":material/fact_check:")
    holdout = model_metadata.get("holdout_metrics", {})

    if holdout:
        with st.container(horizontal=True):
            st.metric("Hold-out F1-score", f"{holdout['f1']:.2%}", border=True)
            st.metric("Hold-out recall", f"{holdout['recall']:.2%}", border=True)
            st.metric("Hold-out precision", f"{holdout['precision']:.2%}", border=True)
            st.metric("Hold-out PR-AUC", f"{holdout['pr_auc']:.4f}", border=True)
            st.metric("Hold-out ROC-AUC", f"{holdout['roc_auc']:.4f}", border=True)
            st.metric("Hold-out accuracy", f"{holdout['accuracy']:.2%}", border=True)

        curves = model_metadata.get("curves", {})
        col_roc, col_pr = st.columns(2)

        with col_roc:
            with st.container(border=True):
                st.subheader("Hold-out ROC curve", icon=":material/timeline:")
                roc_df = pd.DataFrame(curves.get("roc", []))
                if not roc_df.empty:
                    roc_chart = (
                        alt.Chart(roc_df)
                        .mark_area(
                            line={"color": "#0969da", "strokeWidth": 2.5},
                            color=alt.Gradient(
                                gradient="linear",
                                stops=[
                                    alt.GradientStop(color="rgba(9, 105, 218, 0.05)", offset=0),
                                    alt.GradientStop(color="rgba(9, 105, 218, 0.30)", offset=1),
                                ],
                                x1=1,
                                x2=1,
                                y1=1,
                                y2=0,
                            ),
                        )
                        .encode(
                            x=alt.X("fpr:Q", title="False positive rate"),
                            y=alt.Y("tpr:Q", title="True positive rate (recall)"),
                            tooltip=[
                                alt.Tooltip("fpr:Q", format=".3f", title="FPR"),
                                alt.Tooltip("tpr:Q", format=".3f", title="TPR"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(
                        roc_chart,
                        alt=f"Hold-out ROC curve achieving {holdout['roc_auc']:.4f} AUC",
                    )

        with col_pr:
            with st.container(border=True):
                st.subheader("Hold-out precision-recall curve", icon=":material/trending_down:")
                pr_df = pd.DataFrame(curves.get("pr", []))
                if not pr_df.empty:
                    pr_chart = (
                        alt.Chart(pr_df)
                        .mark_line(color="#cf222e", strokeWidth=2.5)
                        .encode(
                            x=alt.X("recall:Q", title="Recall (sensitivity)"),
                            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1.02])),
                            tooltip=[
                                alt.Tooltip("recall:Q", format=".3f", title="Recall"),
                                alt.Tooltip("precision:Q", format=".3f", title="Precision"),
                            ],
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(
                        pr_chart,
                        alt=f"Hold-out precision-recall curve achieving {holdout['pr_auc']:.4f} PR-AUC",
                    )

        col_fi, col_cm = st.columns([3, 2])
        with col_fi:
            with st.container(border=True):
                st.subheader("Global feature importance (hold-out F1 drop)", icon=":material/bar_chart:")
                perm_records = model_metadata.get("feature_importance", {}).get("permutation_f1_drop", [])
                if perm_records:
                    perm_df = pd.DataFrame(perm_records)
                    fi_chart = (
                        alt.Chart(perm_df)
                        .mark_bar(color="#0969da", cornerRadiusEnd=3)
                        .encode(
                            x=alt.X("f1_drop_mean:Q", title="Mean decrease in hold-out F1-score"),
                            y=alt.Y("feature:N", sort="-x", title=None),
                            tooltip=[
                                alt.Tooltip("feature:N", title="Feature"),
                                alt.Tooltip("f1_drop_mean:Q", format=".4f", title="Mean F1 drop"),
                                alt.Tooltip("f1_drop_std:Q", format=".4f", title="Std dev"),
                            ],
                        )
                        .properties(height=320)
                    )
                    st.altair_chart(
                        fi_chart,
                        alt="Horizontal bar chart ranking raw input features by hold-out permutation F1 importance",
                    )

        with col_cm:
            with st.container(border=True):
                st.subheader("Hold-out confusion matrix", icon=":material/grid_view:")
                cm_dict = holdout.get("confusion_matrix", {})
                if cm_dict:
                    cm_table = pd.DataFrame(
                        {
                            "Predicted Non-Churn (0)": [
                                f"{cm_dict.get('tn', 0)} (True Negative)",
                                f"{cm_dict.get('fn', 0)} (False Negative)",
                            ],
                            "Predicted Churn (1)": [
                                f"{cm_dict.get('fp', 0)} (False Positive)",
                                f"{cm_dict.get('tp', 0)} (True Positive)",
                            ],
                        },
                        index=["Actual Non-Churn (0)", "Actual Churn (1)"],
                    )
                    st.table(
                        cm_table,
                        alt="Hold-out test set confusion matrix at the calibrated probability threshold",
                    )
                    st.caption(
                        f"Evaluated on {model_metadata.get('dataset_summary', {}).get('test_rows', 667)} "
                        f"unseen subscribers at threshold = {holdout.get('threshold', calibrated_threshold):.2f}."
                    )

    cv_records = model_metadata.get("cv_5fold_summary", [])
    if cv_records:
        with st.container(border=True):
            st.subheader("5-fold stratified cross-validation benchmark (`churn-bigml-80.csv`)", icon=":material/leaderboard:")
            cv_df = pd.DataFrame(cv_records)
            st.dataframe(
                cv_df,
                hide_index=True,
                column_config={
                    "CV F1": st.column_config.NumberColumn(format="%.4f"),
                    "CV F1 Std": st.column_config.NumberColumn(format="%.4f"),
                    "CV Recall": st.column_config.NumberColumn(format="%.4f"),
                    "CV Precision": st.column_config.NumberColumn(format="%.4f"),
                    "CV PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "CV ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "CV Balanced Acc": st.column_config.NumberColumn(format="%.4f"),
                    "CV Accuracy": st.column_config.NumberColumn(format="%.4f"),
                },
                alt="5-fold stratified cross-validation comparison across 9 candidate pipelines",
            )
