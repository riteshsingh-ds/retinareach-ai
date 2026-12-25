"""Page 7: Camp Analytics & Real Model Evaluation Dashboard."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import MODEL_DIR
from src.database import get_screenings
from src.model_pipeline import load_model_metadata


def render_analytics_page(lang: str = "en"):
    st.markdown("## 📊 Camp Analytics & Model Evaluation")

    tab_camp, tab_model = st.tabs(["🏕️ Camp Screening Analytics", "🧠 Model Evaluation & Comparison"])

    with tab_camp:
        df = get_screenings()
        if df.empty:
            st.info("No screening data available yet.")
        else:
            df["date_only"] = pd.to_datetime(df["created_at"], errors="coerce").dt.date
            c1, c2 = st.columns(2)
            camps = ["ALL"] + sorted(df["camp_name"].dropna().unique().tolist())
            sel_camp = c1.selectbox("Camp Filter", camps)
            min_d, max_d = df["date_only"].min(), df["date_only"].max()
            date_range = c2.date_input("Date Range", value=(min_d, max_d))

            fdf = df.copy()
            if sel_camp != "ALL":
                fdf = fdf[fdf["camp_name"] == sel_camp]
            if isinstance(date_range, tuple) and len(date_range) == 2:
                fdf = fdf[(fdf["date_only"] >= date_range[0]) & (fdf["date_only"] <= date_range[1])]

            p1, p2 = st.columns(2)
            with p1:
                camp_grp = fdf.groupby(["camp_name", "predicted_label"]).size().reset_index(name="Count")
                fig1 = px.bar(
                    camp_grp,
                    x="camp_name",
                    y="Count",
                    color="predicted_label",
                    title="Camp-wise DR Severity Breakdown",
                    template="plotly_dark",
                )
                fig1.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig1, use_container_width=True)

            with p2:
                trend = fdf.groupby(["date_only", "referral_status"]).size().reset_index(name="Count")
                fig2 = px.line(
                    trend,
                    x="date_only",
                    y="Count",
                    color="referral_status",
                    markers=True,
                    title="Referral Priority Trends Over Time",
                    template="plotly_dark",
                )
                fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig2, use_container_width=True)

            eye_grp = fdf.groupby(["eye_side", "predicted_label"]).size().reset_index(name="Count")
            fig3 = px.bar(
                eye_grp,
                x="eye_side",
                y="Count",
                color="predicted_label",
                barmode="group",
                title="Bilateral Distribution: Right Eye (OD) vs Left Eye (OS)",
                template="plotly_dark",
            )
            fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, use_container_width=True)

    with tab_model:
        meta = load_model_metadata()
        comp = meta.get("comparison", {})
        if not comp:
            st.warning("No saved evaluation metrics found yet. Run `python -m src.train` to generate real test metrics.")
            return

        primary = comp.get("primary", {})
        baseline = comp.get("baseline", {})

        st.markdown("### EfficientNetB0 vs Baseline CNN (Independent Patient-Level Test Set)")
        comp_df = pd.DataFrame(
            [
                {
                    "Model": primary.get("model_name", "EfficientNetB0"),
                    "Test Samples": primary.get("test_samples"),
                    "Accuracy": primary.get("accuracy"),
                    "Macro Precision": primary.get("precision_macro"),
                    "Macro Recall": primary.get("recall_macro"),
                    "Macro F1": primary.get("f1_macro"),
                    "Weighted F1": primary.get("f1_weighted"),
                    "ROC-AUC (Macro OvR)": primary.get("roc_auc_macro_ovr"),
                    "Avg Infer (ms/img)": primary.get("avg_inference_ms_per_image"),
                },
                {
                    "Model": baseline.get("model_name", "Baseline CNN"),
                    "Test Samples": baseline.get("test_samples"),
                    "Accuracy": baseline.get("accuracy"),
                    "Macro Precision": baseline.get("precision_macro"),
                    "Macro Recall": baseline.get("recall_macro"),
                    "Macro F1": baseline.get("f1_macro"),
                    "Weighted F1": baseline.get("f1_weighted"),
                    "ROC-AUC (Macro OvR)": baseline.get("roc_auc_macro_ovr"),
                    "Avg Infer (ms/img)": baseline.get("avg_inference_ms_per_image"),
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True)

        cm_path = MODEL_DIR / "confusion_matrix.png"
        pr_path = MODEL_DIR / "pr_curves.png"
        i1, i2 = st.columns(2)
        if cm_path.exists():
            i1.image(str(cm_path), caption="Confusion Matrix (Independent Test Set)", use_container_width=True)
        if pr_path.exists():
            i2.image(str(pr_path), caption="Per-Class Precision-Recall Curves", use_container_width=True)

        if primary.get("per_class_report"):
            st.markdown("#### Per-Class Performance (EfficientNetB0)")
            rep = {
                k: v
                for k, v in primary["per_class_report"].items()
                if isinstance(v, dict)
            }
            st.dataframe(pd.DataFrame(rep).T, use_container_width=True)
