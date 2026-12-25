"""Page 2: Screening Dashboard for RetinaReach."""
import plotly.express as px
import streamlit as st
from src.config import DR_CLASSES
from src.database import get_camps, get_screenings


def render_dashboard_page(lang: str = "en"):
    st.markdown("## Screening Dashboard")
    st.caption("Overview of camp screening records, DR severity distribution, and referral priorities. (Includes clearly labelled synthetic demo records for initial showcase.)")

    df = get_screenings()
    camps_df = get_camps()

    total_screenings = len(df)
    total_patients = int(df["patient_ref_id"].nunique()) if not df.empty else 0
    referrals = int(df[df["predicted_class"].fillna(0) >= 2].shape[0]) if not df.empty else 0
    urgent = int(df[df["predicted_class"].fillna(0) >= 3].shape[0]) if not df.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "Total Eye Screenings", str(total_screenings), f"{len(camps_df)} registered camps"),
        (k2, "Patients Screened", str(total_patients), "Unique anonymous ref IDs"),
        (k3, "Referrals Flagged (≥ Mod)", str(referrals), "Moderate / Severe / Prolif."),
        (k4, "Urgent / Immediate", str(urgent), "Classes 3 & 4 priority"),
    ]
    for col, lbl, val, sub in kpis:
        with col:
            st.markdown(
                f"""
                <div class="rr-kpi">
                    <div class="rr-kpi-label">{lbl}</div>
                    <div class="rr-kpi-value">{val}</div>
                    <div class="rr-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)

    if df.empty:
        st.info("No screening records yet. Run a screening in AI Screening or Live Camp Mode.")
        return

    c1, c2 = st.columns(2)
    with c1:
        grade_counts = df["predicted_label"].value_counts().reset_index()
        grade_counts.columns = ["DR Category", "Count"]
        fig = px.bar(
            grade_counts,
            x="DR Category",
            y="Count",
            color="DR Category",
            title="DR Grade Distribution Across Screenings",
            template="plotly_dark",
        )
        fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ref_counts = df["follow_up_status"].value_counts().reset_index()
        ref_counts.columns = ["Follow-Up Status", "Count"]
        fig2 = px.pie(
            ref_counts,
            names="Follow-Up Status",
            values="Count",
            hole=0.48,
            title="Referral & Follow-Up Status",
            template="plotly_dark",
        )
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Recent Screening Activity")
    display_cols = [
        "screening_id",
        "patient_ref_id",
        "eye_side",
        "camp_name",
        "predicted_label",
        "confidence_pct",
        "referral_status",
        "follow_up_status",
        "is_synthetic_demo",
        "created_at",
    ]
    avail_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[avail_cols].head(20), use_container_width=True)
