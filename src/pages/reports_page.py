"""Page 8: Report Center — Generate Single or Bilateral PDF Reports & Data Exports."""
import json
import streamlit as st
from src.auth import can_export_data
from src.config import DR_CLASSES, MEDICAL_DISCLAIMER
from src.database import export_dataframe_csv, export_dataframe_excel, get_screenings
from src.pdf_report import generate_screening_pdf


def render_reports_page(lang: str = "en"):
    st.markdown("## 📄 Report Center")
    st.caption("Generate standardized PDF screening reports (single-eye or combined bilateral OD + OS) and export camp records.")

    df = get_screenings()
    if df.empty:
        st.info("No screening records available to generate reports.")
        return

    patient_ids = sorted(df["patient_ref_id"].unique().tolist())
    sel_pt = st.selectbox("Select Patient Reference ID", patient_ids)
    pt_rows = df[df["patient_ref_id"] == sel_pt]

    st.dataframe(
        pt_rows[["screening_id", "eye_side", "camp_name", "quality_state", "predicted_label", "confidence_pct", "referral_status", "created_at"]],
        use_container_width=True,
    )

    eye_results = []
    for _, row in pt_rows.iterrows():
        probs = {}
        if row.get("probabilities_json"):
            try:
                probs = json.loads(row["probabilities_json"])
            except Exception:
                probs = {}
        cls_id = int(row["predicted_class"]) if row["predicted_class"] is not None else 0
        cls_info = DR_CLASSES.get(cls_id, DR_CLASSES[0])
        pred_dict = {
            "predicted_class": cls_id,
            "predicted_label": row["predicted_label"],
            "confidence_pct": float(row["confidence_pct"] or 0.0),
            "probabilities_pct": probs,
            "severity_badge": row["referral_status"] or cls_info["badge"],
            "referral_guidance": cls_info["referral"],
            "model_type": row["source_mode"] or "efficientnet",
            "model_version": row["model_version"] or "1.0.0",
            "inference_time_ms": float(row["inference_time_ms"] or 0.0),
        }
        eye_results.append(
            {
                "screening_id": row["screening_id"],
                "eye_side": row["eye_side"],
                "quality_state": row["quality_state"],
                "prediction": pred_dict,
                "image": None,
            }
        )

    camp_name = str(pt_rows.iloc[0]["camp_name"] or "Rural Health Camp")
    scr_date = str(pt_rows.iloc[0]["created_at"])[:10]
    pdf_bytes = generate_screening_pdf(
        patient_ref_id=sel_pt,
        camp_name=camp_name,
        screening_date=scr_date,
        eye_results=eye_results,
    )

    st.download_button(
        f"📥 Download PDF Report for {sel_pt}",
        data=pdf_bytes,
        file_name=f"RetinaReach_{sel_pt}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    st.markdown("---")
    st.markdown("### Bulk Camp Data Export")
    if can_export_data():
        c1, c2 = st.columns(2)
        c1.download_button(
            "⬇ Download All Records (CSV)",
            data=export_dataframe_csv(df),
            file_name="retinareach_all_records.csv",
            mime="text/csv",
            use_container_width=True,
        )
        xls_bytes, xls_err = export_dataframe_excel(df)
        if xls_bytes:
            c2.download_button(
                "⬇ Download All Records (Excel)",
                data=xls_bytes,
                file_name="retinareach_all_records.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        else:
            c2.warning(xls_err)
    else:
        st.info("Sign in via the sidebar (Healthcare Worker or Administrator) to enable bulk CSV/Excel export.")

    st.markdown(f'<div class="rr-disclaimer">{MEDICAL_DISCLAIMER}</div>', unsafe_allow_html=True)
