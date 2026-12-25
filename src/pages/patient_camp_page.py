"""Page 5: Patient & Rural Camp Management with Role Permissions, Offline Queue & Audit Logs."""
import streamlit as st
from src.auth import can_delete_records, can_export_data
from src.database import (
    create_camp,
    delete_patient_record,
    delete_screening_record,
    export_dataframe_csv,
    export_dataframe_excel,
    get_audit_logs,
    get_camps,
    get_screenings,
    log_audit,
    update_follow_up_status,
)


def render_patient_camp_page(lang: str = "en"):
    st.markdown("## Patient & Rural Camp Management")
    st.caption(
        "Manage rural screening camps, anonymous patient reference IDs, bilateral (OD/OS) records, "
        "referral follow-ups, and offline-friendly local SQLite synchronization status."
    )

    tab1, tab2, tab3 = st.tabs(["🏕️ Camp Operations", "🧑‍⚕️ Patient & Screening Records", "🔒 Audit Logs"])

    with tab1:
        st.markdown("### Create New Screening Camp")
        with st.form("create_camp_form"):
            c1, c2 = st.columns(2)
            cname = c1.text_input("Camp Name", placeholder="e.g. Berasia Rural Diabetes Eye Camp")
            cloc = c2.text_input("Location", placeholder="e.g. Berasia, Bhopal, MP")
            c3, c4 = st.columns(2)
            cdate = c3.date_input("Camp Date")
            ccoord = c4.text_input("Coordinator / Camp Lead", placeholder="e.g. Community Health Officer")
            submitted = st.form_submit_button("➕ Register Camp")
            if submitted:
                if not cname.strip() or not cloc.strip():
                    st.error("Camp Name and Location are required.")
                else:
                    cid = create_camp(cname, cloc, str(cdate), ccoord)
                    log_audit(
                        st.session_state.get("auth_role") or "Guest",
                        st.session_state.get("auth_user") or "Guest",
                        "CREATE_CAMP",
                        target_id=cid,
                        details=cname,
                    )
                    st.success(f"Camp registered with ID **{cid}**.")
                    st.rerun()

        st.markdown("### Registered Camps & Sync Status")
        camps_df = get_camps()
        st.dataframe(camps_df, use_container_width=True)
        st.info(
            "Offline-Friendly Mode: Records are stored in the local SQLite database (`data/retinareach.db`) "
            "with status `Queued (Local SQLite)`. When an external PostgreSQL/cloud backend is configured, "
            "queued records can be synchronized."
        )

    with tab2:
        df = get_screenings()
        if df.empty:
            st.info("No screening records found.")
        else:
            f1, f2, f3 = st.columns(3)
            search_q = f1.text_input("Search Patient Ref ID / Screening ID", "")
            camp_filter = f2.selectbox("Filter by Camp", ["ALL"] + sorted(df["camp_id"].dropna().unique().tolist()))
            status_filter = f3.selectbox("Filter by Follow-Up", ["ALL", "Pending", "Referred", "Urgent Follow-Up", "Completed"])

            filtered = df.copy()
            if search_q.strip():
                q = search_q.strip().lower()
                filtered = filtered[
                    filtered["patient_ref_id"].astype(str).str.lower().str.contains(q)
                    | filtered["screening_id"].astype(str).str.lower().str.contains(q)
                ]
            if camp_filter != "ALL":
                filtered = filtered[filtered["camp_id"] == camp_filter]
            if status_filter != "ALL":
                filtered = filtered[filtered["follow_up_status"] == status_filter]

            st.dataframe(filtered, use_container_width=True)

            # Follow-up Status Update
            st.markdown("#### Update Follow-Up Status")
            u1, u2, u3 = st.columns([1.5, 1.5, 1])
            sel_sid = u1.selectbox("Screening ID", filtered["screening_id"].tolist())
            new_stat = u2.selectbox("New Status", ["Pending", "Referred", "Urgent Follow-Up", "Completed"])
            if u3.button("Update Status", use_container_width=True):
                update_follow_up_status(sel_sid, new_stat)
                log_audit(
                    st.session_state.get("auth_role") or "Guest",
                    st.session_state.get("auth_user") or "Guest",
                    "UPDATE_FOLLOWUP",
                    target_id=sel_sid,
                    details=new_stat,
                )
                st.success(f"Updated {sel_sid} -> {new_stat}")
                st.rerun()

            # Export Controls
            st.markdown("#### Export Records")
            if can_export_data():
                ex1, ex2 = st.columns(2)
                ex1.download_button(
                    "⬇ Export Filtered CSV",
                    data=export_dataframe_csv(filtered),
                    file_name="retinareach_screenings.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                xls_bytes, xls_err = export_dataframe_excel(filtered)
                if xls_bytes:
                    ex2.download_button(
                        "⬇ Export Filtered Excel (.xlsx)",
                        data=xls_bytes,
                        file_name="retinareach_screenings.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                else:
                    ex2.warning(xls_err)
            else:
                st.warning("Sign in as **Healthcare Worker** or **Administrator** in the sidebar to export records.")

            # Admin Deletion Controls
            st.markdown("#### Record Deletion (Administrator Only)")
            if can_delete_records():
                d1, d2 = st.columns(2)
                with d1:
                    del_sid = st.selectbox("Select Screening ID to Delete", filtered["screening_id"].tolist(), key="del_sid")
                    if st.button("🗑 Delete Screening Record", use_container_width=True):
                        delete_screening_record(del_sid)
                        log_audit("Administrator", st.session_state.get("auth_user", "Admin"), "DELETE_SCREENING", target_id=del_sid)
                        st.success(f"Deleted screening {del_sid}.")
                        st.rerun()
                with d2:
                    del_pid = st.selectbox("Select Patient Ref ID to Delete", sorted(filtered["patient_ref_id"].unique().tolist()), key="del_pid")
                    if st.button("🗑 Delete Patient & All Screenings", use_container_width=True):
                        delete_patient_record(del_pid)
                        log_audit("Administrator", st.session_state.get("auth_user", "Admin"), "DELETE_PATIENT", target_id=del_pid)
                        st.success(f"Deleted patient {del_pid}.")
                        st.rerun()
            else:
                st.info("Record deletion is restricted to **Administrator** role.")

    with tab3:
        st.markdown("### Sensitive Operation Audit Logs")
        if can_export_data():
            st.dataframe(get_audit_logs(), use_container_width=True)
        else:
            st.warning("Sign in via the sidebar to inspect audit logs.")
