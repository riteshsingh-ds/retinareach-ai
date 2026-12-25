"""Role-based authentication, permissions, and privacy controls for RetinaReach."""
import hashlib
import os
import streamlit as st
from src.database import log_audit

ROLE_WORKER = "Healthcare Worker"
ROLE_ADMIN = "Administrator"


def _get_secret(key: str, default: str) -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


def _hash_passcode(code: str) -> str:
    return hashlib.sha256(f"retinareach_salt::{code}".encode("utf-8")).hexdigest()


def verify_credentials(role: str, passcode: str) -> bool:
    """Verify role passcode against configured secret or demo default."""
    expected_worker = _get_secret("WORKER_PASSCODE", "camp@tit2029")
    expected_admin = _get_secret("ADMIN_PASSCODE", "admin@tit2029")
    if role == ROLE_ADMIN:
        return _hash_passcode(passcode) == _hash_passcode(expected_admin)
    if role == ROLE_WORKER:
        return _hash_passcode(passcode) == _hash_passcode(expected_worker)
    return False


def init_auth_session():
    if "auth_role" not in st.session_state:
        st.session_state["auth_role"] = None
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = "Guest"


def login_user(role: str, operator_name: str, passcode: str) -> bool:
    if verify_credentials(role, passcode):
        st.session_state["auth_role"] = role
        st.session_state["auth_user"] = operator_name.strip() or role
        log_audit(role, st.session_state["auth_user"], "LOGIN", details="Session authenticated")
        return True
    return False


def logout_user():
    role = st.session_state.get("auth_role") or "Unknown"
    user = st.session_state.get("auth_user") or "Guest"
    if st.session_state.get("auth_role"):
        log_audit(role, user, "LOGOUT", details="Session ended")
    st.session_state["auth_role"] = None
    st.session_state["auth_user"] = "Guest"


def can_export_data() -> bool:
    return st.session_state.get("auth_role") in (ROLE_WORKER, ROLE_ADMIN)


def can_delete_records() -> bool:
    return st.session_state.get("auth_role") == ROLE_ADMIN
