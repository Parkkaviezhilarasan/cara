"""
CARA - Authentication System
Simple professor/admin login for dashboard access.
Uses hashed passwords stored in JSON file.
No external auth service needed.
"""

import os
import json
import hashlib
import streamlit as st
from datetime import datetime

AUTH_FILE = os.path.join(os.path.dirname(__file__), "users.json")


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def load_users() -> dict:
    if not os.path.exists(AUTH_FILE):
        # Create default users on first run
        default_users = {
            "admin": {
                "password": hash_password("admin123"),
                "role": "admin",
                "name": "Admin"
            },
            "professor": {
                "password": hash_password("prof123"),
                "role": "professor",
                "name": "Professor"
            }
        }
        os.makedirs(os.path.dirname(AUTH_FILE), exist_ok=True)
        with open(AUTH_FILE, "w") as f:
            json.dump(default_users, f, indent=2)
        return default_users
    with open(AUTH_FILE) as f:
        return json.load(f)


def verify_login(username: str, password: str) -> dict:
    users = load_users()
    if username in users:
        if users[username]["password"] == hash_password(password):
            return users[username]
    return {}


def add_user(username: str, password: str, role: str, name: str):
    users = load_users()
    users[username] = {
        "password": hash_password(password),
        "role": role,
        "name": name,
        "created": datetime.now().isoformat()
    }
    with open(AUTH_FILE, "w") as f:
        json.dump(users, f, indent=2)


def login_page():
    """
    Render login page in Streamlit.
    Returns True if logged in, False otherwise.
    Call this at the top of dashboard/app.py
    """
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.user = {}

    if st.session_state.logged_in:
        # Show logout in sidebar
        with st.sidebar:
            st.markdown(f"👤 **{st.session_state.user.get('name', 'User')}**")
            st.markdown(f"Role: `{st.session_state.user.get('role', 'unknown')}`")
            if st.button("🚪 Logout"):
                st.session_state.logged_in = False
                st.session_state.user = {}
                st.rerun()
        return True

    # Login form
    st.markdown("""
    <div style='text-align:center; padding: 50px 0 20px 0'>
        <h1>🎓 CARA</h1>
        <p style='color:gray'>Cognitive & Academic Real-time Advisor</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.subheader("🔐 Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True, type="primary"):
            user = verify_login(username, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.user = user
                st.success(f"Welcome, {user['name']}!")
                st.rerun()
            else:
                st.error("Invalid username or password")

        st.markdown("---")
        st.caption("Default credentials:")
        st.caption("Admin: `admin` / `admin123`")
        st.caption("Professor: `professor` / `prof123`")

    return False


if __name__ == "__main__":
    print("Default users created:")
    users = load_users()
    for u, data in users.items():
        print(f"  {u} ({data['role']})")