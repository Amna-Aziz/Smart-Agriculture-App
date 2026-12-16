"""Feedback storage: Supabase REST when configured in Streamlit secrets.

Secrets needed (Streamlit Cloud > Settings > Secrets):
    SUPABASE_URL = "https://<project>.supabase.co"
    SUPABASE_KEY = "<anon public key>"

Table (run once in Supabase SQL editor):
    create table feedback (
        id bigint generated always as identity primary key,
        disease text,
        confidence double precision,
        correct boolean,
        created_at timestamptz default now()
    );
    alter table feedback enable row level security;
    create policy "anyone can insert feedback" on feedback
        for insert to anon with check (true);
"""

import requests
import streamlit as st


def feedback_configured() -> bool:
    return bool(st.secrets.get("SUPABASE_URL", "") and st.secrets.get("SUPABASE_KEY", ""))


def save_feedback(disease: str, confidence: float, correct: bool) -> bool:
    """Store one feedback row; returns True when saved to the database."""
    if not feedback_configured():
        return False
    try:
        url = st.secrets["SUPABASE_URL"].rstrip("/") + "/rest/v1/feedback"
        response = requests.post(
            url,
            json={"disease": disease, "confidence": confidence, "correct": correct},
            headers={
                "apikey": st.secrets["SUPABASE_KEY"],
                "Authorization": f"Bearer {st.secrets['SUPABASE_KEY']}",
                "Content-Type": "application/json",
            },
            timeout=8,
        )
        return response.status_code in (200, 201, 204)
    except requests.exceptions.RequestException:
        return False
