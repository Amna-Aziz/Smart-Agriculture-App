import json
from datetime import datetime
from io import BytesIO
from zoneinfo import ZoneInfo

import numpy as np
import requests
import streamlit as st
from gtts import gTTS
from keras.applications.resnet50 import preprocess_input
from PIL import Image

from agent_ui import render_agent
from agrismart_logic import (
    fertilizer_requirements,
    full_bags_needed,
    get_severity,
    get_spray_weather_status,
    image_quality,
    model_agreement,
    soil_advisories,
    spray_mix,
    weather_alerts,
    whatsapp_share_url,
)
from assistant import get_agri_assistant_response
from data import (
    DISEASE_LIBRARY,
    EXTRA_LIBRARY,
    SPECIALIZED_TREATMENT,
    URDU_ASSISTANT_RESPONSES,
    URDU_DISEASE_NAMES,
    URDU_SYMPTOMS,
    URDU_TREATMENT_DB,
    treatment_db,
)
from feedback import save_feedback
from mandi import fetch_mandi_prices
from models import load_disease_model, second_opinion_prediction, specialized_prediction
from report import build_diagnosis_pdf, create_disease_severity_overlay
from translations import URDU_UI, URDU_WEATHER_CONDITIONS
from weather_advice import fetch_open_meteo, get_weather_sowing_advice

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="AgriSmart AI - Decision Support System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="auto"
)






ui_language = st.sidebar.radio(
    "Language / زبان",
    ["English", "اردو"],
    horizontal=True,
    key="ui_language"
)


def tr(text: str) -> str:
    return URDU_UI.get(text, text) if ui_language == "اردو" else text


def display_disease_name(raw_class: str, english_name: str) -> str:
    if ui_language == "اردو":
        return URDU_DISEASE_NAMES.get(raw_class, english_name)
    return english_name

# =========================================================
# CUSTOM STYLING
# =========================================================
if ui_language == "اردو":
    st.markdown(
        "<style>.block-container, [data-testid='stSidebar'] { direction: rtl; text-align: right; }</style>",
        unsafe_allow_html=True,
    )

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Noto Nastaliq Urdu', sans-serif;
    }
    .stApp { background: #F4F8F3; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1420px; }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    @keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }

    /* ---------- Hero ---------- */
    .hero {
        position: relative; overflow: hidden;
        background: linear-gradient(120deg, #123B1E 0%, #1B5E20 55%, #2E7D32 100%);
        border-radius: 24px; padding: 2.4rem 2.6rem 2rem; color: #fff;
        box-shadow: 0 18px 40px rgba(27,94,32,.28); animation: fadeUp .6s ease-out;
    }
    .hero::after {
        content: ""; position: absolute; right: -70px; top: -90px;
        width: 300px; height: 300px; border-radius: 50%;
        background: radial-gradient(circle, rgba(255,255,255,.20), rgba(255,255,255,0) 70%);
    }
    .hero-eyebrow {
        display: inline-block; font-size: .78rem; font-weight: 700; letter-spacing: .14em;
        text-transform: uppercase; color: #B9E4BC; margin-bottom: .55rem;
    }
    .hero-title { font-size: 2.55rem; font-weight: 800; line-height: 1.12; margin: 0; color: #fff; }
    .hero-subtitle { font-size: 1.05rem; color: #DCEFDC; margin: .7rem 0 0; max-width: 640px; line-height: 1.55; }
    .hero-stats { display: flex; flex-wrap: wrap; gap: .7rem; margin-top: 1.5rem; position: relative; z-index: 1; }
    .hero-stat {
        background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22);
        border-radius: 14px; padding: .65rem 1rem; min-width: 128px; backdrop-filter: blur(4px);
    }
    .hero-stat b { display: block; font-size: 1.25rem; line-height: 1.1; }
    .hero-stat span { font-size: .78rem; color: #CDE8CE; }

    /* ---------- Feature cards ---------- */
    .feature-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 1.2rem 0 .4rem; }
    .feature-card {
        background: #fff; border: 1px solid #E2EEE1; border-radius: 18px; padding: 1.25rem 1.3rem;
        box-shadow: 0 4px 16px rgba(27,94,32,.06); animation: fadeUp .6s ease-out;
        transition: transform .2s ease, box-shadow .2s ease;
    }
    .feature-card:hover { transform: translateY(-4px); box-shadow: 0 12px 26px rgba(27,94,32,.13); }
    .feature-icon {
        width: 46px; height: 46px; border-radius: 13px; display: flex; align-items: center;
        justify-content: center; font-size: 1.4rem; background: #E8F5E9; margin-bottom: .8rem;
    }
    .feature-card h4 { margin: 0 0 .35rem; font-size: 1.05rem; font-weight: 700; color: #17351D; }
    .feature-card p { margin: 0; font-size: .92rem; line-height: 1.55; color: #5B6B5D; }

    /* ---------- Tabs as pills ---------- */
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        gap: .5rem; background: #E7F1E6; padding: .4rem; border-radius: 999px; margin: 1.1rem 0 .6rem;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        border-radius: 999px; padding: .55rem 1.15rem; font-weight: 700; color: #3C5A40;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background: #1B5E20; color: #fff !important; box-shadow: 0 6px 14px rgba(27,94,32,.3);
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] div[data-baseweb="tab-border"] { display: none; }

    /* ---------- Cards & empty state ---------- */
    .result-card, .panel-card {
        background: #fff; border: 1px solid #E2EEE1; border-radius: 18px;
        padding: 1.25rem 1.4rem; box-shadow: 0 4px 16px rgba(27,94,32,.06);
        margin-bottom: 1rem; animation: fadeUp .45s ease-out;
    }
    .empty-state {
        border: 2px dashed #BFD8BF; border-radius: 18px; background: #FBFEFB;
        padding: 2.2rem 1.6rem; text-align: center; color: #5B6B5D;
    }
    .empty-state .big { font-size: 2.6rem; }
    .empty-state h4 { color: #17351D; margin: .6rem 0 .3rem; }
    .steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1rem; }
    .step { background: #fff; border: 1px solid #E2EEE1; border-radius: 16px; padding: 1.1rem 1.2rem; }
    .step b { color: #1B5E20; }
    .step p { margin: .35rem 0 0; font-size: .9rem; color: #5B6B5D; line-height: 1.5; }
    .crop-chips { margin-top: 1rem; text-align: center; color: #3C5A40; font-weight: 600; font-size: .92rem; }

    /* ---------- Inputs & buttons ---------- */
    div[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed #9CC79E; border-radius: 18px; background: #FBFEFB; padding: 1.4rem;
    }
    div[data-testid="stFileUploaderDropzone"]:hover { border-color: #1B5E20; background: #F1F8F1; }
    .stButton button, .stDownloadButton button {
        border-radius: 999px; font-weight: 700; padding: .55rem 1.3rem;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        transform: translateY(-1px); box-shadow: 0 8px 18px rgba(27,94,32,.2);
    }
    div[data-testid="stMetric"] {
        background: #F6FAF6; border: 1px solid #E2EEE1; border-radius: 14px; padding: .8rem 1rem;
    }
    div[data-testid="stMetricValue"] { color: #1B5E20; font-weight: 800; font-size: 1.35rem;
        white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.15; }
    div[data-testid="stMetricLabel"] p { white-space: normal; overflow: visible;
        text-overflow: clip; font-size: .82rem; line-height: 1.25; }
    .stDownloadButton button { width: 100%; white-space: normal; height: auto; min-height: 48px; }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label { font-size: .95rem; }
    div[data-testid="stChatMessage"] { border-radius: 16px; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] { background: #0F2E17; }
    section[data-testid="stSidebar"] * { color: #E6F2E6; }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        background: rgba(255,255,255,.07); border-color: rgba(255,255,255,.14);
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] { color: #A5D6A7; }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {
        background: rgba(102,187,106,.20); border: 1px solid rgba(165,214,167,.55); border-radius: 12px;
    }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] * { color: #EAF7EA !important; }
    section[data-testid="stSidebar"] .stButton button {
        background: rgba(255,255,255,.12); color: #FFFFFF; border: 1px solid rgba(255,255,255,.4);
    }
    section[data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,.22); }
    section[data-testid="stSidebar"] .stDownloadButton button,
    section[data-testid="stSidebar"] .stLinkButton a {
        background: #FFFFFF !important; color: #14532D !important;
        border: 2px solid #66BB6A !important; font-weight: 800 !important;
        opacity: 1 !important; min-height: 48px;
    }
    section[data-testid="stSidebar"] .stDownloadButton button *,
    section[data-testid="stSidebar"] .stLinkButton a * { color: #14532D !important; opacity: 1 !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
        background: #E8F5E9 !important; color: #14532D !important;
        border: 2px solid #66BB6A !important; font-weight: 800 !important; opacity: 1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button * { color: #14532D !important; }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] span { color: #374151 !important; opacity: 1 !important; }

    .breakdown-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin: .4rem 0 1rem; }
    .breakdown-card { background: #F6FAF6; border: 1px solid #E2EEE1; border-radius: 14px; padding: .85rem 1rem; min-width: 0; }
    .breakdown-card .label { font-size: .82rem; color: #5B6B5D; line-height: 1.3; overflow-wrap: break-word; }
    .breakdown-card .value { font-size: 1.15rem; white-space: nowrap; font-weight: 800; color: #1B5E20; line-height: 1.2; overflow-wrap: break-word; }
    .breakdown-bar { height: 8px; border-radius: 999px; background: #E2EEE1; margin-top: .55rem; overflow: hidden; }
    .breakdown-bar div { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #66BB6A, #1B5E20); }
    .breakdown-pct { font-size: .8rem; color: #5B6B5D; margin-top: .3rem; }
    @media (max-width: 640px) { .breakdown-grid { grid-template-columns: 1fr; } }
    .st-key-install_btn button {
        background: linear-gradient(120deg,#2E7D32,#66BB6A) !important;
        color: #fff !important; border: none !important; border-radius: 14px !important;
        font-weight: 800 !important; padding: .8rem 1rem !important;
        box-shadow: 0 10px 24px rgba(46,125,50,.45);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .st-key-install_btn button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(46,125,50,.55);
        color: #fff !important;
    }
    [data-testid="stSidebar"] [data-testid="stLinkButton"] a {
        color: #1B5E20 !important; font-weight: 800 !important;
        background: #E8F5E9 !important; border-radius: 12px !important;
    }
    .install-steps {
        margin-top: .6rem; padding: 14px 16px; border-radius: 14px;
        background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.18);
        color: #E8F5E9; font-size: .92rem; line-height: 1.7;
    }
    .footer-note { text-align: center; color: #8AA08D; font-size: .82rem; margin-top: 2.4rem; }

    /* ---------- 3D & motion layer ---------- */
    .hero { transform-style: preserve-3d; }
    .hero::before {
        content: ""; position: absolute; inset: 0;
        background: linear-gradient(115deg, transparent 30%, rgba(255,255,255,.14) 48%, transparent 62%);
        background-size: 250% 100%; animation: heroShine 5.5s ease-in-out infinite; pointer-events: none;
    }
    @keyframes heroShine { 0% { background-position: 120% 0; } 55%, 100% { background-position: -120% 0; } }
    .leaf-float {
        position: absolute; font-size: 1.5rem; opacity: .5; pointer-events: none;
        animation: floatLeaf 7s ease-in-out infinite;
    }
    @keyframes floatLeaf {
        0%, 100% { transform: translateY(0) rotate(-8deg); }
        50% { transform: translateY(-22px) rotate(14deg); }
    }
    .hero-stat { transition: transform .25s ease, background .25s ease; }
    .hero-stat:hover { transform: translateY(-4px) scale(1.04); background: rgba(255,255,255,.22); }

    .feature-grid { perspective: 1100px; }
    .feature-card { transform-style: preserve-3d; will-change: transform; position: relative; overflow: hidden; }
    .feature-card::after {
        content: ""; position: absolute; inset: 0;
        background: linear-gradient(115deg, transparent 35%, rgba(46,125,50,.10) 50%, transparent 65%);
        transform: translateX(-120%); transition: transform .7s ease; pointer-events: none;
    }
    .feature-card:hover {
        transform: translateY(-8px) rotateX(6deg) rotateY(-6deg);
        box-shadow: 0 24px 44px rgba(27,94,32,.20);
    }
    .feature-card:hover::after { transform: translateX(120%); }
    .feature-icon { transform: translateZ(34px); box-shadow: 0 10px 20px rgba(46,125,50,.25); }
    .feature-card h4, .feature-card p { transform: translateZ(22px); }

    .steps { perspective: 1000px; }
    .step { transition: transform .25s ease, box-shadow .25s ease; transform-style: preserve-3d; }
    .step:hover { transform: translateY(-6px) rotateX(5deg); box-shadow: 0 18px 34px rgba(27,94,32,.16); }

    .result-card { animation: resultIn .65s cubic-bezier(.2,.9,.25,1.2) both; }
    @keyframes resultIn {
        from { opacity: 0; transform: translateY(26px) scale(.97); }
        to { opacity: 1; transform: none; }
    }
    div[data-testid="stProgress"] > div > div > div {
        background: linear-gradient(90deg, #43A047, #9CCC65, #43A047);
        background-size: 200% 100%; animation: barFlow 1.6s linear infinite;
    }
    @keyframes barFlow { from { background-position: 0 0; } to { background-position: 200% 0; } }
    div[data-testid="stMetric"] { transition: transform .2s ease, box-shadow .2s ease; }
    div[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 12px 24px rgba(27,94,32,.14); }
    .stButton button:active, .stDownloadButton button:active { transform: scale(.96); }


    /* ---------- Responsive: tablet & mobile ---------- */
    html, body { overflow-x: hidden; }
    img { max-width: 100%; height: auto; }
    .hero-title { font-size: clamp(1.8rem, 5.2vw, 2.55rem); }
    .hero-subtitle { font-size: clamp(.95rem, 2.6vw, 1.05rem); }
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        overflow-x: auto; scrollbar-width: none; -webkit-overflow-scrolling: touch;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
    div[data-testid="stTabs"] button[data-baseweb="tab"] { white-space: nowrap; min-height: 48px; }
    .stButton button, .stDownloadButton button { min-height: 48px; width: auto; }
    input, textarea, select { font-size: 16px !important; }  /* prevents iOS auto-zoom */

    @media (max-width: 1024px) {
        .feature-grid { grid-template-columns: repeat(2, 1fr); }
        .feature-card:last-child { grid-column: span 2; }
        .block-container { padding-left: 1.2rem; padding-right: 1.2rem; }
    }
    @media (max-width: 760px) {
        .block-container { padding: .8rem .9rem 2rem; }
        .hero { padding: 1.6rem 1.25rem 1.3rem; border-radius: 18px; }
        .hero-stats { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; }
        .hero-stat { min-width: 0; }
        .feature-grid, .steps { grid-template-columns: 1fr; }
        .feature-card:last-child { grid-column: auto; }
        .feature-card:hover, .step:hover { transform: none; }  /* no tilt on touch */
        .result-card, .panel-card { padding: 1.05rem 1.1rem; border-radius: 16px; }
        .stButton button, .stDownloadButton button { width: 100%; }
        div[data-testid="stMetric"] { padding: .65rem .8rem; }
        div[data-testid="stMetricValue"] { font-size: 1.05rem; }
        .empty-state { padding: 1.6rem 1rem; }
        .leaf-float { display: none; }
    }
    @media (max-width: 420px) {
        .hero-stats { grid-template-columns: 1fr 1fr; }
        .hero-stat b { font-size: 1.05rem; }
        .bubble, .crop-chips { font-size: .85rem; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
    }

    @media (max-width: 760px) {
        .hero { padding: 1.7rem 1.4rem 1.4rem; border-radius: 18px; }
        .hero-title { font-size: 1.85rem; }
        .feature-grid, .steps { grid-template-columns: 1fr; }
        .hero-stat { min-width: 44%; }
    }

    /* ---------- Smooth motion polish ---------- */
    html { scroll-behavior: smooth; }
    .hero, .feature-card, .step, .result-card, .hero-stat,
    div[data-testid="stMetric"], .stButton button, .stDownloadButton button {
        -webkit-backface-visibility: hidden; backface-visibility: hidden;
        transform: translateZ(0);
        transition: transform .45s cubic-bezier(.22,1,.36,1),
                    box-shadow .45s cubic-bezier(.22,1,.36,1),
                    background .35s ease, border-color .35s ease;
    }
    .feature-card { animation: fadeUp .8s cubic-bezier(.22,1,.36,1) both; }
    .feature-card:nth-child(2) { animation-delay: .12s; }
    .feature-card:nth-child(3) { animation-delay: .24s; }
    .hero-stat { animation: fadeUp .8s cubic-bezier(.22,1,.36,1) both; }
    .hero-stat:nth-child(2) { animation-delay: .1s; }
    .hero-stat:nth-child(3) { animation-delay: .2s; }
    .hero-stat:nth-child(4) { animation-delay: .3s; }
    .step { animation: fadeUp .8s cubic-bezier(.22,1,.36,1) both; }
    .step:nth-child(2) { animation-delay: .12s; }
    .step:nth-child(3) { animation-delay: .24s; }
    div[data-testid="stTabs"] div[data-baseweb="tab-panel"] {
        animation: tabIn .55s cubic-bezier(.22,1,.36,1) both;
    }
    @keyframes tabIn { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        transition: background .35s ease, color .35s ease, transform .35s cubic-bezier(.22,1,.36,1);
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover { transform: translateY(-2px); }
    .stButton button, .stDownloadButton button {
        transition: transform .3s cubic-bezier(.34,1.56,.64,1), box-shadow .3s ease, background .3s ease;
    }
    input, textarea { transition: border-color .3s ease, box-shadow .3s ease !important; }
    input:focus, textarea:focus { box-shadow: 0 0 0 3px rgba(67,160,71,.25) !important; }
    div[data-testid="stImage"] img {
        border-radius: 16px; transition: transform .6s cubic-bezier(.22,1,.36,1), box-shadow .6s ease;
    }
    div[data-testid="stImage"] img:hover { transform: scale(1.02); box-shadow: 0 18px 36px rgba(27,94,32,.22); }
    .leaf-float { animation-timing-function: cubic-bezier(.45,0,.55,1); }
    div[data-testid="stChatMessage"] { animation: fadeUp .5s cubic-bezier(.22,1,.36,1) both; }

    /* ---------- Result screen ---------- */
    .result-banner {
        border-radius: 20px; padding: 1.5rem 1.6rem; color: #fff; margin-bottom: 1rem;
        display: flex; align-items: center; gap: 1rem; flex-wrap: nowrap;
        box-shadow: 0 18px 38px rgba(27,94,32,.25);
        animation: resultIn .7s cubic-bezier(.22,1,.36,1) both;
    }
    .result-banner.healthy { background: linear-gradient(120deg,#1B5E20,#43A047); }
    .result-banner.moderate { background: linear-gradient(120deg,#E65100,#FB8C00); box-shadow: 0 18px 38px rgba(230,81,0,.28); }
    .result-banner.high { background: linear-gradient(120deg,#B71C1C,#E53935); box-shadow: 0 18px 38px rgba(183,28,28,.30); }
    .result-banner .crop-chip {
        display: inline-block; background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.35);
        padding: 3px 12px; border-radius: 999px; font-size: .8rem; font-weight: 700; margin-bottom: .5rem;
    }
    .result-banner h3 { margin: 0; font-size: clamp(1.35rem, 4vw, 1.9rem); font-weight: 800; color: #fff; line-height: 1.2; }
    .result-banner .sev { margin-top: .45rem; font-weight: 700; opacity: .95; }
    .conf-ring {
        margin-left: auto; width: 88px; height: 88px; border-radius: 50%; flex: 0 0 auto;
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        background: conic-gradient(#fff var(--pct), rgba(255,255,255,.28) 0);
        position: relative; animation: ringIn .9s cubic-bezier(.22,1,.36,1) both;
    }
    .conf-ring::before { content: ""; position: absolute; inset: 9px; border-radius: 50%;
                         background: rgba(0,0,0,.22); }
    .conf-ring b, .conf-ring span { position: relative; z-index: 1; }
    .conf-ring b { font-size: 1.35rem; line-height: 1; }
    .conf-ring span { font-size: .68rem; opacity: .9; }
    @keyframes ringIn { from { transform: scale(.7) rotate(-40deg); opacity: 0; } to { transform: none; opacity: 1; } }
    .top3-row { display: grid; grid-template-columns: 1fr auto; gap: .4rem .8rem; align-items: center;
                padding: .55rem 0; border-bottom: 1px solid #EDF4ED; }
    .top3-row:last-child { border-bottom: 0; }
    .top3-bar { grid-column: 1 / -1; height: 9px; border-radius: 99px; background: #E7F1E6; overflow: hidden; }
    .top3-bar > div { height: 100%; border-radius: 99px;
                      background: linear-gradient(90deg,#2E7D32,#9CCC65);
                      animation: barGrow 1s cubic-bezier(.22,1,.36,1) both; }
    @keyframes barGrow { from { width: 0 !important; } }
    .checklist { list-style: none; padding: 0; margin: .4rem 0 0; }
    .checklist li {
        background: #F6FAF6; border: 1px solid #E2EEE1; border-radius: 13px;
        padding: .8rem 1rem .8rem 2.6rem; margin-bottom: .55rem; position: relative;
        line-height: 1.55; animation: fadeUp .6s cubic-bezier(.22,1,.36,1) both;
    }
    .checklist li::before {
        content: "✓"; position: absolute; left: .85rem; top: .72rem;
        width: 22px; height: 22px; border-radius: 50%; background: #2E7D32; color: #fff;
        display: flex; align-items: center; justify-content: center; font-size: .8rem; font-weight: 800;
    }
    @media (max-width: 560px) {
        .result-banner { flex-direction: column; align-items: flex-start; }
        .conf-ring { margin-left: 0; }
    }
    </style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
    <span class="leaf-float" style="right:12%; top:18%;">🍃</span>
    <span class="leaf-float" style="right:26%; top:58%; animation-delay:1.4s; font-size:1.1rem;">🌿</span>
    <span class="leaf-float" style="right:6%; top:64%; animation-delay:2.6s; font-size:1.25rem;">🍀</span>
    <span class="hero-eyebrow">🌱 AgriSmart AI</span>
    <p class="hero-title">{tr("Smart farming, made simple")}</p>
    <p class="hero-subtitle">{tr("Diagnose leaf disease, plan soil nutrition, and check spray weather — in English or Urdu.")}</p>
    <div class="hero-stats">
        <div class="hero-stat"><b>44</b><span>{tr("Disease classes")}</span></div>
        <div class="hero-stat"><b>8</b><span>{tr("Crops supported")}</span></div>
        <div class="hero-stat"><b>EN / اردو</b><span>{tr("Languages")}</span></div>
        <div class="hero-stat"><b>PDF + 🔊</b><span>{tr("PDF + audio reports")}</span></div>
    </div>
</div>
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon">🍃</div>
        <h4>{tr("Leaf diagnosis")}</h4>
        <p>{tr("Upload a leaf photo and get the disease, confidence, severity and treatment plan in seconds.")}</p>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🧪</div>
        <h4>{tr("Soil & fertilizer")}</h4>
        <p>{tr("Turn soil test values into a nutrient advisory and exact Urea, DAP and Potash quantities.")}</p>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🌤️</div>
        <h4>{tr("Weather & spray window")}</h4>
        <p>{tr("Live weather, spray safety index, and what to sow in the current season.")}</p>
    </div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL (cached so it loads only once)
# =========================================================
# ==============================================================================
# LOAD MODEL (cached so it loads only once)
# ==============================================================================

disease_model, class_indices = load_disease_model()

# =========================================================
# TREATMENT DATABASE — matches EXACTLY the 19 trained classes
# =========================================================

















# =========================================================
# 3D AGRI AGENT (animated robot that "works" then reports)
# =========================================================


# =========================================================
# SESSION STATE — keeps a history of diagnoses in this session
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🌱 AgriSmart AI")
    st.caption(tr("Built for farmers in Pakistan & beyond"))
    st.markdown("---")
    st.header(tr("📊 Session Summary"))
    st.metric(tr("Diagnoses Run"), len(st.session_state.history))
    if disease_model is not None:
        num_classes = len(class_indices) if class_indices else "19"
        st.markdown(
            f'<div style="background:rgba(102,187,106,.22);border:1px solid rgba(165,214,167,.6);'
            f'border-radius:12px;padding:.65rem .9rem;color:#EAF7EA;font-weight:700;">'
            f'✅ {tr("Model loaded")} 🎯 ({num_classes} {tr("classes")})</div>',
            unsafe_allow_html=True,
        )
    else:
        st.error(tr("Model failed to load"))

    st.markdown("---")
    st.subheader(tr("🕘 Recent History"))
    if st.session_state.history:
        for entry in reversed(st.session_state.history[-5:]):
            history_name = display_disease_name(entry.get("raw_class", ""), entry["disease"])
            st.caption(f"{entry['time']} — {history_name} ({entry['confidence']:.1f}%)")
    else:
        st.caption(tr("No diagnoses yet this session."))

    st.markdown("---")
    if st.session_state.history:
        st.download_button(
            tr("💾 Save history (JSON)"),
            json.dumps(st.session_state.history, ensure_ascii=False, indent=2),
            file_name="agrismart-history.json",
            mime="application/json",
            use_container_width=True,
        )
    history_file = st.file_uploader(tr("📂 Restore saved history"), type=["json"], key="history_restore")
    if history_file is not None and st.session_state.get("restored_history") != history_file.name:
        try:
            restored = json.loads(history_file.getvalue().decode("utf-8"))
            if isinstance(restored, list):
                st.session_state.history = restored
                st.session_state.restored_history = history_file.name
                st.rerun()
        except (ValueError, UnicodeDecodeError):
            st.error(tr("That file is not a valid AgriSmart history file."))
    if st.session_state.history:
        from collections import Counter

        common = Counter(entry["disease"] for entry in st.session_state.history).most_common(3)
        st.caption(tr("Most common this session:"))
        for disease_name, count in common:
            st.caption(f"• {disease_name} × {count}")

    if st.button(tr("📱 Install AgriSmart App"), key="install_btn", use_container_width=True):
        st.session_state.show_install_steps = not st.session_state.get("show_install_steps", False)
    if st.session_state.get("show_install_steps"):
        st.markdown(
            "<div class='install-steps'>"
            f"<b>{tr('Install on your phone:')}</b><br>"
            f"{tr('Android: Chrome menu ⋮ → Install app / Add to Home screen')}<br>"
            f"{tr('iPhone: Share button → Add to Home Screen')}<br>"
            f"{tr('Computer: address-bar install icon, or Chrome menu ⋮ → Install page as app')}"
            "</div>",
            unsafe_allow_html=True,
        )
        st.link_button(
            tr("📱 Open install page"),
            "https://amna-aziz.github.io/Smart-Agriculture-App/",
            use_container_width=True,
        )
    if st.button(tr("🗑️ Clear History")):
        st.session_state.history = []
        st.rerun()

# =========================================================
# NAVIGATION TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    tr("🍃 Leaf Disease Diagnosis"),
    tr("🧪 Soil Advisory"),
    tr("🌤️ Weather Engine"),
    tr("📚 Disease Library"),
    tr("💰 Mandi Prices & Alerts")
])

# ---------------------------------------------------------
# TAB 1: LEAF DISEASE DIAGNOSIS
# ---------------------------------------------------------
with tab1:
    st.subheader(tr("Plant Leaf Pathogen Identification"))
    st.caption(tr("Upload a leaf image to run AI-powered disease classification and get an actionable treatment plan."))

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        crop_options = ["Auto-detect", "Apple", "Corn", "Grape", "Potato", "Tomato", "Wheat", "Rice", "Cotton"]
        selected_crop = st.selectbox(
            tr("Select your crop (recommended)"),
            crop_options,
            format_func=lambda option: tr(option),
            key="selected_crop",
            help=tr("Choosing the crop stops the model from confusing one crop with another."),
        )
        with st.expander(tr("📸 How to take a good leaf photo")):
            st.markdown(tr(
                "- One leaf, close-up, filling most of the frame\n"
                "- Daylight, no harsh shadow or flash glare\n"
                "- Plain background if possible (soil, hand or paper)\n"
                "- Include both healthy and damaged parts of the leaf\n"
                "- Avoid blurry or very dark photos"
            ))
        uploaded_file = st.file_uploader(tr("Upload Leaf Image"), type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            img = Image.open(uploaded_file)
            if max(img.size) > 1600:
                img.thumbnail((1600, 1600))
            st.image(img, caption=tr("Uploaded Leaf Image"), use_container_width=True)
            quality = image_quality(np.asarray(img.convert("L").resize((160, 160))))
            if quality["blurry"]:
                st.warning(tr("⚠️ This photo looks blurry. A sharper close-up will give a more reliable result."))
            if quality["too_dark"]:
                st.warning(tr("⚠️ This photo is quite dark. Try again in daylight for a better result."))
            elif quality["too_bright"]:
                st.warning(tr("⚠️ This photo is very bright. Avoid direct glare on the leaf."))
            if st.checkbox(tr("🔍 Show Disease Severity Overlay"), key="show_disease_severity_overlay"):
                overlay_image, spots_highlighted = create_disease_severity_overlay(img)
                st.image(
                    overlay_image,
                    caption=tr("Estimated Disease Severity Overlay"),
                    use_container_width=True
                )
                st.caption(tr(
                    "Red overlay marks likely discolored spots; it is a visual estimate, not confirmed disease segmentation."
                ))
                if not spots_highlighted:
                    st.info(tr("No obvious discolored spots were highlighted; this does not rule out disease."))

    with col2:
        if uploaded_file is not None:
            if selected_crop in ("Wheat", "Rice", "Cotton"):
                agent_slot = st.empty()
                with agent_slot.container():
                    render_agent("scanning", height=330, tr=tr)
                with st.spinner(tr("Analyzing leaf image...")):
                    specialized = specialized_prediction(selected_crop, img)
                with agent_slot.container():
                    render_agent("done", height=300, tr=tr)
                if not specialized:
                    st.error(tr("The wheat/rice model could not be loaded. Check your internet and try again."))
                else:
                    spec_name, spec_prob = specialized[0]
                    spec_confidence = min(spec_prob * 100, 99.9)
                    spec_healthy = "healthy" in spec_name.lower()
                    st.markdown(f"""
                    <div class="result-banner {'healthy' if spec_healthy else 'moderate'}">
                        <div>
                            <span class="crop-chip">🌿 {tr("Crop")}: {tr(selected_crop)}</span>
                            <h3>{spec_name}</h3>
                            <div class="sev">{tr("Specialized model")}</div>
                        </div>
                        <div class="conf-ring" style="--pct:{spec_confidence:.1f}%">
                            <b>{spec_confidence:.1f}%</b><span>{tr("Confidence")}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    spec_rows = ""
                    for rank, (label, prob) in enumerate(specialized[:3], start=1):
                        if prob * 100 < 0.1:
                            continue
                        spec_rows += (
                            f'<div class="top3-row"><span>{"🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"} {label}</span>'
                            f'<b>{prob * 100:.1f}%</b>'
                            f'<div class="top3-bar"><div style="width:{prob * 100:.1f}%"></div></div></div>'
                        )
                    st.markdown(f"**{tr('Top predictions')}**")
                    st.markdown(spec_rows, unsafe_allow_html=True)
                    st.markdown(f"**{tr('What to do now')}**")
                    st.info(SPECIALIZED_TREATMENT.get(spec_name, tr("Confirm with your local agriculture officer before spraying.")))
                    st.caption(tr("Wheat/rice diagnosis uses a specialized Hugging Face model running locally. Confirm with a local agriculture expert before spraying."))
                    spec_report = f"AgriSmart AI: {spec_name} ({spec_confidence:.1f}% confidence). {SPECIALIZED_TREATMENT.get(spec_name, '')}"
                    st.link_button(tr("💬 Share report on WhatsApp"), whatsapp_share_url(spec_report), use_container_width=True)
                    spec_key = f"{uploaded_file.name}:{uploaded_file.size}:{spec_name}"
                    if st.session_state.get("last_history_key") != spec_key:
                        st.session_state.last_history_key = spec_key
                        st.session_state.history.append({
                            "time": datetime.now(ZoneInfo("Asia/Karachi")).strftime("%d %b %H:%M"),
                            "disease": spec_name,
                            "raw_class": "",
                            "confidence": spec_confidence,
                        })
                        st.rerun()
            elif disease_model is None:
                st.error(tr("Model could not be loaded. Check that resnet_plant_disease_model.pkl is in the app folder."))
            else:
                agent_slot = st.empty()
                with agent_slot.container():
                    render_agent("scanning", height=330, tr=tr)
                with st.spinner(tr("Analyzing leaf image...")):
                    # --- Preprocessing MUST match training exactly ---
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    img_resized = img.resize((224, 224))
                    img_array = np.array(img_resized).astype("float32")
                    img_array = preprocess_input(img_array)          # same as training (NOT /255.0)
                    img_array = np.expand_dims(img_array, axis=0)

                    preds = disease_model.predict(img_array, verbose=0)
                    labels_map = {v: k for k, v in class_indices.items()}

                    # If the farmer told us the crop, only allow that crop's
                    # classes — a grape leaf can then never become "tomato".
                    if selected_crop != "Auto-detect":
                        crop_prefix = "Corn_(maize)" if selected_crop == "Corn" else selected_crop
                        allowed = [i for i, name in labels_map.items()
                                   if name.startswith(crop_prefix + "___")]
                        if allowed:
                            masked = np.zeros_like(preds[0])
                            masked[allowed] = preds[0][allowed]
                            total = masked.sum()
                            if total > 0:
                                preds = (masked / total)[None, :]

                    pred_idx = np.argmax(preds[0])
                    confidence = min(float(np.max(preds[0])) * 100, 99.9)
                    raw_class = labels_map.get(pred_idx, f"Class_{pred_idx}")
                    clean_name = raw_class.replace("___", " - ").replace("_", " ")
                    display_name = display_disease_name(raw_class, clean_name)
                    severity = get_severity(raw_class)

                with agent_slot.container():
                    render_agent("done", height=300, tr=tr)
                crop_name = raw_class.split("___")[0].replace("_", " ").replace("(maize)", "").strip()
                banner_class = ("healthy" if "healthy" in raw_class.lower()
                                else "high" if severity == "🔴 High Risk" else "moderate")
                st.markdown(f"""
                <div class="result-banner {banner_class}">
                    <div>
                        <span class="crop-chip">🌿 {tr("Crop")}: {crop_name}</span>
                        <h3>{display_name}</h3>
                        <div class="sev">{tr(severity)}</div>
                    </div>
                    <div class="conf-ring" style="--pct:{confidence:.1f}%">
                        <b>{confidence:.1f}%</b><span>{tr("Confidence")}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                top_idx = [i for i in np.argsort(preds[0])[::-1][:3]
                           if float(preds[0][i]) * 100 >= 0.1] or [int(np.argmax(preds[0]))]
                top_rows = ""
                for rank, idx in enumerate(top_idx, start=1):
                    t_raw = labels_map.get(int(idx), f"Class_{idx}")
                    t_name = display_disease_name(t_raw, t_raw.replace("___", " - ").replace("_", " "))
                    t_pct = float(preds[0][idx]) * 100
                    top_rows += (
                        f'<div class="top3-row"><span>{"🥇" if rank == 1 else "🥈" if rank == 2 else "🥉"} {t_name}</span>'
                        f'<b>{t_pct:.1f}%</b>'
                        f'<div class="top3-bar"><div style="width:{t_pct:.1f}%"></div></div></div>'
                    )
                st.markdown(
                    f'<div class="result-card"><h4 style="margin-top:0;">📊 {tr("Top predictions")}</h4>{top_rows}</div>',
                    unsafe_allow_html=True,
                )
                if confidence < 60.0:
                    st.warning(tr(
                        "Low Confidence Detection: The uploaded leaf image may belong to an unsupported crop or symptoms are unclear. Please upload a clear, close-up photo of an affected leaf."
                    ))

                # ---- Hugging Face second opinion (38-class MobileNetV2) ----
                st.markdown("---")
                st.markdown(tr("#### 🤖 Ensemble Intelligence (Two-Model Cross-Check)"))
                agreement = None
                try:
                    with st.spinner(tr("Asking the second-opinion model...")):
                        hf_top3 = second_opinion_prediction(img)
                    hf_label, hf_score = hf_top3[0]

                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.info(f"**{tr('Primary ResNet50')} (19 {tr('classes')}):**\n\n{display_name} ({confidence:.1f}%)")
                    with col_b:
                        st.success(f"**{tr('Hugging Face API')} (38 {tr('classes')}):**\n\n{hf_label} ({hf_score:.1f}%)")

                    agreement = model_agreement(raw_class, hf_label)
                    if agreement == "same":
                        st.success(tr("✅ **High Consensus:** Both models predict the same condition."))
                    elif agreement == "same_crop":
                        st.info(tr("Both models identify the same crop, but their disease predictions differ. Verify symptoms manually."))
                    else:
                        st.warning(tr("⚠️ **Secondary Disagreement:** The models predict different crops or conditions. Verify symptoms manually."))

                    st.caption(
                        tr("Second-opinion top 3") + ": "
                        + " · ".join(f"{label} ({score:.1f}%)" for label, score in hf_top3)
                    )
                    st.caption(tr("Second opinion: MobileNetV2 plant-disease model from Hugging Face (38 classes, 14 crops), running locally."))
                except Exception:
                    st.caption(tr("Second-opinion model could not be loaded right now. The primary ResNet50 prediction remains active."))


                severity_breakdown = {
                    "✅ Healthy": (0, "Low", 10, "Routine", 10),
                    "🟠 Moderate Risk": (35, "Moderate", 50, "Prompt", 60),
                    "🔴 High Risk": (70, "High", 90, "Immediate", 100),
                }
                affected_area, spread_label, spread_score, urgency_label, urgency_score = severity_breakdown[severity]

                st.markdown(f"#### {tr('Visual Breakdown')}")
                st.caption(tr("Severity-based estimate"))
                st.markdown(f"""
                <div class="breakdown-grid">
                    <div class="breakdown-card">
                        <div class="label">{tr("Estimated Affected Area (%)")}</div>
                        <div class="value">~{affected_area}%</div>
                        <div class="breakdown-bar"><div style="width:{affected_area}%"></div></div>
                        <div class="breakdown-pct">{affected_area}%</div>
                    </div>
                    <div class="breakdown-card">
                        <div class="label">{tr("Spread Risk Level")}</div>
                        <div class="value">{tr(spread_label)}</div>
                        <div class="breakdown-bar"><div style="width:{spread_score}%"></div></div>
                        <div class="breakdown-pct">{spread_score}%</div>
                    </div>
                    <div class="breakdown-card">
                        <div class="label">{tr("Urgency of Treatment")}</div>
                        <div class="value">{tr(urgency_label)}</div>
                        <div class="breakdown-bar"><div style="width:{urgency_score}%"></div></div>
                        <div class="breakdown-pct">{urgency_score}%</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"#### {tr('📋 Recommended Action Plan')}")
                if agreement == "different":
                    st.warning(tr(
                        "⚠️ The two models disagree, so treat this plan as provisional. "
                        "Confirm the crop above and check symptoms before spraying."
                    ))
                if ui_language == "اردو":
                    treatment = URDU_TREATMENT_DB.get(
                        raw_class, URDU_ASSISTANT_RESPONSES["disease"]
                    )
                else:
                    treatment = treatment_db.get(
                        raw_class,
                        "Monitor the crop closely and consult a local agricultural extension officer for targeted treatment guidance."
                    )
                steps = [step.strip() for step in treatment.replace("۔", ".").split(".") if step.strip()]
                checklist = "".join(f"<li>{step}.</li>" for step in steps)
                st.markdown(
                    f'<p style="font-weight:700;color:#1B5E20;margin-bottom:.2rem;">{tr("What to do now")}</p>'
                    f'<ul class="checklist">{checklist}</ul>'
                    f'<p style="color:#8AA08D;font-size:.85rem;margin-top:.7rem;">⚠️ {tr("This is an AI estimate. Confirm with a local agriculture expert before spraying.")}</p>',
                    unsafe_allow_html=True,
                )
                audio_key = f"{raw_class}|{confidence:.4f}|{treatment}"
                if st.button(tr("🔊 Generate audio report"), key="generate_diagnosis_audio"):
                    audio_text = (
                        f"Diagnosis: {clean_name}. Confidence: {confidence:.1f} percent. "
                        f"Severity: {get_severity(raw_class)}. Recommended action plan: {treatment}"
                    )
                    try:
                        audio_buffer = BytesIO()
                        with st.spinner(tr("Generating audio report...")):
                            gTTS(text=audio_text, lang="en").write_to_fp(audio_buffer)
                        st.session_state.diagnosis_audio = {
                            "key": audio_key,
                            "data": audio_buffer.getvalue(),
                        }
                    except Exception as exc:
                        st.error(f"{tr('Could not generate audio. Check your internet connection and try again.')} ({exc})")

                saved_audio = st.session_state.get("diagnosis_audio", {})
                if saved_audio.get("key") == audio_key and saved_audio.get("data"):
                    st.audio(saved_audio["data"], format="audio/mpeg")
                # --- reaction animation (moved here, after raw_class exists) ---
                if "healthy" in raw_class.lower():
                    st.balloons()
                elif get_severity(raw_class) == "🔴 High Risk":
                    st.toast(tr("⚠️ High-risk disease detected — review treatment plan below"), icon="🔴")
                else:
                    st.toast(tr("✅ Diagnosis complete"), icon="🌱")

                          
                # Save to session history (once per uploaded file, not per rerun)
                history_key = f"{uploaded_file.name}:{uploaded_file.size}:{raw_class}"
                if st.session_state.get("last_history_key") != history_key:
                    st.session_state.last_history_key = history_key
                    st.session_state.history.append({
                        "time": datetime.now(ZoneInfo("Asia/Karachi")).strftime("%H:%M:%S"),
                        "disease": clean_name,
                        "raw_class": raw_class,
                        "confidence": confidence
                    })
                    st.rerun()

                # Downloadable report
                report_text = (
                    f"AgriSmart AI - Diagnosis Report\n"
                    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                    f"{tr('Detected Condition')}: {display_name}\n"
                    f"Confidence: {confidence:.2f}%\n"
                    f"{tr('Severity')}: {tr(get_severity(raw_class))}\n\n"
                    f"{tr('📋 Recommended Action Plan')}:\n{treatment}\n"
                )
                report_generated_at = datetime.now()
                report_pdf = build_diagnosis_pdf(
                    condition=clean_name,
                    confidence=confidence,
                    severity=severity,
                    treatment=treatment,
                    generated_at=report_generated_at,
                )
                if True:
                    st.download_button(
                        tr("⬇️️ Download Diagnosis Report (.txt)"),
                        data=report_text,
                        file_name=f"diagnosis_report_{report_generated_at.strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
                if True:
                    st.download_button(
                        tr("⬇️ Download PDF Diagnosis Report"),
                        data=report_pdf,
                        file_name=f"diagnosis_report_{report_generated_at.strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        key="download_diagnosis_report_pdf"
                    )
                with st.expander(tr("🧪 Spray quantity calculator")):
                    st.caption(tr("Enter the dose written on your product label. Always follow the label."))
                    dose = st.number_input(tr("Dose per litre of water (ml or g)"), min_value=0.0, value=2.0, step=0.5, key="spray_dose")
                    water_acre = st.number_input(tr("Water per acre (litres)"), min_value=0.0, value=100.0, step=10.0, key="spray_water")
                    spray_area = st.number_input(tr("Area to spray (acres)"), min_value=0.0, value=1.0, step=0.5, key="spray_area")
                    tank_size = st.number_input(tr("Sprayer tank size (litres)"), min_value=1.0, value=16.0, step=1.0, key="spray_tank")
                    mix = spray_mix(dose, water_acre, spray_area, tank_size)
                    st.success(
                        f"{tr('Total product needed')}: **{mix['total_product']:.0f} ml/g** · "
                        f"{tr('Total water')}: **{mix['total_water_litres']:.0f} L** · "
                        f"{tr('Per tank')}: **{mix['product_per_tank']:.0f} ml/g** · "
                        f"{tr('Tanks')}: **{mix['tanks']}**"
                    )
                st.link_button(
                    tr("💬 Share report on WhatsApp"),
                    whatsapp_share_url(report_text),
                    use_container_width=True,
                )
                st.markdown(f"**{tr('Was this diagnosis correct?')}**")
                feedback_key = f"feedback:{uploaded_file.name}:{raw_class}"
                if st.session_state.get(feedback_key):
                    st.success(tr("Thank you! Your feedback helps improve AgriSmart AI."))
                    if st.session_state[feedback_key] == "wrong":
                        from urllib.parse import quote as _quote

                        issue_url = (
                            "https://github.com/Amna-Aziz/Smart-Agriculture-App/issues/new?title="
                            + _quote(f"Wrong diagnosis: {clean_name}")
                            + "&body=" + _quote(
                                f"Model said: {clean_name} ({confidence:.1f}%). "
                                "Actual disease/crop was: (please write here)"
                            )
                        )
                        st.link_button(tr("📩 Report this wrong result"), issue_url, use_container_width=True)
                else:
                    fb_col1, fb_col2 = st.columns(2)
                    if fb_col1.button(tr("👍 Yes, correct"), key="feedback_yes", use_container_width=True):
                        save_feedback(clean_name, confidence, True)
                        st.session_state[feedback_key] = "correct"
                        st.rerun()
                    if fb_col2.button(tr("👎 No, wrong"), key="feedback_no", use_container_width=True):
                        save_feedback(clean_name, confidence, False)
                        st.session_state[feedback_key] = "wrong"
                        st.rerun()
        else:
            render_agent("idle", height=330, tr=tr)
            st.markdown(f"""
            <div class="empty-state">
                <div class="big">🍃</div>
                <h4>{tr("Your diagnosis will appear here")}</h4>
                <p>{tr("Upload a leaf image on the left to see diagnostic results here.")}</p>
            </div>
            """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown(f"#### {tr('How it works')}")
        st.markdown(f"""
        <div class="steps">
            <div class="step"><b>{tr("1 · Upload")}</b><p>{tr("Take a clear, close-up photo of the affected leaf.")}</p></div>
            <div class="step"><b>{tr("2 · AI diagnosis")}</b><p>{tr("The ResNet50 model identifies the disease and its severity.")}</p></div>
            <div class="step"><b>{tr("3 · Act")}</b><p>{tr("Follow the treatment plan, or download the PDF report.")}</p></div>
        </div>
        <p class="crop-chips">{tr("Supported crops")}: {tr("Apple · Corn · Grape · Potato · Tomato · Wheat · Rice")}</p>
        """, unsafe_allow_html=True)

    with st.expander(tr("📂 Batch diagnosis (multiple leaves)")):
        batch_files = st.file_uploader(
            tr("Upload several leaf images"), type=["jpg", "jpeg", "png"],
            accept_multiple_files=True, key="batch_upload",
        )
        if batch_files and disease_model is not None:
            for batch_file in batch_files[:10]:
                batch_img = Image.open(batch_file).convert("RGB")
                batch_array = preprocess_input(
                    np.array(batch_img.resize((224, 224))).astype("float32")
                )[None]
                batch_preds = disease_model.predict(batch_array, verbose=0)[0]
                batch_idx = int(np.argmax(batch_preds))
                batch_labels = {v: k for k, v in class_indices.items()}
                batch_raw = batch_labels.get(batch_idx, f"Class_{batch_idx}")
                batch_name = display_disease_name(
                    batch_raw, batch_raw.replace("___", " - ").replace("_", " ")
                )
                st.markdown(
                    f"- **{batch_file.name}** → {batch_name} "
                    f"({min(float(batch_preds[batch_idx]) * 100, 99.9):.1f}%)"
                )

    st.divider()
    st.subheader(tr("🤖 Agri Assistant"))
    st.caption(tr("Ask about crop diseases, spray practices, soil nutrients, or field conditions."))

    if "agri_chat_messages" not in st.session_state:
        st.session_state.agri_chat_messages = [{
            "role": "assistant",
            "content": tr("Hi! Tell me your crop and ask about symptoms, sprays, soil health, or weather."),
        }]

    for message in st.session_state.agri_chat_messages:
        with st.chat_message(message["role"]):
            content = tr(message["content"]) if message["role"] == "assistant" else message["content"]
            st.markdown(content)

    import streamlit.components.v1 as _components

    _components.html(
        """
        <button id="voiceBtn" style="width:100%;padding:12px;border:none;border-radius:14px;
          background:linear-gradient(120deg,#2E7D32,#66BB6A);color:#fff;font-weight:800;
          font-size:15px;cursor:pointer;box-shadow:0 10px 22px rgba(46,125,50,.35)">
          🎤 اردو میں بول کر پوچھیں (Ask by voice)
        </button>
        <script>
          document.getElementById('voiceBtn').addEventListener('click', () => {
            const SR = window.parent.SpeechRecognition || window.parent.webkitSpeechRecognition
                       || window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SR) { alert('Voice input is not supported in this browser. Please use Chrome.'); return; }
            const rec = new SR();
            rec.lang = 'ur-PK';
            rec.interimResults = false;
            rec.onresult = (event) => {
              const text = event.results[0][0].transcript;
              const input = window.parent.document.querySelector(
                '[data-testid="stChatInput"] textarea, [data-testid="stChatInputTextArea"]');
              if (input) {
                const setter = Object.getOwnPropertyDescriptor(
                  window.parent.HTMLTextAreaElement.prototype, 'value').set;
                setter.call(input, text);
                input.dispatchEvent(new window.parent.Event('input', { bubbles: true }));
                input.focus();
              } else {
                alert(text);
              }
            };
            rec.onerror = () => alert('Voice recognition failed. Please try again.');
            rec.start();
          });
        </script>
        """,
        height=58,
    )

    if question := st.chat_input(tr("Ask the Agri Assistant..."), key="agri_assistant_input"):
        st.session_state.agri_chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        answer = get_agri_assistant_response(question, ui_language)
        st.session_state.agri_chat_messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

# ---------------------------------------------------------
# TAB 2: SOIL ADVISORY
# ---------------------------------------------------------
with tab2:
    st.subheader(tr("Soil Chemistry & Dosing Strategy"))
    st.caption(tr("Enter your soil lab test values to receive a customized nutrient advisory."))

    c1, c2, c3, c4 = st.columns(4)
    n_val = c1.number_input(tr("Nitrogen (N) - mg/kg"), min_value=0, max_value=300, value=140)
    p_val = c2.number_input(tr("Phosphorus (P) - mg/kg"), min_value=0, max_value=300, value=45)
    k_val = c3.number_input(tr("Potassium (K) - mg/kg"), min_value=0, max_value=300, value=180)
    ph_val = c4.number_input(tr("Soil pH Level"), min_value=0.0, max_value=14.0, value=6.5, step=0.1)

    if st.button(tr("Compute Soil Nutrient Advisory"), type="primary"):
        st.markdown(tr("### 🧪 Soil Health Assessment"))

        advisories = [tr(item) for item in soil_advisories(n_val, p_val, k_val, ph_val)]

        if not advisories:
            st.success(tr("✅ Soil chemical composition is optimal for general crop cultivation."))
        else:
            for item in advisories:
                st.warning(item)

    st.divider()
    st.subheader(tr("NPK Fertilizer Requirement Calculator"))
    st.caption(
        tr("Enter crop-specific nutrient targets. Rates are kg/acre; soil-test values above are mg/kg and are not converted directly. ")
        + tr("Marlas are converted at 160 marlas per acre. Calculations assume Urea 46-0-0, DAP 18-46-0, MOP 0-0-60, and 50 kg per bag.")
    )

    area_col, unit_col = st.columns([2, 1])
    area_unit = unit_col.selectbox(
        tr("Field area unit"),
        ["Acres", "Marlas"],
        format_func=tr,
        key="fertilizer_area_unit"
    )
    field_area = area_col.number_input(
        f"{tr('Field area')} ({tr(area_unit)})",
        min_value=0.1,
        max_value=100000.0,
        value=1.0,
        step=0.1 if area_unit == "Acres" else 1.0,
        key=f"fertilizer_area_{area_unit.lower()}"
    )

    rate_col_n, rate_col_p, rate_col_k = st.columns(3)
    n_rate = rate_col_n.number_input(
        tr("Target Nitrogen (N) - kg/acre"),
        min_value=0.0,
        max_value=500.0,
        value=60.0,
        step=1.0,
        key="fertilizer_n_rate"
    )
    p_rate = rate_col_p.number_input(
        tr("Target Phosphate (P₂O₅) - kg/acre"),
        min_value=0.0,
        max_value=500.0,
        value=30.0,
        step=1.0,
        key="fertilizer_p_rate"
    )
    k_rate = rate_col_k.number_input(
        tr("Target Potash (K₂O) - kg/acre"),
        min_value=0.0,
        max_value=500.0,
        value=30.0,
        step=1.0,
        key="fertilizer_k_rate"
    )

    fertilizer = fertilizer_requirements(n_rate, p_rate, k_rate, field_area, area_unit)
    required_urea = fertilizer["urea_kg"]
    required_dap = fertilizer["dap_kg"]
    required_mop = fertilizer["mop_kg"]

    st.markdown(tr("#### Estimated Fertilizer Requirement"))
    fertilizer_columns = st.columns(3)
    fertilizer_results = [
        (tr("Urea"), required_urea),
        (tr("DAP"), required_dap),
        (tr("Potash (MOP)"), required_mop),
    ]
    for column, (fertilizer_name, quantity_kg) in zip(fertilizer_columns, fertilizer_results):
        full_bags = full_bags_needed(quantity_kg)
        bag_coverage = quantity_kg / (full_bags * 50) if full_bags else 0.0
        column.metric(
            fertilizer_name,
            f"{quantity_kg:.1f} kg",
            delta=f"{quantity_kg / 50:.2f} bags of 50 kg"
        )
        column.progress(
            bag_coverage,
            text=f"{full_bags} {tr('full bag' if full_bags == 1 else 'full bags')} {tr('to cover requirement')}"
        )

    st.caption(
        f"{tr('Calculated for')} {field_area:g} {tr(area_unit)}. "
        f"{tr('Urea is reduced by the nitrogen supplied through DAP. Confirm nutrient targets with local crop guidance.')}"
    )

# ---------------------------------------------------------
# TAB 3: WEATHER ENGINE
# ---------------------------------------------------------
with tab3:
    st.subheader(tr("Regional Weather Advisory"))
    st.caption(tr("Live weather data powered by OpenWeatherMap."))

    city = st.text_input(tr("Enter City / Region"), value="Sahiwal")

    if st.button(tr("Fetch Advisory")):
        api_key = st.secrets.get("OPENWEATHER_API_KEY", "")
        if not api_key:
            # Free Open-Meteo fallback: weather works without any API key.
            try:
                with st.spinner(f"{tr('Fetching live weather for')} {city}..."):
                    meteo = fetch_open_meteo(city)
            except requests.exceptions.RequestException:
                meteo = None
            if not meteo:
                st.error(f"{tr('Could not fetch weather for')} '{city}'.")
            else:
                temp, humidity = meteo["temp"], meteo["humidity"]
                rain_prob, wind_kmh = meteo["rain_mm"], meteo["wind_kmh"]
                st.markdown(f"#### 📍 {tr('Regional Report')}: **{meteo['place']}**")
                w1, w2, w3, w4 = st.columns(4)
                w1.metric(tr("Temperature"), f"{temp:.1f} °C")
                w2.metric(tr("Humidity"), f"{humidity}%")
                w3.metric(tr("Rain today"), f"{rain_prob} mm")
                w4.metric(tr("Wind"), f"{wind_kmh:.0f} km/h")
                alert_texts = {
                    "rain_expected": tr("🌧️ Rain expected today. Delay spraying and protect harvested produce."),
                    "fungal_risk": tr("🍄 High humidity: fungal disease risk is high. Scout leaves closely."),
                    "heat_stress": tr("🔥 Extreme heat. Irrigate early morning or evening; avoid midday spraying."),
                    "wind_no_spray": tr("💨 Strong wind. Do not spray; chemicals will drift."),
                    "good_spray_window": tr("✅ Good spray window today: dry, calm and moderate temperature."),
                }
                for alert in weather_alerts(temp, humidity, rain_prob, wind_kmh):
                    (st.success if alert == "good_spray_window" else st.warning)(alert_texts[alert])
                st.caption(tr("Live weather by Open-Meteo (free)."))
        else:
            url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
            try:
                with st.spinner(f"{tr('Fetching live weather for')} {city}..."):
                    response = requests.get(url, timeout=8)
                    data = response.json()

                if response.status_code != 200:
                    st.error(f"{tr('Could not fetch weather for')} '{city}'. {data.get('message', '')}")
                else:
                    temp = data["main"]["temp"]
                    humidity = data["main"]["humidity"]
                    rain_prob = data.get("rain", {}).get("1h", 0)
                    raw_description = data["weather"][0]["description"].lower()
                    description = (
                        URDU_WEATHER_CONDITIONS.get(raw_description, "موسمی کیفیت")
                        if ui_language == "اردو"
                        else raw_description.title()
                    )

                    st.markdown(f"#### 📍 {tr('Regional Report')}: **{city}**")
                    metrics_column, spray_column = st.columns([3, 1.5], gap="medium")
                    with metrics_column, st.container(border=True):
                        w1, w2, w3 = st.columns(3)
                        w1.metric(tr("Temperature"), f"{temp:.1f} °C")
                        w2.metric(tr("Humidity"), f"{humidity}%")
                        w3.metric(tr("Rain (last 1h)"), f"{rain_prob} mm")
                        st.caption(f"{tr('Condition')}: {description}")

                    spray_status = get_spray_weather_status(temp, humidity, rain_prob)
                    with spray_column:
                        with st.container(border=True):
                            st.markdown(f"#### {tr('Smart Spray Weather Index')}")
                            if spray_status == "high_risk":
                                st.error(tr("⚠️ High Rain/Heat Risk - Avoid Spraying"))
                                st.caption(tr("Rainfall, high temperature, or very high humidity increases spray wash-off or crop-stress risk."))
                            elif spray_status == "favorable":
                                st.success(tr("✅ Favorable Spraying Window"))
                                st.caption(tr("Temperature, humidity, and recent rainfall are within the preferred range."))
                            else:
                                st.warning(tr("⚠️ Marginal Conditions - Recheck Before Spraying"))
                                st.caption(tr("Some weather values are outside the preferred range; recheck conditions and the product label."))
                            st.caption(tr("Wind speed is not included in this index. Avoid spraying in windy conditions and follow the product label."))

                    if spray_status == "high_risk":
                        st.warning(tr("🌧️ **Agronomic Insight:** Rain or heat risk detected. Delay chemical spraying to avoid wash-off or crop stress."))
                    elif spray_status == "favorable":
                        st.success(tr("🌦️ **Agronomic Insight:** Weather conditions are favorable for spraying. Low rainfall risk."))
                    else:
                        st.info(tr("**Agronomic Insight:** Conditions are mixed; check the product label and local wind before spraying."))

                    season, season_period, major_crops, winter_vegetables, moisture_note = get_weather_sowing_advice(
                        temp, humidity, ui_language=ui_language
                    )
                    st.markdown("---")
                    st.subheader(tr("Weather-Based Crop & Sowing Advisory"))
                    st.caption(
                        f"{tr('Current Season')}: {season} ({season_period}) · "
                        f"{temp:.1f} °C · {humidity}% {tr('Humidity')}"
                    )

                    major_column, vegetable_column = st.columns(2, gap="large")
                    with major_column:
                        st.markdown(f"#### {tr('Optimal Major Crops to Sow Now')}")
                        st.success("\n".join(f"- **{crop}**: {note}" for crop, note in major_crops))
                    with vegetable_column:
                        st.markdown(f"#### {tr('High-Value Winter Vegetables')}")
                        st.info("\n".join(f"- **{crop}**: {note}" for crop, note in winter_vegetables))
                        st.info(moisture_note)

                    st.markdown(f"#### {tr('Smog & Fungal Risk Alert')}")
                    alert_columns = st.columns(2)
                    smog_reported = any(
                        condition in raw_description
                        for condition in ("haze", "smoke", "dust", "fog", "mist", "sand", "ash")
                    )
                    with alert_columns[0]:
                        st.markdown(f"**{tr('Smog Alert')}**")
                        if smog_reported:
                            st.warning(tr("Smog, haze, or dust is reported. Reduce prolonged field work and protect seedlings from dust."))
                        else:
                            st.success(tr("No smog or dust condition is currently reported."))

                    with alert_columns[1]:
                        st.markdown(f"**{tr('Fungal Risk Alert')}**")
                        if humidity >= 80 or rain_prob > 0:
                            st.warning(tr("High humidity or rain may increase fungal pressure. Monitor leaves, avoid overhead irrigation, and maintain airflow."))
                        else:
                            st.info(tr("Humidity and rainfall are not elevated; maintain routine leaf monitoring and avoid overwatering."))

                    st.caption(tr(
                        "Temperature-based crop selection is a guide; verify planting dates, seed variety, and irrigation with local agricultural extension advice."
                    ))
            except requests.exceptions.RequestException:
                st.error(tr("Network error while fetching weather data. Check your internet connection."))

# ---------------- DISEASE LIBRARY ----------------
with tab4:
    st.markdown(f"### {tr('📚 Disease Library')}")
    st.caption(tr("Browse every disease AgriSmart AI can detect, with symptoms, treatment and prevention."))
    library_search = st.text_input(tr("Search disease or crop"), key="library_search")
    for raw_name, (symptoms, prevention) in DISEASE_LIBRARY.items():
        crop_name = raw_name.split("___")[0].replace("_", " ")
        english_name = crop_name + " - " + raw_name.split("___", 1)[1].replace("_", " ").strip()
        disease_name = display_disease_name(raw_name, english_name)
        if library_search and library_search.lower() not in f"{crop_name} {english_name} {disease_name}".lower():
            continue
        with st.expander(f"🌿 {disease_name}"):
            st.markdown(f"**{tr('Crop')}:** {tr(crop_name)}")
            shown_symptoms = URDU_SYMPTOMS.get(raw_name, symptoms) if ui_language == "اردو" else symptoms
            st.markdown(f"**{tr('Symptoms')}:** {shown_symptoms}")
            treatment_text = URDU_TREATMENT_DB.get(raw_name) if ui_language == "اردو" else treatment_db.get(raw_name)
            st.markdown(f"**{tr('Treatment')}:** {treatment_text}")
            st.markdown(f"**{tr('Prevention')}:** {prevention}")

    for extra_name, (extra_crop, extra_symptoms, extra_treatment, extra_prevention) in EXTRA_LIBRARY.items():
        if library_search and library_search.lower() not in extra_name.lower():
            continue
        with st.expander(f"🌿 {extra_name}"):
            st.markdown(f"**{tr('Crop')}:** {tr(extra_crop)}")
            st.markdown(f"**{tr('Symptoms')}:** {extra_symptoms}")
            st.markdown(f"**{tr('Treatment')}:** {extra_treatment}")
            st.markdown(f"**{tr('Prevention')}:** {extra_prevention}")
            st.caption(tr("Model for this crop is coming soon; library guidance only for now."))

# ---------------- MANDI PRICES & ALERTS ----------------
with tab5:
    st.markdown(f"### {tr('💰 Daily Mandi Prices (Punjab)')}")
    st.caption(tr("Wholesale rates from AMIS Punjab reporting. Confirm with your local mandi before selling."))
    mandi_crop = st.selectbox(
        tr("Crop"), ["Wheat", "Seed Cotton", "Rice", "Maize", "Potato", "Tomato", "Sugarcane"],
        format_func=lambda option: tr(option), key="mandi_crop",
    )
    mandi_city = st.text_input(tr("City (optional)"), key="mandi_city", placeholder="Sahiwal")
    if st.button(tr("Fetch mandi prices"), key="mandi_fetch"):
        try:
            with st.spinner(tr("Fetching mandi prices...")):
                mandi_rows = fetch_mandi_prices(mandi_crop, mandi_city)
        except requests.exceptions.RequestException:
            mandi_rows = []
        if not mandi_rows:
            st.info(tr("No prices reported for this crop/city today. Try without a city."))
        else:
            st.caption(f"{tr('Price date')}: {mandi_rows[0]['date']} · Rs/100kg")
            for row in mandi_rows[:20]:
                per_mann = row["fqp"] * 0.4
                st.markdown(
                    f"- **{row['city']}** — {tr(row['commodity'])}: "
                    f"**Rs {row['fqp']:,.0f}/100kg** (Rs {per_mann:,.0f}/mann) · "
                    f"{tr('range')} Rs {row['min']:,.0f}–{row['max']:,.0f}"
                )
    st.markdown(f"### {tr('🚨 Seasonal disease alerts')}")
    month = datetime.now(ZoneInfo("Asia/Karachi")).month
    seasonal = {
        12: "Wheat: scout for stripe rust after fog/dew. Potato: late blight risk in humid nights.",
        1: "Wheat: stripe/leaf rust watch. Mustard: aphid watch.",
        2: "Wheat: rust and aphid watch as temperature rises.",
        3: "Wheat: final rust check before harvest. Cotton sowing: use treated seed.",
        4: "Cotton: whitefly and thrips watch on young plants.",
        5: "Cotton: sucking pest watch. Rice nursery: blast watch.",
        6: "Rice: bacterial leaf blight watch after storms. Cotton: leaf curl watch.",
        7: "Monsoon: fungal diseases spread fast. Scout after every rain; avoid spraying before rain.",
        8: "Rice: blast and sheath blight watch. Cotton: bollworm watch.",
        9: "Rice: neck blast watch at heading. Cotton: pink bollworm watch.",
        10: "Wheat sowing: treated seed, watch for smut. Sugarcane: red rot watch.",
        11: "Potato: early/late blight watch. Wheat: germination and weed control.",
    }
    st.warning(tr(seasonal[month]))
    st.caption(tr("Alerts are seasonal guidance. Use the Weather tab for live spray/fungal alerts for your city."))

st.markdown(
    f'<p class="footer-note">🌱 AgriSmart AI · {tr("Built for farmers in Pakistan & beyond")}</p>',
    unsafe_allow_html=True,
)
