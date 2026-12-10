"""EcoGrid AI - solar generation and energy consumption forecasting app (Flask)."""
import os, io, json, base64, sqlite3, urllib.request, urllib.parse, re, secrets, hashlib, smtplib, time, threading
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv
import firebase_admin
from firebase_admin import credentials, firestore

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))

# ---------------- Firebase Firestore ----------------
FIRESTORE_DB = None

try:
    firebase_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")
    if firebase_json:
        firebase_info = json.loads(firebase_json)
        try:
            firebase_admin.get_app()
        except ValueError:
            cred = credentials.Certificate(firebase_info)
            firebase_admin.initialize_app(cred)

        FIRESTORE_DB = firestore.client()
        print("Firebase Firestore connected successfully!")
    else:
        print("Firebase credentials not found.")
except Exception as e:
    print(f"Firebase connection failed: {e}")


import train_models
import cloud_live

HERE = os.path.dirname(os.path.abspath(__file__))
# IMPORTANT: On Render, attach a persistent disk mounted at /var/data and set
# ECOGRID_DB_PATH=/var/data/ecogrid.db in the service environment.
# Locally, the database remains beside app.py unless ECOGRID_DB_PATH is set.
_default_db_dir = "/var/data" if os.path.isdir("/var/data") and os.environ.get("RENDER") else HERE
DB_PATH = os.path.abspath(os.environ.get("ECOGRID_DB_PATH", os.path.join(_default_db_dir, "users.db")))
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "ecogrid-fresh-session-2026-10-27")
# New cookie name intentionally invalidates any old browser login session from earlier builds.
app.config["SESSION_COOKIE_NAME"] = "ecogrid_session_v2"

# ---------------- Weather forecast cache ----------------
# Persistent cache prevents repeated Open-Meteo calls across requests/restarts.
# Reuse fresh data for 30 minutes and stale data for up to 24 hours during outages.
_WEATHER_CACHE = {}
_WEATHER_CACHE_LOCK = threading.Lock()
_WEATHER_KEY_LOCKS = {}
_WEATHER_CACHE_TTL = 1800
_WEATHER_CACHE_STALE_TTL = 86400
_WEATHER_429_COOLDOWN = 900


# ---------------- Settings ----------------
REF_LAT, REF_LON = -23.76, 133.87         # approximate location of the reference solar plant (Alice Springs)
LOCAL_OFFSET = timedelta(hours=9, minutes=30)     # Alice Springs time (used for the reference plant's own data)
CAPACITY_KWH, MAX_POWER_KW, EFFICIENCY, MIN_SOC = 60.0, 15.0, 0.95, 0.10      # battery assumptions
DEMAND_SHARE = 0.60
LOW_OUTPUT = 0.60
SUN_WEAKER, SUN_STRONGER = 0.15, 0.15     # forecast uncertainty band (assumption, not measured plant error)
DEMO_START = pd.Timestamp("2015-09-04")   # first date the generation model never saw (plus 3 days of history)
DEMAND_DEMO_START = pd.Timestamp("2018-07-01")

# ---------------- Data and models ----------------
train_models.ensure_models()
SOLAR = train_models.load_solar()
DEMAND = train_models.load_demand()
DEM = joblib.load(os.path.join(train_models.MODELS, "demand_model.joblib"))
SCALE = DEMAND_SHARE * SOLAR["Active_Power"].mean() / DEMAND["Demand_MW"].mean()      # MW -> plant kW
REF_PEAK = round(float(SOLAR["Active_Power"].max()), 1)                                # reference plant's highest recorded output (kW)
DEFAULT_LOC = {"name": "Reference plant, Alice Springs (Australia)", "lat": REF_LAT, "lon": REF_LON,
               "kw": REF_PEAK, "reference": True, "offset": int(LOCAL_OFFSET.total_seconds()),
               "plant_type": "monocrystalline", "mounting": "fixed",
               "plant_status": "existing", "plant_type_known": True, "mounting_known": True}


def recommend_capacity(monthly_bill, available_area=None, purpose="home"):
    """Give a simple planning estimate when the user does not know plant kW.

    This is deliberately a planning estimate, not a quotation or engineering design.
    It converts an approximate monthly electricity bill to energy use, then assumes
    about 3.8 peak-sun-hours/day and 80% overall system performance.
