# ================================================================
#  SMART AGRICULTURE PRICE PREDICTION SYSTEM
#  app.py  —  Flask Backend  (production-ready, fully fixed)
#
#  FIX LOG:
#    [1] /predict — rewired to properly unpack the joblib bundle,
#        apply LabelEncoder.transform() for categorical fields, and
#        build the exact 9-column feature DataFrame the XGBoost model
#        was trained on.  Raw JSON passed to model.predict() was the
#        original crash cause.
#    [2] CORS(app) is declared immediately after app creation so ALL
#        routes (including OPTIONS pre-flight) are covered.
#    [3] Graceful 503 / 422 responses replace bare 500 crashes.
#    [4] /predict accepts both quintal prices and kg prices; returns
#        both units in the response.
#
#  Run:  python app.py
# ================================================================

import os
import json
import joblib
import math
import re
from datetime import datetime, date

import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Optional heavy deps — only needed for /predict ──────────────
try:
    import xgboost as xgb          # noqa: F401  (imported for side-effects / version check)
    import pandas as pd
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] xgboost / pandas not installed — /predict will be unavailable.")

# ================================================================
#  APP INITIALISATION
# ================================================================

app = Flask(__name__)

# ── CORS: allow every origin in development.
#    In production restrict to your actual front-end domain:
#      CORS(app, origins=["https://your-domain.com"])
CORS(app, resources={r"/*": {"origins": "*"}})

# ── Load the pre-trained XGBoost bundle ─────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agri_model.pkl")

_bundle          = None   # full joblib dict
price_model      = None   # XGBRegressor instance
_encoders        = {}     # {"commodity": LabelEncoder, "variety": ..., "grade": ...}
_feature_cols    = []     # ordered list of column names expected by the model

if XGBOOST_AVAILABLE and os.path.exists(MODEL_PATH):
    try:
        _bundle       = joblib.load(MODEL_PATH)
        price_model   = _bundle["model"]
        _encoders     = _bundle["encoders"]        # dict of LabelEncoders
        _feature_cols = _bundle["feature_cols"]    # e.g. ["commodity_enc", ..., "weekofyear"]
        print(f"[INFO] Model loaded — {len(_feature_cols)} features: {_feature_cols}")
        print(f"[INFO] Known commodities: {list(_encoders['commodity'].classes_)[:10]} …")
    except Exception as exc:
        print(f"[ERROR] Failed to load model bundle: {exc}")
else:
    reason = "xgboost/pandas not installed" if not XGBOOST_AVAILABLE else f"file not found: {MODEL_PATH}"
    print(f"[WARN] Price model unavailable — {reason}")


# ================================================================
#  HELPERS
# ================================================================

def error_response(message: str, status: int = 400):
    return jsonify({"success": False, "error": message}), status


def _safe_encode(encoder, value: str, field_name: str):
    """
    Try to LabelEncoder.transform() a single string value.
    Falls back to the index of 'Unknown' / 'Faq' / 'Local' if present,
    or index 0 as a last resort — avoids a 500 crash on unseen labels.
    """
    classes = list(encoder.classes_)
    # Exact match (title-cased)
    target = value.strip().title()
    if target in classes:
        return encoder.transform([target])[0]

    # Partial / case-insensitive match
    lower_classes = [c.lower() for c in classes]
    lower_target  = target.lower()
    if lower_target in lower_classes:
        idx = lower_classes.index(lower_target)
        return encoder.transform([classes[idx]])[0]

    # Graceful fallback: use "Unknown" or first class
    fallback_candidates = ["Unknown", "Faq", "Local", "Mixed", "Other"]
    for candidate in fallback_candidates:
        if candidate in classes:
            print(f"[WARN] '{value}' not in {field_name} encoder — using '{candidate}'")
            return encoder.transform([candidate])[0]

    print(f"[WARN] '{value}' not in {field_name} encoder — using index 0 ({classes[0]})")
    return 0


def _build_feature_row(commodity: str, variety: str, grade: str, arrival_date_str: str) -> "pd.DataFrame":
    """
    Replicates the exact pre-processing pipeline from agri_price_predictor.py:
      • LabelEncoder.transform() for commodity, variety, grade
      • Date decomposition: year, month, day, dayofweek, quarter, weekofyear
    Returns a single-row DataFrame with columns matching _feature_cols.
    """
    dt = pd.to_datetime(arrival_date_str, errors="coerce")
    if pd.isna(dt):
        dt = pd.Timestamp.today()

    row = {
        "commodity_enc": _safe_encode(_encoders["commodity"], commodity, "commodity"),
        "variety_enc":   _safe_encode(_encoders["variety"],   variety,   "variety"),
        "grade_enc":     _safe_encode(_encoders["grade"],     grade,     "grade"),
        "year":          int(dt.year),
        "month":         int(dt.month),
        "day":           int(dt.day),
        "dayofweek":     int(dt.dayofweek),
        "quarter":       int(dt.quarter),
        "weekofyear":    int(dt.isocalendar()[1]),
    }

    # Build DataFrame in the exact column order the model was trained with
    return pd.DataFrame([row])[_feature_cols]


# ================================================================
#  ROUTE 0 — Health Check
# ================================================================

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status":         "ok",
        "service":        "Smart Agriculture API",
        "timestamp":      datetime.utcnow().isoformat() + "Z",
        "model_loaded":   price_model is not None,
        "known_crops":    list(_encoders.get("commodity", {}).classes_) if _encoders else [],
        "routes":         ["/predict", "/chat", "/predict-spoilage"],
    })


# ================================================================
#  ROUTE 1 — Price Prediction  /predict
#  POST { "commodity": "Tomato", "variety": "Local",
#          "grade": "FAQ", "arrival_date": "2025-06-15" }
#  Returns { "success": true, "predicted_price": 2341.50,
#             "predicted_price_per_kg": 23.42, "currency": "INR",
#             "unit": "per quintal" }
# ================================================================

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    # Browser pre-flight — CORS(app) handles this automatically,
    # but an explicit 200 guard prevents edge-case Flask routing issues.
    if request.method == "OPTIONS":
        return jsonify({}), 200

    if not XGBOOST_AVAILABLE:
        return error_response("XGBoost is not installed on this server.", 503)
    if price_model is None:
        return error_response("Price prediction model is not loaded. Check MODEL_PATH.", 503)

    data = request.get_json(force=True, silent=True)
    if not data:
        return error_response("Request body must be valid JSON.")

    # ── Extract & validate inputs ────────────────────────────
    commodity    = str(data.get("commodity",    "")).strip()
    variety      = str(data.get("variety",      "Local")).strip()
    grade        = str(data.get("grade",        "Faq")).strip()
    arrival_date = str(data.get("arrival_date", date.today().isoformat())).strip()

    if not commodity:
        return error_response("'commodity' field is required.")

    # ── Build feature vector & predict ──────────────────────
    try:
        X = _build_feature_row(commodity, variety, grade, arrival_date)
        predicted_quintal = float(price_model.predict(X)[0])
        predicted_kg      = round(predicted_quintal / 100, 2)
        predicted_quintal = round(predicted_quintal, 2)
    except Exception as exc:
        print(f"[ERROR] Prediction failed: {exc}")
        return error_response(f"Prediction computation failed: {str(exc)}", 500)

    return jsonify({
        "success":               True,
        "commodity":             commodity,
        "variety":               variety,
        "grade":                 grade,
        "arrival_date":          arrival_date,
        "predicted_price":       predicted_quintal,   # ₹ per quintal
        "predicted_price_per_kg": predicted_kg,
        "currency":              "INR",
        "unit":                  "per quintal",
    })


# ================================================================
#  ROUTE 2 — Chatbot  /chat
#  POST { "message": "...", "history": [...] }
#  Returns { "response": "HTML string", "timestamp": "..." }
# ================================================================

AGRI_KB = [
    # ── Tomato ────────────────────────────────────────────────
    {
        "keywords": ["tomato storage", "tomato temperature", "tomato shelf life"],
        "response": (
            "🍅 <strong>Tomato Storage Guide</strong><br>"
            "• <strong>Ripe tomatoes:</strong> 12–15 °C, 85–90 % RH → 5–7 days<br>"
            "• <strong>Green tomatoes:</strong> 18–21 °C, 85 % RH → up to 21 days<br>"
            "• Never refrigerate below 10 °C — causes chilling injury (pitting &amp; flavour loss).<br>"
            "• Ethylene gas produced naturally; keep away from ethylene-sensitive crops."
        ),
    },
    {
        "keywords": ["tomato", "tamatar"],
        "response": (
            "🍅 <strong>Tomato (Lycopersicon esculentum)</strong><br>"
            "<u>Ideal storage:</u> 12–15 °C, 85–90 % RH (ripe); 18–21 °C (green).<br>"
            "<u>Shelf life:</u> Ripe — 5–7 days; Green — up to 3 weeks.<br>"
            "<u>Pest threats:</u> Tomato fruit borer (<em>Helicoverpa armigera</em>), Whitefly, Spider mites.<br>"
            "<u>Post-harvest tip:</u> Store in single layers; avoid ethylene-producing fruits nearby."
        ),
    },
    # ── Wheat ────────────────────────────────────────────────
    {
        "keywords": ["wheat pest", "wheat insect", "khapra", "grain weevil"],
        "response": (
            "🌾 <strong>Wheat Pest Management</strong><br>"
            "• <strong>Khapra Beetle:</strong> Heat treatment (50 °C for 2 hrs) or phosphine fumigation.<br>"
            "• <strong>Grain Weevil:</strong> Keep moisture below 12 %; neem leaf powder as repellent.<br>"
            "• <strong>Rust Fungi:</strong> Fungicide-treated seeds; resistant varieties (HD-2781, WH-542).<br>"
            "• Inspect stored grain every 2 weeks for hotspots or off-odours."
        ),
    },
    {
        "keywords": ["wheat", "gehu", "gehun"],
        "response": (
            "🌾 <strong>Wheat (Triticum aestivum)</strong><br>"
            "<u>Ideal storage:</u> Temperature &lt;25 °C, Moisture ≤12 %, RH 50–65 %.<br>"
            "<u>Shelf life:</u> 2–3 years in hermetic bags or steel bins.<br>"
            "<u>Pest threats:</u> Khapra beetle, Grain weevil, Rust fungi.<br>"
            "<u>Post-harvest tip:</u> Ensure grain moisture &lt;12 % before storage."
        ),
    },
    # ── Maize ────────────────────────────────────────────────
    {
        "keywords": ["maize", "corn", "makka", "makai"],
        "response": (
            "🌽 <strong>Maize (Zea mays)</strong><br>"
            "<u>Ideal storage:</u> 10–15 °C, Moisture ≤13 %, RH 60–70 %.<br>"
            "<u>Shelf life:</u> 6–12 months dry; 2 years with hermetic bags.<br>"
            "<u>Pest threats:</u> Maize weevil, Larger grain borer, Aflatoxin from <em>Aspergillus flavus</em>.<br>"
            "<u>Post-harvest tip:</u> Dry to ≤13 % moisture; use PICS triple-layer bags."
        ),
    },
    # ── Soyabean ─────────────────────────────────────────────
    {
        "keywords": ["soyabean", "soybean", "soya", "soy"],
        "response": (
            "🫘 <strong>Soyabean (Glycine max)</strong><br>"
            "<u>Ideal storage:</u> &lt;25 °C, Moisture ≤13 %, RH 60–65 %.<br>"
            "<u>Shelf life:</u> 12–18 months for seed-quality storage.<br>"
            "<u>Pest threats:</u> Bean pod borer, Bruchid beetle, <em>Aspergillus</em> mould.<br>"
            "<u>Post-harvest tip:</u> High fat content makes soyabean prone to rancidity above 25 °C; use airtight containers."
        ),
    },
    # ── Cotton ───────────────────────────────────────────────
    {
        "keywords": ["cotton", "kapas", "kapok"],
        "response": (
            "🌿 <strong>Cotton (Gossypium spp.)</strong><br>"
            "<u>Ideal storage:</u> Dry, ventilated godown; RH &lt;65 %; Temp &lt;30 °C.<br>"
            "<u>Shelf life:</u> 12–18 months (seed cotton); lint bale — no strict expiry if dry.<br>"
            "<u>Pest threats:</u> Pink bollworm, American bollworm, Whitefly.<br>"
            "<u>Post-harvest tip:</u> Moisture above 8 % causes discolouration and grade loss. Sun-dry before storage."
        ),
    },
    # ── Groundnut ────────────────────────────────────────────
    {
        "keywords": ["aflatoxin", "aspergillus", "groundnut mould", "peanut mould"],
        "response": (
            "⚠️ <strong>Aflatoxin Warning — Groundnut &amp; Maize</strong><br>"
            "Produced by <em>Aspergillus flavus</em> at &gt;28 °C and &gt;70 % RH.<br>"
            "<strong>Prevention:</strong><br>"
            "1. Dry to ≤7 % moisture immediately post-harvest.<br>"
            "2. Store below 65 % RH and 25 °C.<br>"
            "3. Sort and remove damaged kernels.<br>"
            "4. Use hermetic storage (PICS bags / metal bins).<br>"
            "5. Test using rapid strip tests before market sale."
        ),
    },
    {
        "keywords": ["groundnut", "peanut", "moongphali", "moongfali"],
        "response": (
            "🥜 <strong>Groundnut (Arachis hypogaea)</strong><br>"
            "<u>Ideal storage:</u> 10–15 °C, Moisture ≤7 %, RH 50–60 %.<br>"
            "<u>Shelf life:</u> 6–9 months (in shell); 3–6 months (shelled).<br>"
            "<u>CRITICAL — Aflatoxin Risk:</u> Above 28 °C and 70 % RH, <em>Aspergillus flavus</em> produces aflatoxin B1. Dry immediately to ≤7 %.<br>"
            "<u>Post-harvest tip:</u> Never store with damaged or mouldy pods."
        ),
    },
    # ── Banana ───────────────────────────────────────────────
    {
        "keywords": ["banana ripening", "banana ethylene", "banana transport"],
        "response": (
            "🍌 <strong>Banana Ripening &amp; Ethylene Management</strong><br>"
            "• Ethylene accelerates ripening above 18 °C.<br>"
            "• Controlled ripening: 100–150 ppm ethylene at 16–18 °C for 24 hrs.<br>"
            "• Delayed ripening: Apply 1-MCP at green stage (+5–7 days shelf life).<br>"
            "• Never store with apples, tomatoes, or mangoes — high ethylene emitters.<br>"
            "• Use perforated PE bags to maintain humidity with gas exchange."
        ),
    },
    {
        "keywords": ["banana", "kela", "plantain"],
        "response": (
            "🍌 <strong>Banana (Musa spp.)</strong><br>"
            "<u>Ideal storage:</u> 13–15 °C, 90–95 % RH; never below 12 °C (chilling injury).<br>"
            "<u>Shelf life:</u> Green — 3–4 weeks; Ripe — 3–5 days at ambient.<br>"
            "<u>Pest threats:</u> Banana weevil, Panama wilt, Anthracnose post-harvest.<br>"
            "<u>Post-harvest tip:</u> Harvest at 75–80 % maturity for long-distance transport."
        ),
    },
    # ── Green Chilli ─────────────────────────────────────────
    {
        "keywords": ["green chilli", "chilli", "chilly", "mirchi", "capsicum"],
        "response": (
            "🌶️ <strong>Green Chilli (Capsicum annuum)</strong><br>"
            "<u>Ideal storage:</u> 7–10 °C, 90–95 % RH.<br>"
            "<u>Shelf life:</u> 2–3 weeks at 7–10 °C; 5–7 days at ambient.<br>"
            "<u>Pest threats:</u> Thrips, Mites, Fruit fly, Anthracnose.<br>"
            "<u>Post-harvest tip:</u> Avoid below 7 °C (chilling injury). Precool quickly after harvest."
        ),
    },
    # ── Storage – General ────────────────────────────────────
    {
        "keywords": ["storage", "store", "warehouse", "godown", "silo", "cold storage"],
        "response": (
            "🏪 <strong>General Post-Harvest Storage Guidelines</strong><br>"
            "• Every 10 °C above ideal doubles deterioration rate (Q10 rule).<br>"
            "• RH &gt;75 % triggers mould; &lt;50 % causes desiccation and weight loss.<br>"
            "• Sort and grade before storage — never mix healthy with damaged produce.<br>"
            "• Ventilation: 0.1–0.2 m³/min per tonne for grains.<br>"
            "• Inspect every 2 weeks; target moisture &lt;12–13 % for grains."
        ),
    },
    # ── Humidity ─────────────────────────────────────────────
    {
        "keywords": ["humidity", "relative humidity", "rh", "moisture", "damp", "wet"],
        "response": (
            "💧 <strong>Humidity in Post-Harvest Storage</strong><br>"
            "• <strong>Grains (Wheat, Maize, Soyabean):</strong> RH 55–65 % → MC 12–13 %<br>"
            "• <strong>Oilseeds (Groundnut):</strong> RH 50–60 % → MC ≤7 %<br>"
            "• <strong>Fruits (Banana, Tomato):</strong> RH 85–95 % to prevent desiccation<br>"
            "• <strong>Vegetables (Green Chilli):</strong> RH 90–95 %<br>"
            "Use a calibrated hygrometer and monitor daily."
        ),
    },
    # ── Temperature ──────────────────────────────────────────
    {
        "keywords": ["temperature", "cold", "heat", "warm", "freezing", "cooling"],
        "response": (
            "🌡️ <strong>Temperature Management in Storage</strong><br>"
            "• <strong>Grain storage:</strong> &lt;25 °C (10–15 °C ideal)<br>"
            "• <strong>Cold-sensitive crops:</strong> Banana &gt;12 °C, Tomato &gt;10 °C, Green Chilli &gt;7 °C<br>"
            "• <strong>Chilling injury</strong> occurs when tropical crops are stored below their critical temperature.<br>"
            "• <strong>High temperature (&gt;35 °C):</strong> Accelerates enzymatic browning, respiration, and microbial growth."
        ),
    },
    # ── Pest ─────────────────────────────────────────────────
    {
        "keywords": ["pest", "insect", "weevil", "beetle", "borer", "worm", "larva"],
        "response": (
            "🐛 <strong>Integrated Pest Management (IPM) for Storage</strong><br>"
            "<strong>Physical:</strong> Hermetic bags, metal silos, heat treatment (50–60 °C).<br>"
            "<strong>Chemical:</strong> Phosphine (PH₃) fumigation — requires certified operator.<br>"
            "<strong>Biological:</strong> <em>Beauveria bassiana</em> biopesticide for stored-grain beetles.<br>"
            "<strong>Cultural:</strong> Clean structures before use; use pheromone trap monitoring."
        ),
    },
    # ── Mould ────────────────────────────────────────────────
    {
        "keywords": ["mould", "mold", "fungus", "fungi", "fungal", "rot"],
        "response": (
            "🔬 <strong>Fungal Management in Post-Harvest Storage</strong><br>"
            "Common pathogens: <em>Aspergillus flavus</em>, <em>Fusarium graminearum</em>, <em>Penicillium</em> spp.<br>"
            "• Maintain RH below 70 % — most storage fungi require &gt;80 % RH to sporulate.<br>"
            "• Keep grain MC ≤12 %.<br>"
            "• Use Thiram/Mancozeb fungicide dressing for seed lots.<br>"
            "• Discard visibly mouldy produce — mycotoxins cannot be destroyed by cooking."
        ),
    },
    # ── Fertiliser ───────────────────────────────────────────
    {
        "keywords": ["fertilizer", "fertiliser", "npk", "nitrogen", "urea", "dap"],
        "response": (
            "🌱 <strong>Fertiliser Guidance</strong><br>"
            "• <strong>Basal dose:</strong> Full P &amp; K + 50 % N before sowing.<br>"
            "• <strong>Top-dressing:</strong> Remaining N split at tillering &amp; panicle initiation.<br>"
            "• <strong>Soil test first:</strong> Use STCR norms from your local KVK.<br>"
            "• <strong>Fertigation:</strong> Water-soluble grades (19:19:19, MAP) improve efficiency 30–40 %.<br>"
            "• Apply urea in the evening to reduce volatilisation losses."
        ),
    },
    # ── Irrigation ───────────────────────────────────────────
    {
        "keywords": ["irrigation", "water", "drip", "sprinkler", "flood"],
        "response": (
            "💦 <strong>Irrigation Management</strong><br>"
            "• Drip irrigation saves 40–60 % water vs flood; ideal for vegetables and orchards.<br>"
            "• Ensure adequate moisture at flowering and grain-filling stages.<br>"
            "• <strong>Wheat:</strong> 5–6 irrigations — CRI, tillering, jointing, boot, heading, dough stage.<br>"
            "• Use tensiometers (30 cm depth) to irrigate at 40–50 kPa soil tension."
        ),
    },
    # ── MSP / Price ──────────────────────────────────────────
    {
        "keywords": ["msp", "minimum support price", "price", "market", "mandi", "rate"],
        "response": (
            "📊 <strong>Market Prices &amp; MSP</strong><br>"
            "MSP is announced annually by the Government of India via CACP recommendations.<br>"
            "<strong>Illustrative 2024–25 MSPs:</strong><br>"
            "• Wheat: ₹2,275/quintal | Maize: ₹2,090/quintal<br>"
            "• Groundnut: ₹6,783/quintal | Soyabean: ₹4,892/quintal<br>"
            "<em>Use the Market Price Prediction tool for ML-based estimates, "
            "or check <a href='https://enam.gov.in' target='_blank'>eNAM portal</a> for live mandi rates.</em>"
        ),
    },
    # ── Harvest ──────────────────────────────────────────────
    {
        "keywords": ["harvest", "cutting", "reaping", "maturity", "ready"],
        "response": (
            "🌾 <strong>Harvesting Indicators</strong><br>"
            "• <strong>Wheat/Maize:</strong> Harvest at 18–20 % grain moisture; physiological maturity marked by black layer in maize.<br>"
            "• <strong>Tomato:</strong> Breaker stage (5 % red) for transport; full red for local market.<br>"
            "• <strong>Groundnut:</strong> Brown pod mesh and dark interior hull; use profile board test.<br>"
            "• <strong>Banana:</strong> 75–80 % maturity (diameter ≥3 cm for export).<br>"
            "• <strong>Green Chilli:</strong> Harvest green at full size; for red chilli, wait until 90 % red."
        ),
    },
    # ── Organic ──────────────────────────────────────────────
    {
        "keywords": ["organic", "natural farming", "biodynamic", "chemical free"],
        "response": (
            "🌿 <strong>Organic &amp; Natural Farming Practices</strong><br>"
            "• <strong>Soil amendments:</strong> Vermicompost (3–4 t/ha), FYM (10–15 t/ha).<br>"
            "• <strong>Pest control:</strong> Neem-based pesticides (1500 ppm Azadirachtin), <em>Beauveria bassiana</em>.<br>"
            "• <strong>Disease control:</strong> Copper oxychloride, Bordeaux mixture (permitted in organic).<br>"
            "• <strong>Certification:</strong> PGS scheme managed by APEDA — farmer-led, free.<br>"
            "• <strong>Market access:</strong> Jaivik Kheti Portal for direct-to-consumer sales."
        ),
    },
    # ── Soil ─────────────────────────────────────────────────
    {
        "keywords": ["soil", "ph", "soil test", "clay", "loam", "sandy"],
        "response": (
            "🪱 <strong>Soil Health Management</strong><br>"
            "• Ideal pH for most crops: 6.0–7.5. Below 5.5 → apply lime; above 8.0 → apply gypsum.<br>"
            "• <strong>Organic Matter target:</strong> &gt;0.75 % (most Indian soils are deficient).<br>"
            "• Collect soil samples at 0–15 cm and 15–30 cm; test every 2–3 years.<br>"
            "• <strong>Zinc deficiency</strong> (ZnSO₄ @ 25 kg/ha) is most common in Indo-Gangetic soils."
        ),
    },
    # ── Government Schemes ───────────────────────────────────
    {
        "keywords": ["scheme", "government scheme", "pm kisan", "subsidy", "loan", "kcc", "fasal bima"],
        "response": (
            "🏛️ <strong>Key Government Schemes for Farmers</strong><br>"
            "• <strong>PM-KISAN:</strong> ₹6,000/year direct income support (3 instalments).<br>"
            "• <strong>Kisan Credit Card (KCC):</strong> Crop loans at 7 % p.a. (4 % after prompt repayment).<br>"
            "• <strong>PMFBY:</strong> Crop insurance at 2 % premium (Kharif), 1.5 % (Rabi). Register at pmfby.gov.in<br>"
            "• <strong>e-NAM:</strong> Live prices across 1,000+ mandis. Download 'eNAM' app.<br>"
            "• <strong>Soil Health Card:</strong> Free soil analysis from local KVK / agricultural department."
        ),
    },
    # ── Greetings ────────────────────────────────────────────
    {
        "keywords": ["hello", "hi", "namaste", "namaskar", "hey", "hola"],
        "response": (
            "🙏 <strong>Namaste!</strong> Welcome to Krishi Mitra AI. "
            "I can help you with crop storage, pest management, post-harvest practices, "
            "government schemes, irrigation, and more.<br>"
            "Try asking about a specific crop like <em>Tomato</em>, <em>Wheat</em>, "
            "or <em>Groundnut</em>, or a topic like <em>'storage humidity'</em>."
        ),
    },
    {
        "keywords": ["thank", "thanks", "dhanyawad", "shukriya"],
        "response": (
            "😊 You're most welcome! Good luck with your harvest. "
            "Feel free to ask any other agricultural question."
        ),
    },
]

FALLBACK_RESPONSES = [
    (
        "🤔 I don't have specific information on that topic. "
        "Try asking about a crop (Tomato, Wheat, Maize, Banana, Groundnut, Green Chilli, Cotton, Soyabean), "
        "storage conditions, pest management, or government schemes."
    ),
    (
        "❓ I couldn't match your query. Please try rephrasing — for example: "
        "<em>'How to store Wheat?'</em> or <em>'Tomato pest control tips'</em>."
    ),
]
_fallback_index = [0]


def _match_kb(message: str) -> str | None:
    msg_lower = message.lower()
    best_score, best_response = 0, None
    for rule in AGRI_KB:
        score = sum(len(kw.split()) for kw in rule["keywords"] if kw in msg_lower)
        if score > best_score:
            best_score, best_response = score, rule["response"]
    return best_response if best_score > 0 else None


def _get_fallback() -> str:
    resp = FALLBACK_RESPONSES[_fallback_index[0] % len(FALLBACK_RESPONSES)]
    _fallback_index[0] += 1
    return resp


@app.route("/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json(force=True, silent=True)
    if not data:
        return error_response("Request body must be valid JSON.")

    message = str(data.get("message", "")).strip()
    if not message:
        return error_response("'message' field is required and cannot be empty.")
    if len(message) > 1000:
        return error_response("Message too long. Maximum 1000 characters.")

    response_text = _match_kb(message) or _get_fallback()

    return jsonify({
        "success":   True,
        "response":  response_text,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


# ================================================================
#  ROUTE 3 — Spoilage Predictor  /predict-spoilage
#  POST { "crop": "Tomato", "temperature": 32.5, "humidity": 80 }
# ================================================================

CROP_BASELINES = {
    "Wheat": {
        "ideal_temp_range": (10, 25), "ideal_rh_range": (50, 65),
        "base_shelf_days": 730, "min_shelf_days": 60,
        "chilling_threshold": None, "is_perishable": False,
        "specific_pathogens": {
            "warning": "Grain weevil (Sitophilus granarius) infestation risk; early rust fungal growth.",
            "danger": "Khapra Beetle outbreak likely; Fusarium head blight and DON mycotoxin contamination at high humidity.",
        },
        "general_tips_ideal": [
            "Maintain grain moisture content below 12 % — use a grain moisture meter.",
            "Inspect stored bags every 14 days for hotspots and off-odours.",
            "Use phosphine fumigation (certified operator) for long-term silo storage.",
        ],
        "general_tips_risk": [
            "Immediately aerate or sun-dry grain to reduce moisture below 12 %.",
            "Transfer to hermetic (PICS) bags or metal silos to eliminate oxygen.",
            "Apply grain protectant dust (Malathion 50 WP @ 50 g/100 kg) if insect activity observed.",
            "Test for mycotoxins before selling if conditions exceeded safe limits for > 1 week.",
        ],
    },
    "Maize": {
        "ideal_temp_range": (10, 15), "ideal_rh_range": (60, 70),
        "base_shelf_days": 365, "min_shelf_days": 30,
        "chilling_threshold": None, "is_perishable": False,
        "specific_pathogens": {
            "warning": "Larger Grain Borer (Prostephanus truncatus) activity; early Aspergillus colonisation.",
            "danger": "Critical Aflatoxin B1 contamination risk from Aspergillus flavus; complete grain loss possible.",
        },
        "general_tips_ideal": [
            "Dry maize to ≤13 % moisture before storage.",
            "Use triple-layer PICS bags — seal tightly to exclude oxygen.",
            "Install pheromone traps to monitor grain borer population.",
        ],
        "general_tips_risk": [
            "Re-dry immediately — target ≤12 % moisture.",
            "Test for aflatoxin using rapid strip kits before any market transaction.",
            "Sort and discard all mouldy, broken, or discoloured kernels.",
        ],
    },
    "Soyabean": {
        "ideal_temp_range": (10, 20), "ideal_rh_range": (60, 65),
        "base_shelf_days": 540, "min_shelf_days": 45,
        "chilling_threshold": None, "is_perishable": False,
        "specific_pathogens": {
            "warning": "Bruchid beetle egg-laying on seed coat; early lipid oxidation causing rancidity.",
            "danger": "Severe rancidity (FFA > 1 %); Aspergillus and Penicillium mould growth; seed viability loss.",
        },
        "general_tips_ideal": [
            "Store at ≤13 % moisture — prone to rancidity above 25 °C.",
            "Use airtight containers or nitrogen-flushed bags for long-term storage.",
            "Monitor free fatty acid (FFA) content monthly.",
        ],
        "general_tips_risk": [
            "Transfer to cool, well-ventilated storage immediately.",
            "Check for rancid odour — if detected, grade and sell as lower-category commodity.",
            "Do not blend fresh lots with old/rancid stock.",
        ],
    },
    "Cotton": {
        "ideal_temp_range": (15, 28), "ideal_rh_range": (50, 65),
        "base_shelf_days": 540, "min_shelf_days": 60,
        "chilling_threshold": None, "is_perishable": False,
        "specific_pathogens": {
            "warning": "Pink bollworm larvae in seed cotton; early lint discolouration.",
            "danger": "Severe lint staining and grade downgrade; mould growth; spontaneous heating fire hazard.",
        },
        "general_tips_ideal": [
            "Ensure seed cotton is below 8 % moisture before storage.",
            "Store lint bales on wooden pallets — never directly on concrete floors.",
            "Monitor for spontaneous heating (> 40 °C internal bale temperature) — fire risk.",
        ],
        "general_tips_risk": [
            "Sun-dry seed cotton to < 8 % moisture immediately.",
            "Segregate wet or discoloured bales to prevent cross-contamination.",
            "Improve godown ventilation — install ridge ventilators or roof exhausts.",
        ],
    },
    "Groundnut": {
        "ideal_temp_range": (10, 25), "ideal_rh_range": (50, 60),
        "base_shelf_days": 270, "min_shelf_days": 20,
        "chilling_threshold": None, "is_perishable": False,
        "specific_pathogens": {
            "warning": "Early Aspergillus flavus colonisation in damaged pods; Groundnut bruchid activity.",
            "danger": "HIGH RISK: Aflatoxin B1 contamination (potent carcinogen); complete crop rejection likely.",
        },
        "general_tips_ideal": [
            "Dry to ≤7 % moisture immediately after harvest — aflatoxin risk is critical.",
            "Sort and remove all cracked, shrivelled, or mouldy pods before storage.",
            "Use hermetic jute bags or HDPE sacks.",
        ],
        "general_tips_risk": [
            "URGENT: Re-dry to < 7 % moisture — aflatoxin formation cannot be reversed.",
            "Test with rapid aflatoxin strips (threshold: 4 ppb for export, 30 ppb domestic).",
            "Discard any green-mouldy pods — do not feed contaminated nuts to livestock.",
            "Apply food-grade diatomaceous earth (400 g/tonne) as physical insecticide.",
        ],
    },
    "Banana": {
        "ideal_temp_range": (13, 15), "ideal_rh_range": (85, 95),
        "base_shelf_days": 25, "min_shelf_days": 3,
        "chilling_threshold": 12.0, "is_perishable": True,
        "specific_pathogens": {
            "warning": "Accelerated ripening and ethylene buildup; early Anthracnose (Colletotrichum musae) lesions.",
            "danger": "Rapid over-ripening; Crown Rot complex (Fusarium, Lasiodiplodia); total shelf-life collapse within 24–48 hrs above 35 °C.",
        },
        "general_tips_ideal": [
            "Harvest at 75–80 % maturity for optimum transit life.",
            "Apply Thiabendazole or Mancozeb post-harvest dip against Anthracnose.",
            "Maintain ethylene-free storage — do not mix with tomatoes, apples, or mangoes.",
        ],
        "general_tips_risk": [
            "Move to cooler storage (13–15 °C) immediately — every degree above 20 °C halves shelf life.",
            "Apply 1-MCP (SmartFresh) if available to slow ripening.",
            "Do NOT refrigerate below 12 °C — irreversible chilling injury.",
            "Sell or process (banana chips, flour) immediately if ripening cannot be slowed.",
        ],
    },
    "Green Chilli": {
        "ideal_temp_range": (7, 10), "ideal_rh_range": (90, 95),
        "base_shelf_days": 21, "min_shelf_days": 3,
        "chilling_threshold": 7.0, "is_perishable": True,
        "specific_pathogens": {
            "warning": "Early Anthracnose lesions (Colletotrichum acutatum); Botrytis stem-end rot.",
            "danger": "Rapid Soft Rot (Erwinia carotovora) and Phytophthora fruit rot; complete crop loss within 3–5 days.",
        },
        "general_tips_ideal": [
            "Pre-cool immediately after harvest to 8 °C within 4 hours.",
            "Apply Carbendazim (0.1 %) dip for Anthracnose prevention.",
            "Store in perforated PE bags to maintain humidity while allowing CO₂ to escape.",
        ],
        "general_tips_risk": [
            "Reduce temperature to 8–10 °C as quickly as possible — use ice slurry or evaporative cooling.",
            "Sort and remove soft, lesion-bearing, or water-soaked fruits immediately.",
            "Apply Potassium permanganate sachets (ethylene absorber) inside storage boxes.",
            "If temperature cannot be controlled, process to dried chilli or paste within 24 hours.",
        ],
    },
    "Tomato": {
        "ideal_temp_range": (12, 15), "ideal_rh_range": (85, 90),
        "base_shelf_days": 21, "min_shelf_days": 2,
        "chilling_threshold": 10.0, "is_perishable": True,
        "specific_pathogens": {
            "warning": "Accelerated ripening from ethylene auto-catalysis; early Botrytis cinerea grey mould.",
            "danger": "Rapid Bacterial Soft Rot (Pectobacterium carotovorum); complete decay within 2–4 days at > 35 °C.",
        },
        "general_tips_ideal": [
            "Store ripe tomatoes at 12–15 °C — never below 10 °C (chilling injury causes pitting).",
            "Single-layer storage preferred; use padded trays to avoid compression damage.",
            "Keep away from ethylene sources (bananas, apples).",
        ],
        "general_tips_risk": [
            "Move to cooler storage immediately; 1 day at 35 °C equals ~5 days deterioration.",
            "Sort every 12 hours — remove any soft or rotting fruit to prevent spread.",
            "Apply Calcium chloride spray (0.5 %) to reduce softening and decay.",
            "Consider immediate processing (puree, paste) if ambient conditions cannot be controlled.",
        ],
    },
}


def _calculate_condition_score(crop_data: dict, temp: float, humidity: float) -> int:
    score = 100
    t_min, t_max = crop_data["ideal_temp_range"]
    h_min, h_max = crop_data["ideal_rh_range"]

    if temp < t_min:
        deviation = t_min - temp
        if crop_data["chilling_threshold"] and temp < crop_data["chilling_threshold"]:
            score -= min(45, int(deviation * 6))
        else:
            score -= min(30, int(deviation * 3))
    elif temp > t_max:
        score -= min(50, int((temp - t_max) * 5))

    if humidity < h_min:
        score -= min(20, int((h_min - humidity) * 1.5))
    elif humidity > h_max:
        multiplier = 3.5 if not crop_data["is_perishable"] else 1.8
        score -= min(40, int((humidity - h_max) * multiplier))

    return max(0, score)


def _classify_risk(crop_data: dict, temp: float, humidity: float) -> str:
    t_min, t_max = crop_data["ideal_temp_range"]
    h_min, h_max = crop_data["ideal_rh_range"]
    high_temp      = temp > t_max + 5
    very_high_temp = temp > t_max + 10
    very_high_rh   = humidity > 80
    chill_injury   = crop_data["chilling_threshold"] is not None and temp < crop_data["chilling_threshold"]
    if very_high_temp or (high_temp and very_high_rh):
        return "danger"
    if chill_injury or high_temp or humidity > h_max + 5:
        return "warning"
    return "safe"


def _estimate_shelf_life(crop_data: dict, condition_score: int) -> int:
    base    = crop_data["base_shelf_days"]
    minimum = crop_data["min_shelf_days"]
    ratio   = (condition_score / 100.0) ** 1.5
    return max(minimum, round(minimum + (base - minimum) * ratio))


def _build_warning_string(crop: str, crop_data: dict, risk_level: str, temp: float, humidity: float) -> str:
    if risk_level == "safe":
        return (
            f"Storage conditions for {crop} are within the recommended range. "
            f"Maintain temperature {temp:.1f} °C and RH {humidity:.0f} % for optimal shelf life."
        )
    issues = []
    t_min, t_max = crop_data["ideal_temp_range"]
    h_min, h_max = crop_data["ideal_rh_range"]
    if temp > t_max:
        issues.append(
            f"Temperature ({temp:.1f} °C) exceeds the safe maximum of {t_max} °C — "
            f"metabolic activity and microbial growth are elevated."
        )
    if crop_data["chilling_threshold"] and temp < crop_data["chilling_threshold"]:
        issues.append(
            f"CHILLING INJURY RISK: {crop} must not be stored below "
            f"{crop_data['chilling_threshold']} °C — irreversible pitting and physiological damage."
        )
    if humidity > h_max:
        issues.append(
            f"Relative Humidity ({humidity:.0f} %) exceeds safe maximum of {h_max} % — "
            f"moisture-induced deterioration is accelerated."
        )
    if humidity < h_min:
        issues.append(
            f"Relative Humidity ({humidity:.0f} %) is below the recommended minimum of {h_min} % — "
            f"desiccation and weight loss will occur."
        )
    pathogen_info = crop_data["specific_pathogens"].get("danger" if risk_level == "danger" else "warning", "")
    if pathogen_info:
        issues.append(pathogen_info)
    return " | ".join(issues) if issues else f"Suboptimal conditions detected for {crop}."


@app.route("/predict-spoilage", methods=["POST", "OPTIONS"])
def predict_spoilage():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json(force=True, silent=True)
    if not data:
        return error_response("Request body must be valid JSON.")

    crop = str(data.get("crop", "")).strip()
    if not crop:
        return error_response("'crop' field is required.")
    if crop not in CROP_BASELINES:
        return error_response(f"Unknown crop '{crop}'. Valid: {', '.join(sorted(CROP_BASELINES.keys()))}.")

    try:
        temperature = float(data["temperature"])
        humidity    = float(data["humidity"])
    except (KeyError, TypeError, ValueError):
        return error_response("'temperature' and 'humidity' must be numeric values.")

    if not (-5 <= temperature <= 60):
        return error_response("Temperature must be between -5 and 60 °C.")
    if not (0 <= humidity <= 100):
        return error_response("Humidity must be between 0 % and 100 %.")

    crop_data       = CROP_BASELINES[crop]
    condition_score = _calculate_condition_score(crop_data, temperature, humidity)
    risk_level      = _classify_risk(crop_data, temperature, humidity)
    shelf_days      = _estimate_shelf_life(crop_data, condition_score)
    warning_str     = _build_warning_string(crop, crop_data, risk_level, temperature, humidity)

    tips = (
        crop_data["general_tips_risk"] + crop_data["general_tips_ideal"][:2]
        if risk_level != "safe"
        else crop_data["general_tips_ideal"]
    )

    if shelf_days >= 365:
        years = shelf_days / 365
        shelf_label = f"~{years:.1f} year{'s' if years != 1.0 else ''}"
    elif shelf_days >= 30:
        months = shelf_days / 30
        shelf_label = f"~{months:.1f} month{'s' if months != 1.0 else ''}"
    else:
        shelf_label = f"{shelf_days} day{'s' if shelf_days != 1 else ''}"

    return jsonify({
        "success":                   True,
        "crop":                      crop,
        "temperature_input":         temperature,
        "humidity_input":            humidity,
        "estimated_shelf_life_days": shelf_days,
        "shelf_life_label":          shelf_label,
        "condition_score":           condition_score,
        "risk_level":                risk_level,
        "risk_assessment_warning":   warning_str,
        "storage_tips":              tips,
        "ideal_temp_range":          list(crop_data["ideal_temp_range"]),
        "ideal_rh_range":            list(crop_data["ideal_rh_range"]),
        "base_shelf_days":           crop_data["base_shelf_days"],
        "timestamp":                 datetime.utcnow().isoformat() + "Z",
    })


# ================================================================
#  ENTRY POINT
# ================================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "true").lower() == "true",
    )
