"""
app/main.py  —  Thrift Item Pricer
===================================
Streamlit front-end that combines:
  A. GradientBoosting ML model (trained in data/generate_dataset.py)
  B. Claude Vision + text AI (image analysis + listing generation)
  C. Price estimate + listing draft output

Run:
    streamlit run app/main.py
"""

import os, sys, json, re, pickle, base64, textwrap
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "models" / "pricer_model.pkl"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ThriftPrice AI",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: #0d0d0d;
    color: #f0ece4;
}

/* Header strip */
.header-strip {
    background: linear-gradient(135deg, #ff6b35 0%, #f7c59f 100%);
    padding: 2rem 2.5rem 1.5rem;
    border-radius: 0 0 24px 24px;
    margin-bottom: 2rem;
}
.header-strip h1 {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.8rem;
    color: #0d0d0d;
    margin: 0;
    letter-spacing: -1px;
}
.header-strip p {
    color: #2a1a0e;
    font-size: 1.05rem;
    margin: 0.3rem 0 0;
    opacity: 0.8;
}

/* Cards */
.card {
    background: #1a1a1a;
    border: 1px solid #2e2e2e;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* Price display */
.price-box {
    background: linear-gradient(135deg, #ff6b35, #ff9a5c);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 1rem 0;
}
.price-box .amount {
    font-family: 'Syne', sans-serif;
    font-size: 3.5rem;
    font-weight: 800;
    color: #0d0d0d;
    line-height: 1;
}
.price-box .range {
    font-family: 'DM Mono', monospace;
    font-size: 0.9rem;
    color: #2a1a0e;
    margin-top: 0.5rem;
    opacity: 0.8;
}
.price-box .label {
    font-size: 0.8rem;
    font-weight: 500;
    color: #2a1a0e;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.5rem;
}

/* Feature chips */
.chip {
    display: inline-block;
    background: #ff6b35;
    color: #0d0d0d;
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 0.2rem;
    font-family: 'DM Mono', monospace;
}
.chip-neutral {
    background: #2e2e2e;
    color: #f0ece4;
}

/* Section headers */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #ff6b35;
    margin-bottom: 0.75rem;
}

/* Model badge */
.model-badge {
    background: #1a1a1a;
    border: 1px solid #2e2e2e;
    border-radius: 12px;
    padding: 1rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #888;
}
.model-badge span { color: #f0ece4; }

/* Listing box */
.listing-text {
    background: #111;
    border: 1px solid #2e2e2e;
    border-left: 3px solid #ff6b35;
    border-radius: 8px;
    padding: 1.25rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    line-height: 1.6;
    color: #d0ccc5;
    white-space: pre-wrap;
}

/* Streamlit overrides */
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stCheckbox"] label,
div[data-testid="stFileUploader"] label {
    color: #f0ece4 !important;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
}
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] input {
    background: #1a1a1a !important;
    color: #f0ece4 !important;
    border-color: #2e2e2e !important;
}
.stButton > button {
    background: #ff6b35 !important;
    color: #0d0d0d !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    font-size: 1rem !important;
    width: 100%;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }
.stTextArea textarea {
    background: #1a1a1a !important;
    color: #f0ece4 !important;
    border-color: #2e2e2e !important;
    font-family: 'DM Sans', sans-serif;
}
div[data-testid="stFileUploader"] {
    background: #1a1a1a;
    border: 1px dashed #2e2e2e;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

meta = load_model()
model        = meta["model"]
CATEGORIES   = meta["categories"]
BRANDS       = meta["brands"]
CONDITIONS   = meta["conditions"]
SIZES        = meta["sizes"]
TEST_MAE     = meta["test_mae_usd"]
TEST_R2      = meta["test_r2"]
MODEL_NAME   = meta["model_name"]
ALL_MODELS   = meta["all_models"]

# ── Helper: call Claude API ───────────────────────────────────────────────────
def call_claude(messages: list, system: str = "", max_tokens: int = 1000) -> str:
    """Call Claude claude-sonnet-4-20250514 via the Anthropic messages API."""
    import urllib.request
    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    return data["content"][0]["text"]


def image_to_b64(pil_img: Image.Image, max_size: int = 1024) -> str:
    """Resize + encode a PIL image to base64 JPEG."""
    pil_img.thumbnail((max_size, max_size))
    buf = BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


# ── AI: analyse photo ─────────────────────────────────────────────────────────
def analyze_image(pil_img: Image.Image, user_description: str = "") -> dict:
    """
    Send image to Claude Vision. Returns a dict with extracted fields:
      category, brand, condition, detected_features, summary
    """
    b64 = image_to_b64(pil_img)
    extra = f" The seller also wrote: \"{user_description}\"." if user_description.strip() else ""
    prompt = textwrap.dedent(f"""
        You are an expert thrift-store buyer and resale pricing analyst.
        Analyse this photo of a second-hand item for sale.{extra}

        Respond ONLY with a JSON object (no markdown, no explanation) with these exact keys:
        {{
          "category": one of ["Clothing","Electronics","Shoes","Bags","Books","Home & Kitchen"],
          "brand": "best guess brand name or 'Unknown'",
          "condition": one of ["Like New","Excellent","Good","Fair","Poor"],
          "detected_features": ["list","of","notable","details","visible"],
          "summary": "2-sentence human-readable description of the item",
          "confidence": "High|Medium|Low"
        }}
    """).strip()

    msg = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64",
                                     "media_type": "image/jpeg",
                                     "data": b64}},
        {"type": "text", "text": prompt},
    ]}]
    raw = call_claude(msg, max_tokens=500)
    # strip any accidental markdown fences
    raw = re.sub(r"```json|```", "", raw).strip()
    return json.loads(raw)


# ── AI: generate listing + explanation ────────────────────────────────────────
def generate_listing(item_info: dict, predicted_price: float,
                     low: float, high: float) -> str:
    """Ask Claude to write a resale listing and pricing rationale."""
    system = (
        "You are a professional resale copywriter who specialises in "
        "thrift and secondhand marketplaces (eBay, Poshmark, Depop, Mercari). "
        "Write compelling, honest, concise listings that convert browsers to buyers."
    )
    prompt = textwrap.dedent(f"""
        Write a resale marketplace listing for this item and explain the pricing.

        ITEM DETAILS:
        - Category: {item_info['category']}
        - Brand: {item_info['brand']}
        - Condition: {item_info['condition']}
        - Extra details: {', '.join(item_info.get('detected_features', []))}
        - Description: {item_info.get('summary', '')}

        PRICING (from our ML model):
        - Suggested price: ${predicted_price:.2f}
        - Fair range: ${low:.2f} – ${high:.2f}

        WRITE:
        1. LISTING TITLE (max 80 chars, keyword-rich)
        2. LISTING DESCRIPTION (3–5 sentences, persuasive but honest)
        3. PRICING RATIONALE (2–3 sentences explaining why this price makes sense
           given the brand, condition, and market)

        Format with those three labelled sections. Plain text, no markdown symbols.
    """).strip()

    return call_claude(
        [{"role": "user", "content": prompt}],
        system=system,
        max_tokens=600,
    )


# ── ML prediction ─────────────────────────────────────────────────────────────
def predict_price(category, brand, condition, age_years,
                  num_photos, seller_feedback, free_shipping, size):
    row = pd.DataFrame([{
        "category": category, "brand": brand, "condition": condition,
        "size": size, "age_years": age_years, "num_photos": num_photos,
        "seller_feedback": seller_feedback, "free_shipping": int(free_shipping),
    }])
    log_pred = model.predict(row)[0]
    price = float(np.expm1(log_pred))
    low   = price * 0.80
    high  = price * 1.20
    return round(price, 2), round(low, 2), round(high, 2)


# ═══════════════════════════════════════════════════════════════════════════════
#  UI
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="header-strip">
  <h1>🏷️ ThriftPrice AI</h1>
  <p>Upload a photo, fill in a few details, and get an AI-powered resale price + ready-to-post listing.</p>
</div>
""", unsafe_allow_html=True)

# ── API key ───────────────────────────────────────────────────────────────────
with st.expander("⚙️  Enter your Anthropic API key", expanded=False):
    api_key = st.text_input("Anthropic API Key", type="password",
                             placeholder="sk-ant-...",
                             help="Required for AI image analysis and listing generation.")
    if api_key:
        os.environ["ANTHROPIC_API_KEY"] = api_key

# ── Two-column layout ─────────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="section-label">Step 1 — Item Details</div>',
                unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a photo (optional but recommended)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Claude Vision will auto-detect category, brand, and condition.")

    pil_img = None
    if uploaded_file:
        pil_img = Image.open(uploaded_file).convert("RGB")
        st.image(pil_img, use_container_width=True,
                 caption="Your item photo")

    user_desc = st.text_area(
        "Describe the item (optional)",
        placeholder="e.g. 'Levi's 501 jeans, barely worn, size 32x30, no stains'",
        height=80)

    st.divider()
    st.markdown('<div class="section-label">Manual Fields</div>',
                unsafe_allow_html=True)
    st.caption("These are pre-filled after AI analysis — adjust as needed.")

    col_a, col_b = st.columns(2)
    with col_a:
        category  = st.selectbox("Category",  CATEGORIES, index=0)
    with col_b:
        brand_list = BRANDS[category]
        brand     = st.selectbox("Brand", brand_list, index=0)

    col_c, col_d = st.columns(2)
    with col_c:
        condition = st.selectbox("Condition", CONDITIONS, index=2)
    with col_d:
        size      = st.selectbox("Size / Type", SIZES, index=6)

    col_e, col_f = st.columns(2)
    with col_e:
        age_years = st.slider("Age (years)", 0.0, 20.0, 2.0, 0.5)
    with col_f:
        num_photos = st.slider("# of listing photos", 1, 12, 6)

    col_g, col_h = st.columns(2)
    with col_g:
        seller_feedback = st.number_input("Seller feedback score",
                                           0, 5000, 500, 50)
    with col_h:
        free_shipping = st.checkbox("Free shipping?", value=True)

    st.markdown("")
    run_btn = st.button("✦ Price This Item")

# ── Right panel: results ───────────────────────────────────────────────────────
with right:
    st.markdown('<div class="section-label">Step 2 — Results</div>',
                unsafe_allow_html=True)

    if not run_btn:
        st.markdown("""
        <div class="card" style="text-align:center; padding:3rem 1.5rem; color:#555;">
          <div style="font-size:3rem">📦</div>
          <div style="font-family:'DM Mono',monospace; font-size:0.8rem;
                      letter-spacing:2px; margin-top:1rem;">
            FILL IN DETAILS AND CLICK PRICE THIS ITEM
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── If image uploaded and key set: run Vision ─────────────────────────
        ai_result = None
        vision_ran = False

        if pil_img and os.environ.get("ANTHROPIC_API_KEY"):
            with st.spinner("🔍 Analysing photo with Claude Vision …"):
                try:
                    ai_result = analyze_image(pil_img, user_desc)
                    vision_ran = True
                    # Override form fields with AI detections
                    if ai_result["category"] in CATEGORIES:
                        category  = ai_result["category"]
                    if ai_result["brand"] in BRANDS.get(category, []):
                        brand     = ai_result["brand"]
                    if ai_result["condition"] in CONDITIONS:
                        condition = ai_result["condition"]
                except Exception as e:
                    st.warning(f"Vision analysis skipped: {e}")

        elif pil_img and not os.environ.get("ANTHROPIC_API_KEY"):
            st.info("🔑 Add your API key above to enable AI photo analysis.")

        # ── ML price prediction ───────────────────────────────────────────────
        price, low, high = predict_price(
            category, brand, condition, age_years,
            num_photos, seller_feedback, free_shipping, size)

        # ── Price display ─────────────────────────────────────────────────────
        st.markdown(f"""
        <div class="price-box">
          <div class="label">Suggested Listing Price</div>
          <div class="amount">${price:,.2f}</div>
          <div class="range">Fair range: ${low:,.2f} – ${high:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── AI vision summary ─────────────────────────────────────────────────
        if vision_ran and ai_result:
            st.markdown('<div class="section-label">AI Photo Analysis</div>',
                        unsafe_allow_html=True)
            st.markdown(f"""
            <div class="card">
              <div style="font-size:0.9rem; color:#d0ccc5; margin-bottom:0.75rem;">
                {ai_result.get('summary', '')}
              </div>
              <div>
                {''.join(f'<span class="chip">{f}</span>'
                         for f in ai_result.get('detected_features', [])[:6])}
              </div>
              <div style="margin-top:0.75rem;">
                <span class="chip chip-neutral">Confidence: {ai_result.get('confidence','?')}</span>
                <span class="chip chip-neutral">Brand: {ai_result.get('brand','?')}</span>
                <span class="chip chip-neutral">Condition: {ai_result.get('condition','?')}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── What drove this price ─────────────────────────────────────────────
        st.markdown('<div class="section-label">Price Drivers</div>',
                    unsafe_allow_html=True)
        factors = []
        if condition == "Like New":    factors.append(("🟢", "Like New condition"))
        elif condition == "Poor":      factors.append(("🔴", "Poor condition"))
        if age_years < 1:              factors.append(("🟢", "Near-new item"))
        elif age_years > 8:            factors.append(("🔴", "Older item ({}y)".format(int(age_years))))
        if free_shipping:              factors.append(("🟢", "Free shipping included"))
        if num_photos >= 10:           factors.append(("🟢", "Many photos boost trust"))
        if seller_feedback >= 2000:    factors.append(("🟢", "High seller rep"))
        if not factors:
            factors.append(("⚪", "Average across all factors"))
        st.markdown(
            "<div class='card'>" +
            "".join(f"<div style='margin:0.3rem 0; font-size:0.9rem'>{e} {t}</div>"
                    for e, t in factors) +
            "</div>", unsafe_allow_html=True)

        # ── Model stats ───────────────────────────────────────────────────────
        st.markdown(
            f"""<div class="model-badge">
              ML Model: <span>{MODEL_NAME}</span> &nbsp;|&nbsp;
              Test R²: <span>{TEST_R2}</span> &nbsp;|&nbsp;
              MAE: <span>${TEST_MAE}</span> &nbsp;|&nbsp;
              Trained on: <span>3,000 listings</span>
            </div>""",
            unsafe_allow_html=True)

        # ── AI listing generation ─────────────────────────────────────────────
        if os.environ.get("ANTHROPIC_API_KEY"):
            st.markdown("")
            st.markdown('<div class="section-label">AI-Generated Listing Draft</div>',
                        unsafe_allow_html=True)
            item_info = {
                "category": category, "brand": brand, "condition": condition,
                "detected_features": (ai_result or {}).get("detected_features", []),
                "summary": (ai_result or {}).get("summary", user_desc),
            }
            with st.spinner("✍️ Writing your listing with Claude …"):
                try:
                    listing = generate_listing(item_info, price, low, high)
                    st.markdown(
                        f'<div class="listing-text">{listing}</div>',
                        unsafe_allow_html=True)
                    st.download_button("⬇ Download listing as .txt",
                                       data=listing,
                                       file_name="thrift_listing.txt",
                                       mime="text/plain")
                except Exception as e:
                    st.error(f"Listing generation failed: {e}")
        else:
            st.info("🔑 Add your Anthropic API key to generate a listing draft.")

# ── Footer / model comparison ─────────────────────────────────────────────────
with st.expander("📊 Model comparison (training results)"):
    comparison_path = ROOT / "data" / "model_comparison.csv"
    if comparison_path.exists():
        df_cmp = pd.read_csv(comparison_path)
        st.dataframe(df_cmp, use_container_width=True)
        st.caption(
            "CV MAE measured on log-scale prices during 5-fold cross-validation. "
            "Lower is better. GradientBoosting was selected as the final model.")
    for k, v in ALL_MODELS.items():
        st.markdown(f"- **{k}**: CV MAE = `{v['cv_mae']}`")
