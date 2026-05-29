import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

st.set_page_config(
    page_title="AI Scam Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# inject custom CSS
_CSS_PATH = os.path.join(os.path.dirname(__file__), "styles", "custom.css")
with open(_CSS_PATH, encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

from src.models.classifier import model_exists, get_classifier
from src.explainability.shap_explainer import get_top_shap_features
from src.explainability.pattern_flags import detect_flags
from src.url_analyzer import analyze_text_urls
from app.components.gauge import make_gauge, make_shap_bar
from app.components.highlights import highlight_text
from app.components.explanation_card import render_pattern_flags, render_url_risks

# ── Example texts ──────────────────────────────────────────────
EXAMPLES = {
    "💀 SMS Phishing": (
        "URGENT: Your bank account has been suspended due to suspicious activity. "
        "Click http://bit.ly/3xSecure to verify your identity within 24 hours "
        "or your account will be permanently closed. Act NOW!"
    ),
    "🎁 Prize Scam": (
        "Congratulations! You've been selected as our lucky winner. "
        "Claim your $5,000 Amazon gift card reward NOW. "
        "Send your details to prizes@claim-reward.xyz. Limited time offer!"
    ),
    "💳 Crypto Request": (
        "Hello, this is Microsoft Support. We detected a virus on your PC. "
        "To fix it immediately, purchase $200 in Bitcoin and send to our secure wallet. "
        "Call us back at 1-800-555-0199."
    ),
    "✅ Normal SMS": (
        "Hey! Are we still on for lunch tomorrow at noon? "
        "Let me know if you want to change the spot."
    ),
    "📦 Legit Notification": (
        "Your Amazon order #112-3456789 has shipped. "
        "Expected delivery: Thursday, June 5. Track at amazon.com/orders."
    ),
}

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 AI Scam Detector")
    st.markdown("---")
    st.markdown("### Try an example")
    selected_example = None
    for label, text in EXAMPLES.items():
        if st.button(label, use_container_width=True, key=f"ex_{label}"):
            selected_example = text

    st.markdown("---")
    st.markdown("### How it works")
    st.markdown(
        """
        1. **XGBoost** classifier trained on 5,000+ SMS & email samples
        2. **SHAP** explains which words drove the prediction
        3. **Pattern rules** flag known scam tactics
        4. **URL analyzer** inspects links for risk signals
        """
    )
    st.markdown("---")
    st.markdown(
        '<div style="color:#4b5563;font-size:0.78rem">'
        "Model: XGBoost + TF-IDF (10k features)<br>"
        "Dataset: SMS Spam Collection + Phishing Email<br>"
        "Explainability: SHAP TreeExplainer"
        "</div>",
        unsafe_allow_html=True,
    )

# ── Main layout ────────────────────────────────────────────────
st.markdown('<div class="hero-title">AI Scam Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Paste any SMS, email, or message to detect scams — with explainable AI</div>',
    unsafe_allow_html=True,
)

if not model_exists():
    st.markdown(
        '<div class="train-banner">'
        "⚙️ <strong>Model not trained yet.</strong><br>"
        "Run the following command once to train the model:<br><br>"
        "<code>python src/models/train.py</code><br><br>"
        "This will download the datasets automatically and save the model to <code>models/</code>."
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# load model (cached)
@st.cache_resource(show_spinner="Loading model...")
def _load_clf():
    return get_classifier()

clf = _load_clf()

# ── Input area ────────────────────────────────────────────────
input_text = st.session_state.get("input_text", "")
if selected_example:
    input_text = selected_example
    st.session_state["input_text"] = input_text

user_input = st.text_area(
    "Paste your message here",
    value=input_text,
    height=160,
    placeholder="e.g. URGENT: Your account has been suspended...",
    key="input_text",
    label_visibility="collapsed",
)

analyze_clicked = st.button("🔍  Analyze Message", use_container_width=False)

if not (analyze_clicked or selected_example) or not user_input.strip():
    st.stop()

# ── Analysis ──────────────────────────────────────────────────
with st.spinner("Analyzing..."):
    result = clf.predict(user_input)
    shap_features = get_top_shap_features(clf, result, top_n=12)
    flags = detect_flags(user_input)
    url_risks = analyze_text_urls(user_input)

prob = result["scam_probability"]

# ── Results layout ────────────────────────────────────────────
st.markdown("---")
col_gauge, col_flags = st.columns([1, 1.6], gap="large")

with col_gauge:
    st.markdown('<div class="card-title">Scam Probability</div>', unsafe_allow_html=True)
    st.plotly_chart(make_gauge(prob), use_container_width=True, config={"displayModeBar": False})

with col_flags:
    st.markdown('<div class="card-title">Why Flagged</div>', unsafe_allow_html=True)
    render_pattern_flags(flags)

st.markdown("---")

# SHAP
st.markdown('<div class="card-title">SHAP Word Importance</div>', unsafe_allow_html=True)
st.markdown(
    '<div style="color:#64748b;font-size:0.82rem;margin-bottom:0.5rem">'
    "Red bars → push toward SCAM &nbsp;|&nbsp; Green bars → push toward SAFE"
    "</div>",
    unsafe_allow_html=True,
)
st.plotly_chart(make_shap_bar(shap_features), use_container_width=True, config={"displayModeBar": False})

st.markdown("---")

# Highlighted text
st.markdown('<div class="card-title">Text Analysis</div>', unsafe_allow_html=True)
highlighted = highlight_text(user_input, flags)
st.markdown(highlighted, unsafe_allow_html=True)

# URL section
if url_risks:
    st.markdown("---")
    render_url_risks(url_risks)
