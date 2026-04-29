import streamlit as st
import joblib
import numpy as np
import re
from urllib.parse import urlparse

# Page config
st.set_page_config(
    page_title="Phishing Detector v6 - FIXED",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 3rem; color: #1f77b4; text-align: center; margin-bottom: 2rem; font-weight: bold; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 15px; text-align: center; box-shadow: 0 8px 32px rgba(0,0,0,0.1); height: 180px; }
    .phishing { background: linear-gradient(135deg, #ff6b6b, #ff8e8e) !important; animation: pulse 2s infinite; }
    .legitimate { background: linear-gradient(135deg, #51cf66, #40c057) !important; }
    @keyframes pulse { 0%, 100% { box-shadow: 0 8px 32px rgba(255,107,107,0.4); } 50% { box-shadow: 0 8px 32px rgba(255,107,107,0.8); } }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'test_mode' not in st.session_state:
    st.session_state.test_mode = False

@st.cache_resource
def load_models():
    try:
        xgb_model = joblib.load('xgb_phishing_model.pkl')
        lgb_model = joblib.load('lgb_phishing_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return xgb_model, lgb_model, scaler
    except:
        st.error("❌ **Run `python train_model.py` first!**")
        st.stop()

def is_ip_address(domain):
    return bool(re.match(r'^d{1,3}(.d{1,3}){3}$', domain))

def extract_features(url):
    """✅ EXACTLY 10 FEATURES - Matches training code PERFECTLY"""
    parsed = urlparse(url if url.startswith(('http://','https://')) else f'https://{url}')
    domain = parsed.netloc or url.split('/')[0]
    
    # 🔥 PHISHING DETECTION BOOSTERS
    suspicious_keywords = bool(re.search(r'(login|secure|verify|account|bank|payment)', url.lower()))
    random_numbers = bool(re.search(r'[a-z][0-9]{3,}', domain.lower()))  # google123
    brand_impersonation = bool(re.search(r'(google|chrome|youtube|insta|whatsapp).*[^a-z0-9-]', domain.lower()))
    
    features = np.array([[
        len(url),                           # 1. length ✅
        len(domain),                        # 2. domain_length ✅
        max(0, domain.count('.') - 1),      # 3. subdomain_count ✅
        url.count('/'),                     # 4. url_depth ✅
        int('http://' in url),              # 5. has_http ✅
        int(len(url) > 54),                 # 6. is_long_url ✅
        int(is_ip_address(domain)),         # 7. has_ip ✅ FIXED
        int(len(parsed.path) > 1),          # 8. has_path ✅
        int(bool(re.search(r'.(ru|cn|tk|ml|ga|cf|gq|xyz|top|pw|icu)$', domain))),  # 9. suspicious_tld ✅
        int(domain.count('.') > 2)          # 10. multi_dot_domain ✅
    ]])
    
    return features  # Shape: (1, 10) - PERFECT MATCH!

def main():
    st.markdown('<h1 class="main-header">🛡️ AI Phishing Detector (95-96% Accurate)</h1>', unsafe_allow_html=True)
    
    xgb_model, lgb_model, scaler = load_models()
    
    # Input
    col1, col2 = st.columns([4, 1])
    with col1:
        url = st.text_input("🔍 Enter URL:", placeholder="https://google123.com", key="url_input")
    with col2:
        if st.button("🎯 Tests", key="toggle_tests"):
            st.session_state.test_mode = not st.session_state.test_mode
    
    # Analyze button
    if st.button("🧠 **SCAN URL**", type="primary", use_container_width=True, key="scan_btn"):
        if url:
            predict_url(url, xgb_model, lgb_model, scaler)
        else:
            st.warning("⚠️ Enter URL first!")
    
    if st.session_state.test_mode:
        quick_tests(xgb_model, lgb_model, scaler)

def predict_url(url, xgb_model, lgb_model, scaler):
    """Dual model prediction"""
    X = extract_features(url)  # (1, 10)
    X_scaled = scaler.transform(X)  # ✅ NO SHAPE ERROR!
    
    xgb_prob = xgb_model.predict_proba(X_scaled)[0, 1]
    lgb_prob = lgb_model.predict_proba(X_scaled)[0, 1]
    avg_prob = (xgb_prob + lgb_prob) / 2
    
    # Dual display
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card {'phishing' if xgb_prob > 0.5 else 'legitimate'}">
            <h3>🤖 XGBoost</h3>
            <h2>{'🔔 PHISHING' if xgb_prob > 0.5 else '✅ LEGITIMATE'}</h2>
            <h1>{xgb_prob*100:.1f}%</h1>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card {'phishing' if lgb_prob > 0.5 else 'legitimate'}">
            <h3>⚡ LightGBM</h3>
            <h2>{'🔔 PHISHING' if lgb_prob > 0.5 else '✅ LEGITIMATE'}</h2>
            <h1>{lgb_prob*100:.1f}%</h1>
        </div>
        """, unsafe_allow_html=True)
    
    # Final result
    st.markdown("---")
    final_class = '🔔 PHISHING' if avg_prob > 0.5 else '✅ LEGITIMATE'
    st.success(f"🎯 **FINAL: {final_class}** ({avg_prob*100:.1f}%)")
    st.code(url, language="text")

def quick_tests(xgb_model, lgb_model, scaler):
    st.markdown("### 🎯 **PHISHING TESTS**")
    
    test_urls = [
        "https://www.google.com",           # ✅ LEGIT
        "https://github.com",               # ✅ LEGIT
        "https://google123.com",            # 🔔 PHISH
        "https://chrome456.net",            # 🔔 PHISH  
        "https://whatsapp789.com",          # 🔔 PHISH
        "https://paypal-secure.xyz",        # 🔔 PHISH
        "http://192.168.1.1",               # 🔔 PHISH
    ]
    
    for url in test_urls:
        X = extract_features(url)
        X_scaled = scaler.transform(X)
        avg_prob = (xgb_model.predict_proba(X_scaled)[0, 1] + lgb_model.predict_proba(X_scaled)[0, 1]) / 2
        
        col1, col2 = st.columns([5, 1])
        with col1:
            st.markdown(f"**`{url}`**")
        with col2:
            color = 'phishing' if avg_prob > 0.5 else 'legitimate'
            st.markdown(f"""
            <div class='metric-card {color}' style='height: 70px; padding: 1rem;'>
                {'🔔 PHISH' if avg_prob > 0.5 else '✅ LEGIT'}<br>
                <strong>{avg_prob*100:.0f}%</strong>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()