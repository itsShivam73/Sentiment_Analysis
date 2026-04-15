"""
=============================================================
 Sentiment Analysis — Streamlit Frontend UI
=============================================================
 Connects to FastAPI backend at http://localhost:8000
 Sends text → Gets sentiment prediction → Displays result
=============================================================
"""

# ── Streamlit & UI ────────────────────────────────────────
import streamlit as st    # Main UI framework

# ── HTTP Request to FastAPI ───────────────────────────────
import requests           # To call FastAPI /predict endpoint

# ── Data & Utilities ──────────────────────────────────────
import time               # For displaying inference time
import json               # For handling API response


# =============================================================
#  Page Configuration
#  Must be the FIRST Streamlit command in the file
# =============================================================

st.set_page_config(
    page_title = "Sentiment Analyzer",   # Browser tab title
    page_icon  = "🎭",                   # Browser tab icon
    layout     = "centered",             # Center the content
)


# =============================================================
#  FastAPI Backend URL
#  Change this if FastAPI is running on a different port
# =============================================================

API_URL = "http://localhost:8000/predict"


# =============================================================
#  Custom CSS Styling
#  Makes the UI look clean and professional
# =============================================================

st.markdown("""
    <style>
        /* Main background */
        .main {
            background-color: #f8f9fa;
        }

        /* Title styling */
        .title {
            text-align: center;
            color: #1a237e;
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }

        /* Subtitle styling */
        .subtitle {
            text-align: center;
            color: #546e7a;
            font-size: 1rem;
            margin-bottom: 2rem;
        }

        /* Positive result card */
        .positive-card {
            background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
            border-left: 6px solid #2e7d32;
            border-radius: 12px;
            padding: 20px 25px;
            margin-top: 20px;
        }

        /* Negative result card */
        .negative-card {
            background: linear-gradient(135deg, #fce4ec, #f8bbd0);
            border-left: 6px solid #c62828;
            border-radius: 12px;
            padding: 20px 25px;
            margin-top: 20px;
        }

        /* Sentiment label text */
        .sentiment-label {
            font-size: 1.8rem;
            font-weight: 800;
            margin-bottom: 5px;
        }

        /* Confidence & speed info */
        .meta-info {
            font-size: 0.9rem;
            color: #555;
            margin-top: 8px;
        }

        /* History table */
        .history-item {
            background: white;
            border-radius: 8px;
            padding: 10px 15px;
            margin-bottom: 8px;
            border: 1px solid #e0e0e0;
        }

        /* Footer */
        .footer {
            text-align: center;
            color: #90a4ae;
            font-size: 0.8rem;
            margin-top: 3rem;
        }
    </style>
""", unsafe_allow_html=True)


# =============================================================
#  Session State Initialization
#  Session state persists data across Streamlit reruns
#  Without this, history would reset on every interaction
# =============================================================

if "history" not in st.session_state:
    # Stores last 5 predictions for history display
    st.session_state.history = []


# =============================================================
#  Header Section
# =============================================================

st.markdown('<p class="title">🎭 Sentiment Analyzer</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Powered by BERT + LoRA | Fine-tuned on IMDb & Amazon Reviews</p>',
    unsafe_allow_html=True
)

# Horizontal divider
st.divider()


# =============================================================
#  Model Info Sidebar
#  Shows model details in the left sidebar
# =============================================================

with st.sidebar:
    st.header("📊 Model Info")

    # Display model metrics
    st.metric("Model",    "BERT-base-cased + LoRA")
    st.metric("Accuracy", "89.64%")
    st.metric("F1 Score", "0.8964")
    st.metric("ROC AUC",  "0.9638")

    st.divider()

    # Dataset info
    st.header("📦 Dataset")
    st.write("**IMDb Reviews** — 25,000 samples")
    st.write("**Amazon Reviews** — 25,000 samples")
    st.write("**Total** — 50,000 samples")

    st.divider()

    # API health check
    st.header("🔌 API Status")
    try:
        # Call health endpoint to check if FastAPI is running
        health = requests.get("http://localhost:8000/health", timeout=2)
        if health.status_code == 200:
            st.success("✅ API Connected")
        else:
            st.error("❌ API Error")
    except:
        # If API is not running, show warning
        st.warning("⚠️ API not reachable. Make sure FastAPI is running.")


# =============================================================
#  Main Input Section
# =============================================================

st.subheader("✍️ Enter Text for Analysis")

# Text area for user input
# height=150 gives enough space for multi-line reviews
user_input = st.text_area(
    label       = "Type or paste your review here:",
    placeholder = "e.g. This product is absolutely amazing! Highly recommend it.",
    height      = 150,
    max_chars   = 1000,     # Limit to 1000 characters
    label_visibility = "collapsed"
)

# Character counter below text area
if user_input:
    st.caption(f"Character count: {len(user_input)} / 1000")

# Spacing
st.write("")

# Predict button — centered using columns
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_clicked = st.button(
        "🔍 Analyze Sentiment",
        use_container_width = True,
        type = "primary"         # Makes button blue/highlighted
    )


# =============================================================
#  Prediction Logic
#  Runs when user clicks the Analyze button
# =============================================================

if predict_clicked:

    # Validate input — don't send empty text to API
    if not user_input.strip():
        st.warning("⚠️ Please enter some text before analyzing.")

    else:
        # Show loading spinner while API processes request
        with st.spinner("Analyzing sentiment..."):
            try:
                # Send POST request to FastAPI /predict endpoint
                # json= automatically sets Content-Type: application/json
                response = requests.post(
                    API_URL,
                    json    = {"text": user_input},
                    timeout = 30     # Wait up to 30 seconds
                )

                # Check if API returned success status (200 OK)
                if response.status_code == 200:

                    # Parse JSON response
                    result = response.json()

                    sentiment    = result["sentiment"]      # POSITIVE or NEGATIVE
                    confidence   = result["confidence"]     # 0.0 to 1.0
                    infer_time   = result["inference_time_ms"]  # milliseconds

                    # Display result card based on sentiment
                    if sentiment == "POSITIVE":
                        st.markdown(f"""
                            <div class="positive-card">
                                <div class="sentiment-label">✅ POSITIVE</div>
                                <div class="meta-info">
                                    Confidence: <strong>{confidence*100:.1f}%</strong> &nbsp;|&nbsp;
                                    Inference Time: <strong>{infer_time:.1f} ms</strong>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)

                    else:
                        st.markdown(f"""
                            <div class="negative-card">
                                <div class="sentiment-label">❌ NEGATIVE</div>
                                <div class="meta-info">
                                    Confidence: <strong>{confidence*100:.1f}%</strong> &nbsp;|&nbsp;
                                    Inference Time: <strong>{infer_time:.1f} ms</strong>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)

                    # Confidence progress bar
                    st.write("")
                    st.write("**Confidence Score:**")
                    st.progress(confidence)

                    # Add to prediction history (keep last 5 only)
                    st.session_state.history.insert(0, {
                        "text"      : user_input[:60] + "..." if len(user_input) > 60 else user_input,
                        "sentiment" : sentiment,
                        "confidence": confidence
                    })
                    # Keep only last 5 predictions
                    st.session_state.history = st.session_state.history[:5]

                else:
                    # API returned an error
                    error_detail = response.json().get("detail", "Unknown error")
                    st.error(f"❌ API Error: {error_detail}")

            except requests.exceptions.ConnectionError:
                # FastAPI server is not running
                st.error("❌ Cannot connect to API. Make sure FastAPI is running on port 8000.")

            except requests.exceptions.Timeout:
                # Request took too long
                st.error("❌ Request timed out. The model might be loading, please try again.")

            except Exception as e:
                # Any other unexpected error
                st.error(f"❌ Unexpected error: {str(e)}")


# =============================================================
#  Example Texts Section
#  Helps users quickly test the model
# =============================================================

st.divider()
st.subheader("💡 Try These Examples")

# Define example texts
examples = [
    "This movie was absolutely incredible! The acting was superb and the story kept me on the edge of my seat.",
    "Terrible product. Broke after one day. Complete waste of money. Would not recommend to anyone.",
    "The package arrived on time and the product works as described. Pretty satisfied overall.",
]

# Create one button per example
for i, example in enumerate(examples):
    if st.button(f"Example {i+1}: {example[:50]}...", key=f"example_{i}"):
        # When example clicked — show it in a code block
        st.code(example)
        st.info("👆 Copy this text, paste it above and click Analyze!")


# =============================================================
#  Prediction History Section
#  Shows last 5 predictions made in this session
# =============================================================

if st.session_state.history:
    st.divider()
    st.subheader("📜 Recent Predictions")

    for item in st.session_state.history:
        # Choose emoji based on sentiment
        emoji = "✅" if item["sentiment"] == "POSITIVE" else "❌"
        color = "#2e7d32" if item["sentiment"] == "POSITIVE" else "#c62828"

        st.markdown(f"""
            <div class="history-item">
                <span style="color:{color}; font-weight:bold;">{emoji} {item["sentiment"]}</span>
                &nbsp;|&nbsp;
                <span style="color:#555;">Confidence: {item["confidence"]*100:.1f}%</span>
                <br>
                <small style="color:#777;">{item["text"]}</small>
            </div>
        """, unsafe_allow_html=True)

    # Button to clear history
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()     # Refresh the page to show cleared history


# =============================================================
#  Footer
# =============================================================

st.markdown("""
    <div class="footer">
        Built with ❤️ using BERT + LoRA + FastAPI + Streamlit<br>
        IMDb & Amazon Reviews Dataset | Kaggle T4 GPU Training
    </div>
""", unsafe_allow_html=True)
