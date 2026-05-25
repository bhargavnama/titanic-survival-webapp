import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import plotly.graph_objects as go
import os
import joblib
import warnings

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

# Set page configuration for a premium dashboard feel
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for the AI SaaS dashboard aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

    /* Global Typography & Background settings */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title and Subtitle styling */
    .hero-title {
        background: linear-gradient(135deg, #ff4e50, #f9d423);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 0.1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.15);
    }
    .hero-subtitle {
        color: #6b7280;
        font-size: 1.15rem;
        font-weight: 400;
        margin-bottom: 1.5rem;
    }
    
    /* Custom glassmorphism cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(8px);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
    }
    
    /* Dark mode adjustments for glass cards when in dark theme */
    @media (prefers-color-scheme: dark) {
        .glass-card {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .hero-subtitle {
            color: #9ca3af;
        }
    }
    
    /* Metric Card Styling */
    .metric-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 1rem;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        text-align: center;
    }
    
    .metric-lbl {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b949e;
        margin-bottom: 0.25rem;
    }
    
    .metric-val {
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }

    /* Style the main predict button */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #6366f1, #3b82f6);
        color: white;
        border: none;
        padding: 0.75rem 2.5rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 1.1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #4f46e5, #2563eb);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
    }
    
    div.stButton > button:first-child:active {
        transform: translateY(0px);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Task 5: Load Trained Model & Scaler -----------------
# Cache the model to ensure fast load times and avoid reloading on every page interaction.
@st.cache_resource
def load_ann_model():
    model_path = os.path.join(os.path.dirname(__file__), "my_ann_model.h5")
    if not os.path.exists(model_path):
        st.error(f"⚠️ Model file '{model_path}' not found! Please place the file in the project folder.")
        return None
    try:
        # Load the model with TensorFlow
        model = tf.keras.models.load_model(model_path, compile=False)
        return model
    except Exception as e:
        st.error(f"Error loading Keras model: {e}")
        return None

# Cache the scaler loading
@st.cache_resource
def load_scaler():
    scaler_path = os.path.join(os.path.dirname(__file__), "my_scaler.joblib")
    if not os.path.exists(scaler_path):
        fallback_path = os.path.join(os.path.dirname(__file__), "myscaler.joblib")
        if os.path.exists(fallback_path):
            scaler_path = fallback_path
        else:
            st.error(f"⚠️ Scaler file '{scaler_path}' not found! Please place the file in the project folder.")
            return None
    try:
        # Load the joblib scaler
        scaler = joblib.load(scaler_path)
        return scaler
    except Exception as e:
        st.error(f"Error loading scaler: {e}")
        return None

# Load resources
model = load_ann_model()
scaler = load_scaler()

# ----------------- Task 4: Data Preprocessing -----------------
def preprocess_input(pclass: float, fare: float, age: float) -> np.ndarray:
    """
    Applies MinMaxScaler to inputs using the loaded joblib scaler.
    The scaler expects inputs in the order: ['Age', 'Fare', 'Pclass']
    """
    if scaler is None:
        # Fallback if scaler fails to load
        age_scaled = (age - 0.75) / 69.75
        fare_scaled = (fare - 0.0) / 512.3292
        pclass_scaled = (pclass - 1.0) / 2.0
        return np.array([[age_scaled, fare_scaled, pclass_scaled]], dtype=np.float32)
        
    # Construct DataFrame with matching feature names in exact order
    input_df = pd.DataFrame([[age, fare, pclass]], columns=['Age', 'Fare', 'Pclass'])
    
    # Scale inputs
    input_array = scaler.transform(input_df)
    return input_array

# ----------------- SECTION 1 & 2: Sidebar & Header Area -----------------
# with st.sidebar:
#     st.image("https://img.icons8.com/clouds/200/titanic.png", width=120)
#     st.title("Inference Engine Config")
#     st.markdown("""
#     This mini AI SaaS dashboard predictions are computed in real-time by a deep feedforward **Artificial Neural Network (ANN)** built with **TensorFlow / Keras**.
#     """)
#     st.divider()
#     st.markdown("### Model Properties")
#     st.metric(label="Model Architecture", value="3-Layer MLP")
#     st.metric(label="Input Dimension", value="3 Features")
#     st.metric(label="Inference Library", value=f"TensorFlow {tf.__version__}")
#     st.divider()
#     st.caption("Developed for College Portfolios & Resume Projects")

# Main Page Layout
st.markdown('<h1 class="hero-title">🚢 Titanic Survival Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Deep Learning Based Passenger Survival Prediction & Risk Assessment Engine</p>', unsafe_allow_html=True)

st.markdown("""
<div class="glass-card">
    <h4>Project Overview</h4>
    <p>
        This platform deploys a pre-trained Keras Deep Neural Network (ANN) model to predict passenger survival probability. 
        By inputting demographic and ticketing parameters (Passenger Class, Age, and Fare), the system normalizes the data 
        and runs a forward pass through the hidden layers to compute real-time risk evaluation.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ----------------- SECTION 3: Passenger Input Form -----------------
st.markdown("### 📋 Enter Passenger Demographics")

# Arrange input form inside responsive columns
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("##### Ticket Class")
    pclass_str = st.selectbox(
        "Select the travel class (Pclass)",
        options=["1st Class (Upper)", "2nd Class (Middle)", "3rd Class (Lower)"],
        index=0,
        help="Socio-economic class indicator. 1st = Upper Class; 2nd = Middle Class; 3rd = Lower Class."
    )
    # Map selection to Pclass integer value
    pclass_mapping = {
        "1st Class (Upper)": 1.0,
        "2nd Class (Middle)": 2.0,
        "3rd Class (Lower)": 3.0
    }
    pclass = pclass_mapping[pclass_str]

with col2:
    st.markdown("##### Age")
    age = st.slider(
        "Select age in years",
        min_value=1.0,
        max_value=80.0,
        value=30.0,
        step=1.0,
        help="Age is fractional if less than 1. Age estimation is in the form of xx.5."
    )

with col3:
    st.markdown("##### Passenger Fare")
    fare = st.number_input(
        "Enter ticket price (in GBP)",
        min_value=0.0,
        max_value=600.0,
        value=32.20,
        step=0.01,
        help="Passenger fare (cost of the ticket). Mean fare in training is approx 32.20 GBP."
    )

# Visual feedback of validation
if fare < 0:
    st.warning("Fare cannot be negative. Please enter a valid number.")

# Preprocessing Explanation Expander
with st.expander("🔍 Show Data Preprocessing Steps"):
    st.markdown(r"""
    1. **Feature Permutation & Construction**: Inputs are assembled in the order `[Age, Fare, Pclass]` as expected by `my_scaler.joblib`.
    2. **MinMax Scaling**: Features are scaled to a $[0, 1]$ range using values from the training cohort:
       - $Age_{scaled} = \frac{Age - 0.75}{69.75}$
       - $Fare_{scaled} = \frac{Fare - 0.0}{512.3292}$
       - $Pclass_{scaled} = \frac{Pclass - 1.0}{2.0}$
    3. **Tensor Construction**: The scaled features are loaded into a NumPy array of shape `(1, 3)` to run the forward pass in the ANN.
    """)

st.divider()

# ----------------- SECTION 4: Prediction Button -----------------
# Initialize session state for prediction caching
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "last_inputs" not in st.session_state:
    st.session_state.last_inputs = None

current_inputs = {
    "pclass": pclass,
    "fare": fare,
    "age": age
}

# ----------------- SECTION 4: Prediction Button -----------------
predict_btn = st.button("🔮 Predict Survival Probability")

# ----------------- SECTION 5 & 6: Prediction Output Area & Visualizations -----------------
if predict_btn:
    if model is None:
        st.error("Model is not loaded. Cannot run prediction.")
    else:
        with st.spinner("Executing feedforward propagation through ANN layers..."):
            # Preprocess inputs
            preprocessed_data = preprocess_input(pclass, fare, age)
            
            # Predict probability using tensorflow model direct call (faster and thread-safe)
            prediction_prob = float(model(preprocessed_data, training=False)[0][0].numpy())
            
            # Prediction Logic threshold
            survived = prediction_prob > 0.5
            
            # Confidence score calculation
            # Distance from threshold (0.5) mapped to a scale
            confidence_dist = abs(prediction_prob - 0.5) * 2.0
            if confidence_dist >= 0.7:
                confidence_str = "High"
                confidence_color = "#10b981"
            elif confidence_dist >= 0.3:
                confidence_str = "Medium"
                confidence_color = "#f59e0b"
            else:
                confidence_str = "Low"
                confidence_color = "#ef4444"
                
            # Store in session state
            st.session_state.prediction_result = {
                'prediction_prob': prediction_prob,
                'survived': survived,
                'confidence_str': confidence_str,
                'confidence_color': confidence_color
            }
            st.session_state.last_inputs = current_inputs

# Check if inputs have changed since last prediction
inputs_changed = False
if st.session_state.prediction_result is not None and st.session_state.last_inputs is not None:
    if st.session_state.last_inputs != current_inputs:
        inputs_changed = True

# Display Prediction Output Area & Visualizations if cached in session state
if st.session_state.prediction_result is not None:
    res = st.session_state.prediction_result
    prediction_prob = res['prediction_prob']
    survived = res['survived']
    confidence_str = res['confidence_str']
    confidence_color = res['confidence_color']
    
    if inputs_changed:
        st.warning("⚠️ Demographics changed. Click 'Predict Survival Probability' to update results.")

    # Results header
    st.markdown("### 📊 Prediction & Inference Analysis")
    
    # Display Prediction Result Card and Columns
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        if survived:
            st.success("✅ Passenger Likely Survived")
            alert_text = (
                f"The Deep Learning model predicts with **{prediction_prob * 100:.2f}%** probability "
                f"that this passenger survived the Titanic crash. Historically, passengers with similar "
                f"characteristics (higher class / premium fares / children) had prioritized evacuation access."
            )
            st.info(alert_text)
        else:
            st.error("❌ Passenger Likely Did Not Survive")
            alert_text = (
                f"The Deep Learning model predicts with **{(1 - prediction_prob) * 100:.2f}%** probability "
                f"that this passenger did not survive the disaster (survival probability of **{prediction_prob * 100:.2f}%**). "
                f"Historically, low class tickets and older adults had restricted access to lifeboats."
            )
            st.warning(alert_text)
        
        # Metric cards in columns
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-lbl">Survival Probability</div>
                <div class="metric-val" style="color: {'#10b981' if survived else '#ef4444'}">{prediction_prob * 100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-lbl">Confidence Score</div>
                <div class="metric-val" style="color: {confidence_color}">{confidence_str}</div>
            </div>
            """, unsafe_allow_html=True)
            
    with res_col2:
        # Gauge chart visualization using Plotly
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction_prob * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Survival Probability (%)", 'font': {'size': 18, 'family': 'Outfit'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#6366f1"},
                'bgcolor': "rgba(0,0,0,0.05)",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.2)'},
                    {'range': [50, 100], 'color': 'rgba(16, 185, 129, 0.2)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': "#6366f1", 'family': "Outfit"},
            height=250,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)


st.divider()
