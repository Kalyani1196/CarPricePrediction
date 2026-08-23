import streamlit as st
import pandas as pd
import numpy as np
import joblib
from image_features import predict_car_type
from io import BytesIO

# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
st.set_page_config(
    page_title="Car Price Predictor",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ------------------------------------------------
# LIGHT BLUE THEME + FILE UPLOADER FIX
# ------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {background-color:#f8f9fa;color:#0d1b2a!important;}
    h1,h2,h3,h4,h5,h6{color:#003366!important;}
    label,.stMarkdown p,.stTextInput label,.stNumberInput label,
    .stSelectbox label,.stSlider label,.stRadio label,.stMultiSelect label{
        color:#0d1b2a!important;font-weight:600!important;
    }
    .stTabs [data-baseweb="tab"]{
        font-size:18px!important;font-weight:600!important;color:#1b263b!important;
    }
    .stTextInput>div>div>input,.stNumberInput>div>div>input,
    .stSelectbox>div>div>div>input,.stSlider>div>div>div>div{
        background-color:#fff!important;color:#0d1b2a!important;
        border:1px solid #1b263b!important;border-radius:8px!important;
    }
    .stButton>button{
        background-color:#1b263b!important;color:#fff!important;border-radius:8px!important;
        font-weight:600!important;transition:0.3s;
    }
    .stButton>button:hover{background-color:#0d3b66!important;color:#fff!important;}
    hr{border:1px solid #1b263b!important;}
    .predicted-box{
        background-color:#e0f2ff;border:2px solid #003366;border-radius:12px;
        padding:40px;margin-top:10px;animation:fadeIn 0.6s ease-in-out;
    }
    @keyframes fadeIn{from{opacity:0;}to{opacity:1;}}

    /* File Uploader styling */
    div[data-testid="stFileUploader"] {
        background-color:#e9f4ff !important;
        border:2px dashed #003366 !important;
        border-radius:10px !important;
        padding:10px !important;
    }
    div[data-testid="stFileUploader"] section {color:#003366 !important;}
    div[data-testid="stFileUploader"] label {color:#003366 !important;font-weight:600 !important;}
    div[data-testid="stFileUploaderDropzone"] div[role="button"] {
        background-color:#ffffff !important;
        color:#003366 !important;
        font-weight:600 !important;
        border:1px solid #003366 !important;
        border-radius:6px !important;
        padding:6px 12px !important;
    }
    div[data-testid="stFileUploaderDropzone"] div[role="button"]:hover {
        background-color:#003366 !important;color:#ffffff !important;
    }
    div[data-testid="stFileUploaderFileName"] {color:#003366 !important;font-weight:600 !important;}
    div[data-testid="stFileUploaderFileSize"] {color:#1b263b !important;}
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------
try:
    model = joblib.load("car_price_model.pkl")
    model_features = joblib.load("model_features.pkl")
except FileNotFoundError:
    st.error("❌ Model files missing. Run model_train.py first.")
    st.stop()


def predict_car_price(input_df, model, model_features):
    if "year" in input_df.columns:
        input_df["car_age"] = 2025 - input_df["year"]
    input_encoded = pd.get_dummies(input_df)
    final_input = pd.DataFrame(0, index=[0], columns=model_features)
    for col in input_encoded.columns:
        if col in final_input.columns:
            final_input[col] = input_encoded[col].iloc[0]
    log_pred = model.predict(final_input)[0]
    return np.expm1(log_pred)


# ------------------------------------------------
# HEADER
# ------------------------------------------------
st.markdown("<h1 style='text-align:center;color:#003366;'>🚗 Car Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#1b263b;'>Predicting MSRP using machine learning and vehicle specs .</p>", unsafe_allow_html=True)
st.divider()

# ------------------------------------------------
# SPECIFICATION INPUT
# ------------------------------------------------
st.subheader("Enter Vehicle Specifications")

tab_metrics_details, tab_engine_drive = st.tabs(["📊 Metrics & Core Details", "⚙️ Engine & Drivetrain"])

TRANSMISSION_OPTIONS = ["AUTOMATIC","MANUAL","AUTOMATED MANUAL","DIRECT DRIVE","UNKNOWN"]
DRIVETRAIN_OPTIONS = ["front wheel drive","rear wheel drive","all wheel drive","four wheel drive"]
SIZE_OPTIONS = ["Compact","Midsize","Large"]
FUEL_OPTIONS = [
    "regular unleaded","premium unleaded (required)","premium unleaded (recommended)",
    "flex-fuel (unleaded/E85)","diesel","electric","natural gas"
]

with tab_metrics_details:
    col_d, col_e, col_f = st.columns(3)
    with col_d:
        company = st.text_input("Brand (Make)", "BMW")
        year = st.number_input("Year of Manufacture", min_value=1990, max_value=2025, value=2015)
        vehicle_size = st.selectbox("Vehicle Size", SIZE_OPTIONS)
    with col_e:
        highway_MPG = st.number_input("Highway MPG", min_value=10, max_value=70, value=25)
        city_MPG = st.number_input("City MPG", min_value=10, max_value=50, value=18)
        popularity = st.number_input("Popularity Score", min_value=0, max_value=10000, value=1000)
    with col_f:
        vehicle_style = st.text_input("Vehicle Style", "Sedan")
        market_category_input = st.text_input("Market Category", "Luxury")

with tab_engine_drive:
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        engine_HP = st.number_input("Engine Horsepower (HP)", min_value=50, max_value=1000, value=250)
        engine_cylinders = st.slider("Engine Cylinders", min_value=3, max_value=16, value=6)
    with col_b:
        transmission_type = st.selectbox("Transmission Type", TRANSMISSION_OPTIONS)
        driven_wheels = st.selectbox("Driven Wheels", DRIVETRAIN_OPTIONS)
    with col_c:
        engine_fuel_type = st.selectbox("Engine Fuel Type", FUEL_OPTIONS)
        number_of_doors = st.slider("Number of Doors", min_value=2, max_value=4, value=4, step=2)

st.divider()

# ------------------------------------------------
# IMAGE UPLOAD
# ------------------------------------------------
st.subheader("🖼️ Upload Car Image (Optional)")

@st.cache_resource
def cached_car_type_prediction(file_bytes):
    return predict_car_type(BytesIO(file_bytes))

uploaded_file = st.file_uploader("Upload a clear car image:", type=["jpg", "jpeg", "png"])
car_type = "Unknown"
img_bytes = None

if uploaded_file:
    img_bytes = uploaded_file.getvalue()
    car_type = cached_car_type_prediction(img_bytes)

st.divider()

# ------------------------------------------------
# PREDICTION
# ------------------------------------------------
if st.button("CALCULATE ESTIMATED PRICE", type="primary", use_container_width=True):
    input_dict = {
        "make": company,
        "year": year,
        "engine_fuel_type": engine_fuel_type,
        "engine_hp": engine_HP,
        "engine_cylinders": engine_cylinders,
        "transmission_type": transmission_type,
        "driven_wheels": driven_wheels,
        "number_of_doors": number_of_doors,
        "market_category": market_category_input,
        "vehicle_size": vehicle_size,
        "vehicle_style": vehicle_style,
        "highway_mpg": highway_MPG,
        "city_mpg": city_MPG,
        "popularity": popularity,
        "car_type": car_type,
    }

    input_df = pd.DataFrame([input_dict])
    predicted_msrp = predict_car_price(input_df, model, model_features)
    inr_price = predicted_msrp * 83.5

    st.markdown("### 🔍 Prediction Summary")
    result_col1, result_col2 = st.columns([1, 2])

    with result_col1:
        if img_bytes:
            st.image(img_bytes, caption="Uploaded Car Image", use_container_width=True)
        else:
            st.info("No image uploaded.")

    with result_col2:
        col_usd, col_inr = st.columns(2)
        with col_usd:
            st.markdown(
                f"""
                <div class='predicted-box' style="text-align:center height:260px;">
                    <h3 style="color:#003366;">💵 USD</h3>
                    <h1 style="color:#002855; font-size:45px; margin:0;">${predicted_msrp:,.0f}</h1>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col_inr:
            st.markdown(
                f"""
                <div class='predicted-box' style="text-align:center;">
                    <h3 style="color:#003366;">🇮🇳 INR</h3>
                    <h1 style="color:#002855; font-size:45px; margin:0;">₹{inr_price:,.0f}</h1>
                </div>
                """,
                unsafe_allow_html=True
            )
            
    st.markdown("### 🚘 Vehicle Details")

    st.markdown(
    f"""
    <div style="background-color:#e9f4ff; border-radius:12px; padding:20px; border:1px solid #003366;">
        <table style="width:100%; border-collapse:collapse; color:#0d1b2a;">
            <tr>
                <td style="vertical-align:top; width:50%;">
                    <b>Make:</b> {company}<br>
                    <b>Year:</b> {year}<br>
                    <b>Type:</b> {car_type}<br>
                    <b>Fuel:</b> {engine_fuel_type}<br>
                    <b>Transmission:</b> {transmission_type}<br>
                    <b>Driven Wheels:</b> {driven_wheels}<br>
                    <b>Horsepower:</b> {engine_HP}<br>
                    <b>Cylinders:</b> {engine_cylinders}<br>
                </td>
                <td style="vertical-align:top; width:50%;">
                    <b>Doors:</b> {number_of_doors}<br>
                    <b>Vehicle Size:</b> {vehicle_size}<br>
                    <b>Vehicle Style:</b> {vehicle_style}<br>
                    <b>Market Category:</b> {market_category_input}<br>
                    <b>Popularity:</b> {popularity}<br>
                    <b>Highway MPG:</b> {highway_MPG}<br>
                    <b>City MPG:</b> {city_MPG}
                </td>
            </tr>
        </table>
    </div>
    """,
    unsafe_allow_html=True
)

    st.success("✅ Prediction complete.")



