import streamlit as st
import pandas as pd
import xgboost as xgb
import requests
from streamlit_folium import st_folium
import folium
from scipy.spatial import distance
import numpy as np
import google.generativeai as genai
from branca.element import MacroElement
from jinja2 import Template

# --- 1. CONFIGURATION ---
OWM_API_KEY = st.secrets["OWM_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
WAQI_API_KEY = st.secrets["WAQI_API_KEY"] # Add your aqicn.org token to secrets.toml

STATIONS = {
    "Anand Vihar, Delhi, Delhi, India": [28.6469, 77.3152],
    "Delhi Institute of Tool Engineering, Wazirpur, Delhi, Delhi, India": [28.6815, 77.1638],
    "ITI Jahangirpuri, Delhi, Delhi, India": [28.7308, 77.1629],
    "ITI Shahdara, Jhilmil Industrial Area, Delhi, Delhi, India": [28.6758, 77.3165],
    "Jawaharlal Nehru Stadium, Delhi, Delhi, India": [28.5908, 77.2335],
    "Major Dhyan Chand National Stadium, Delhi, Delhi, India": [28.6128, 77.2346],
    "Mandir Marg, Delhi, Delhi, India": [28.6304, 77.2006],
    "Mother Dairy Plant, Parparganj, Delhi, Delhi, India": [28.6208, 77.3164],
    "PGDAV College, Sriniwaspuri, Delhi, Delhi, India": [28.5680, 77.2559],
    "Pusa, Delhi, Delhi, India": [28.6315, 77.1542],
    "R.K. Puram, Delhi, Delhi, India": [28.5687, 77.1744],
    "Satyawati College, Delhi, Delhi, India": [28.6837, 77.1779],
    "Siri Fort, Delhi, Delhi, India": [28.5504, 77.2159],
    "Sonia Vihar Water Treatment Plant DJB, Delhi, Delhi, India": [28.7356, 77.2474]
}

LOCATION_CATEGORIES = list(STATIONS.keys())


class SingleClickMarker(MacroElement):
    def __init__(self, popup_text="Selected Location"):
        super().__init__()
        self._name = "SingleClickMarker"
        self.popup_text = popup_text
        self._template = Template(
            """
            {% macro script(this, kwargs) %}
            var selectedMarker;
            {{ this._parent.get_name() }}.on('click', function(e) {
                if (selectedMarker) {
                    {{ this._parent.get_name() }}.removeLayer(selectedMarker);
                }
                selectedMarker = L.marker(e.latlng).addTo({{ this._parent.get_name() }});
                selectedMarker.bindPopup({{ this.popup_text|tojson }}).openPopup();
            });
            {% endmacro %}
            """
        )

st.set_page_config(layout="wide", page_title="Adaptive AQI Assistant")
st.title("📍 Delhi Real-Time AQI & Health Advisor")

# --- 2. UBER-STYLE HOMETOWN SEARCH ---
st.subheader("1. Where are you traveling from?")
hometown_query = st.text_input("🔍 Search City or District", placeholder="e.g., Kochi, Mumbai")

hometown_name = None
hometown_aqi = None

if hometown_query:
    # Search for the exact city using OpenWeatherMap Geocoding
    geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={hometown_query}&limit=1&appid={OWM_API_KEY}"
    geo_data = requests.get(geo_url).json()
    
    if geo_data:
        hometown_name = f"{geo_data[0]['name']}, {geo_data[0].get('state', '')}"
        ht_lat, ht_lon = geo_data[0]['lat'], geo_data[0]['lon']
        
        # Fetch TRUE Ground-Level Pollution using WAQI API
        waqi_url = f"https://api.waqi.info/feed/geo:{ht_lat};{ht_lon}/?token={WAQI_API_KEY}"
        waqi_data = requests.get(waqi_url).json()
        
        if waqi_data.get('status') == 'ok':
            # WAQI returns the mathematically correct Indian AQI directly
            try:
                hometown_aqi = int(waqi_data['data']['aqi'])
                st.success(f"✅ Found Location: **{hometown_name}** | Official Sensor AQI: **{hometown_aqi}**")
            except ValueError:
                st.error("Sensor data is currently non-numeric or offline for this location.")
        else:
            st.error("Ground sensor data currently unavailable for this location.")
    else:
        st.error("City not found. Please try a different search term.")

# --- 3. DELHI MAP & PREDICTION ---
st.markdown("---")
st.subheader("2. Select your destination in Delhi")
st.markdown("Click anywhere on the map to drop a pin.")

m = folium.Map(location=[28.6139, 77.2090], zoom_start=11)
m.add_child(SingleClickMarker())
map_data = st_folium(m, height=450, width=700)

if map_data and map_data.get("last_clicked"):
    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]
    
    # Map to Nearest Station
    station_names = list(STATIONS.keys())
    station_coords = list(STATIONS.values())
    dists = distance.cdist([[lat, lon]], station_coords)[0]
    nearest_station = station_names[np.argmin(dists)]
    
    st.info(f"📍 **Pinned Location mapped to nearest station:** {nearest_station}")

    # A. Fetch Live Weather for XGBoost Prediction (OWM)
    weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OWM_API_KEY}&units=metric"
    res = requests.get(weather_url).json()
    
    # B. Fetch Actual Delhi AQI from Sensors (WAQI)
    delhi_waqi_url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={WAQI_API_KEY}"
    delhi_waqi_res = requests.get(delhi_waqi_url).json()

    if "main" in res and delhi_waqi_res.get('status') == 'ok':
        live_temp = res['main']['temp']
        live_hum = res['main']['humidity']
        live_wind = res['wind']['speed']
        
        # Get actual sensor data
        try:
            actual_delhi_aqi = int(delhi_waqi_res['data']['aqi'])
        except ValueError:
            actual_delhi_aqi = 0

        # Predict using your XGBoost model
        model = xgb.XGBRegressor()
        model.load_model("delhi_aqi_model.json")
        
        input_df = pd.DataFrame({
            'temperature': [live_temp],
            'humidity': [live_hum],
            'wind_speed': [live_wind],
            'location_id': [nearest_station]
        })
        input_df['location_id'] = pd.Categorical(input_df['location_id'], categories=LOCATION_CATEGORIES)
        
        predicted_delhi_aqi = int(model.predict(input_df)[0])
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Live Temp", f"{live_temp}°C")
        col2.metric("Live Wind", f"{live_wind} m/s")
        col3.metric("🚨 Predicted Weather Baseline", predicted_delhi_aqi)
        
        # Explain the difference between predicted and actual
        with st.expander("ℹ️ Why does Actual AQI differ from Predicted Baseline?"):
            st.markdown("""
            - **Predicted Weather Baseline** = AQI based on weather patterns alone (temperature, humidity, wind)
            - **Actual Delhi Sensor AQI** = Real-time measured pollution from all sources (traffic, industry, emissions, etc.)
            
            The model learns historical correlations between weather and AQI, but **real pollution levels depend on many factors** the model doesn't see:
            - Traffic intensity & vehicle emissions
            - Industrial activity
            - Crop burning & seasonal sources
            - Current pollution hotspots
            
            **Result:** If actual > predicted → Pollution sources are unusually active today
            """)

        # --- 4. BIOLOGICAL SHOCK FACTOR & GEN AI ---
        if hometown_aqi is not None and GEMINI_API_KEY:
            st.markdown("---")
            st.subheader("🧬 Biological Shock Analysis")
            
            # Using the ACTUAL Delhi AQI against Hometown AQI for a realistic shock factor
            shock_factor = actual_delhi_aqi - hometown_aqi
            
            col_a, col_b = st.columns(2)
            col_a.metric("Actual Delhi Sensor AQI", actual_delhi_aqi)
            col_b.metric("AQI Jump (Shock Factor)", f"{shock_factor:+}", delta_color="inverse")
            
            with st.spinner("Generating AI Health Advisory..."):
                try:
                        genai.configure(api_key=GEMINI_API_KEY)
                        # Switch to 1.5-flash if 3-flash-preview limits are too strict
                        gen_model = genai.GenerativeModel('gemini-3-flash-preview')
                        
                        prompt = f"""
                        You are a respiratory health advisor. A user has traveled:
                        - From their hometown of {hometown_name} (AQI: {hometown_aqi}).
                        - To Delhi (Real-time AQI: {actual_delhi_aqi}).
                        - The biological shock factor is {shock_factor} AQI points.
                        
                        Write a short, empathetic, 3-sentence health advisory. Tell them what they will physically feel due to this sudden change, and give one actionable piece of advice for today.
                        """
                        
                        response = gen_model.generate_content(prompt)
                        st.warning(response.text)
                        
                    # FIX 2: Catch the rate limit error gracefully
                except Exception as e:
                    if "429" in str(e):
                        st.error("⚠️ The AI advisor is currently experiencing high traffic (API Rate Limit). Please wait 60 seconds and try again.")
                    else:
                        st.error(f"An error occurred: {e}")
    else:
        st.error("Failed to fetch API data.")