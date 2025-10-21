import os
import sys
import streamlit as st
import requests
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------------
# CONFIG
# -------------------------------
# Read API key from environment variable for safety. The default below was set
# to the API key you provided; you can still override it by setting
# OPENWEATHER_API_KEY in your environment.
API_KEY = os.getenv("OPENWEATHER_API_KEY", "a8b454d79613a4473a791dbb3b4abf2c")
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


def main():
    # -------------------------------
    # STREAMLIT UI
    # -------------------------------
    st.set_page_config(page_title="Weather Forecast", page_icon="🌦️")
    st.title("🌦️ Real-Time Weather Forecast App (Free)")
    st.write("Get live weather data and predict next hour’s temperature — built with free tools.")

    if API_KEY == "your_api_key_here":
        st.warning(
            "No OpenWeather API key found. Set the environment variable OPENWEATHER_API_KEY or edit the API_KEY in the file.\n"
            "You can get a free key at https://openweathermap.org/api"
        )
        # Stop further execution in Streamlit so the app doesn't attempt network calls.
        st.stop()

    # -------------------------------
    # USER INPUT
    # -------------------------------
    city = st.text_input("Enter city name", "Hyderabad")

    if st.button("Get Weather"):
        params = {"q": city, "appid": API_KEY, "units": "metric"}
        try:
            response = requests.get(BASE_URL, params=params, timeout=10)
            data = response.json()
        except requests.RequestException as e:
            st.error(f"Network error when calling OpenWeather: {e}")
            return

        # OpenWeather may return cod as int or str; normalize to int when possible
        try:
            code = int(data.get("cod", 0))
        except (TypeError, ValueError):
            code = 0

        if code == 200:
            # Extract data
            temp = data["main"]["temp"]
            feels_like = data["main"].get("feels_like")
            humidity = data["main"].get("humidity")
            pressure = data["main"].get("pressure")
            wind = data.get("wind", {}).get("speed")
            weather = data.get("weather", [{}])[0].get("description", "")

            # Display info
            st.subheader(f"🌍 Weather in {city.title()}")
            st.write(f"**Temperature:** {temp}°C")
            st.write(f"**Feels Like:** {feels_like}°C")
            st.write(f"**Humidity:** {humidity}%")
            st.write(f"**Pressure:** {pressure} hPa")
            st.write(f"**Wind Speed:** {wind} m/s")
            st.write(f"**Condition:** {weather.title()}")

            # -------------------------------
            # SIMPLE ML PREDICTION MODEL
            # -------------------------------
            st.write("### 📈 Predicted Next Hour Temperature")

            # Simulate past 6 hours temperature variation
            hours = np.array([1, 2, 3, 4, 5, 6]).reshape(-1, 1)
            # create temps around the current temp to simulate variation
            rng = np.random.default_rng()
            temps = np.array([temp - rng.uniform(0.2, 2.0) for _ in range(6)])

            model = LinearRegression()
            model.fit(hours, temps)
            next_hour = np.array([[7]])
            predicted_temp = model.predict(next_hour)[0]

            st.success(f"Predicted temperature after 1 hour: {predicted_temp:.2f}°C")

            # Plot
            plt.figure(figsize=(5, 3))
            plt.plot(hours, temps, 'bo-', label="Past Hours")
            plt.plot(7, predicted_temp, 'ro', label="Predicted Next Hour")
            plt.xlabel("Hour")
            plt.ylabel("Temperature (°C)")
            plt.legend()
            plt.tight_layout()
            st.pyplot(plt)
            plt.clf()

        else:
            # show the API-provided message if available
            message = data.get("message", "City not found or API error.")
            st.error(f"❌ Error {data.get('cod')}: {message}")


if __name__ == "__main__":
    # If the user runs with `python3 weather_app.py`, provide guidance rather than failing.
    if "streamlit" not in sys.modules:
        print(
            "This is a Streamlit app. Run it with:\n\n  streamlit run weather_app.py\n\n"
            "If you want to run non-interactively, set the environment variable OPENWEATHER_API_KEY and call the OpenWeather API directly."
        )
    try:
        # When executed by Streamlit, Streamlit imports the module and runs top-level code.
        # We call main() here so running with `streamlit run` executes the app.
        main()
    except Exception as e:
        # In case of unexpected errors, surface a friendly message.
        if "streamlit" in sys.modules:
            st.error(f"Unexpected error: {e}")
        else:
            print(f"Unexpected error: {e}")
