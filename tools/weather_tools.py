"""
tools/weather_tools.py
OpenWeatherMap API tool functions used by the Weather Agent.
"""

import httpx
from config.settings import OPENWEATHER_API_KEY, DEFAULT_CITY
from utils.logger import get_logger

logger = get_logger(__name__)

BASE_URL = "https://api.openweathermap.org/data/2.5"
GEO_URL = "http://api.openweathermap.org/geo/1.0/direct"


def _safe_units(units: str) -> str:
    cleaned = str(units).strip().lower()
    if cleaned in ("imperial", "fahrenheit", "f"): 
        return "imperial"
    if cleaned in ("standard", "kelvin", "k"):
        return "standard"
    return "metric"


def _resolve_city(city: str, country_hint: str = None) -> tuple[str, float, float, str] | None:
    """Resolve city to lat/lon. If country_hint given, prefer matching country."""
    try:
        resp = httpx.get(GEO_URL, params={"q": city, "limit": 5, "appid": OPENWEATHER_API_KEY}, timeout=10)
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        if country_hint:
            hint = country_hint.strip().upper()
            for r in results:
                if r.get("country", "").upper() == hint or r.get("state", "").upper() == hint:
                    return r["name"], r["lat"], r["lon"], r.get("country", "")
        r = results[0]
        return r["name"], r["lat"], r["lon"], r.get("country", "")
    except Exception as e:
        logger.error(f"Geocoding error for '{city}': {e}")
    return None


def get_current_weather(city: str = DEFAULT_CITY, units: str = "metric", country_hint: str = None) -> str:
    """
    Get current weather for any city or town.

    Args:
        city: City or town name (clean, without prepositions like "in", "on", "at").
        units: 'metric' (°C), 'imperial' (°F), or 'standard' (K).
        country_hint: Optional country code (e.g. 'IN') to pick correct city.

    Returns:
        Human-readable weather description string.
    """
    import re
    city = city.split(",")[0].strip() if city else DEFAULT_CITY
    city = re.sub(r'^(in|on|at|for|near|of)\s+', '', city, flags=re.IGNORECASE).strip()
    units = _safe_units(units)

    geo = _resolve_city(city, country_hint)
    if not geo:
        return f"Could not find location '{city}'. Please check the city name."

    resolved_name, lat, lon, country = geo
    try:
        params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": units}
        response = httpx.get(f"{BASE_URL}/weather", params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        unit_symbol = "°C" if units == "metric" else "°F" if units == "imperial" else "K"
        temp = data["main"]["temp"]
        feels = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind = data["wind"]["speed"]
        desc = data["weather"][0]["description"].capitalize()
        country = data["sys"]["country"]

        logger.info(f"Weather fetched for {resolved_name}.")
        return (
            f"{resolved_name}, {country}: {desc}, {temp}{unit_symbol} (feels {feels}{unit_symbol}), Humidity {humidity}%, Wind {wind} m/s."
        )

    except Exception as e:
        logger.error(f"Weather tool error: {e}")
        return f"Error fetching weather: {str(e)}"


def get_weather_forecast(city: str = DEFAULT_CITY, days: int = 5, units: str = "metric", country_hint: str = None) -> str:
    """
    Get a multi-day weather forecast for any city or town.

    Args:
        city: City or town name (clean, without prepositions like "in", "on", "at").
        days: Number of days (1-5).
        units: 'metric', 'imperial', or 'standard'.
        country_hint: Optional country code (e.g. 'IN') to pick correct city.

    Returns:
        Formatted forecast string.
    """
    import re
    city = city.split(",")[0].strip() if city else DEFAULT_CITY
    city = re.sub(r'^(in|on|at|for|near|of)\s+', '', city, flags=re.IGNORECASE).strip()
    units = _safe_units(units)
    days = max(1, min(int(days), 5))

    geo = _resolve_city(city, country_hint)
    if not geo:
        return f"Could not find location '{city}'. Please check the city name."

    resolved_name, lat, lon, country = geo
    try:
        params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY, "units": units, "cnt": days * 8}
        response = httpx.get(f"{BASE_URL}/forecast", params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        unit_symbol = "°C" if units == "metric" else "°F" if units == "imperial" else "K"
        daily_forecasts = {}
        for item in data["list"]:
            date = item["dt_txt"].split(" ")[0]
            if date not in daily_forecasts:
                daily_forecasts[date] = {
                    "date": date,
                    "min_temp": item["main"]["temp_min"],
                    "max_temp": item["main"]["temp_max"],
                    "description": item["weather"][0]["description"].capitalize(),
                    "humidity": item["main"]["humidity"],
                }
            else:
                daily_forecasts[date]["min_temp"] = min(daily_forecasts[date]["min_temp"], item["main"]["temp_min"])
                daily_forecasts[date]["max_temp"] = max(daily_forecasts[date]["max_temp"], item["main"]["temp_max"])

        lines = [f"Weather forecast for {resolved_name}:"]
        for f in list(daily_forecasts.values())[:days]:
            lines.append(f"- {f['date']}: {f['description']}, {f['min_temp']}{unit_symbol} - {f['max_temp']}{unit_symbol}, Humidity: {f['humidity']}%")

        logger.info(f"Forecast fetched for {resolved_name}, {days} days.")
        return "\n".join(lines)

    except Exception as e:
        logger.error(f"Forecast tool error: {e}")
        return f"Error fetching forecast: {str(e)}"
