import logging
import os

import httpx
from mcp.server.fastmcp import FastMCP

# httpx logs full request URLs at INFO, and these APIs take the key as a query parameter
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = FastMCP("Weather MCP Server")

BASE_URL = "https://api.openweathermap.org/data/2.5"
TIMEOUT = httpx.Timeout(10.0)


def _get(path: str, city: str) -> tuple[int, dict]:
    key = os.getenv("OPENWEATHER_API_KEY", "")
    if not key:
        return 401, {"error": "OPENWEATHER_API_KEY is not set"}
    try:
        response = httpx.get(f"{BASE_URL}/{path}", params={"q": city, "appid": key, "units": "metric"},
                             timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        return 503, {"error": f"OpenWeather unreachable: {type(exc).__name__}"}
    return response.status_code, response.json()


@mcp.tool()
def get_current_weather(city: str) -> dict:
    """Current weather for a city (temperature in °C, humidity, wind, condition)."""
    status, data = _get("weather", city)
    if status != 200:
        return {"city": city, "error": data.get("message") or data.get("error", "lookup failed")}
    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed_ms": data["wind"]["speed"],
    }


@mcp.tool()
def get_forecast(city: str, days: int = 5) -> dict:
    """Daily min/max temperature and dominant condition for the next 1-5 days."""
    status, data = _get("forecast", city)
    if status != 200:
        return {"city": city, "error": data.get("message") or data.get("error", "lookup failed")}
    daily: dict[str, dict] = {}
    for item in data.get("list", []):
        day = item["dt_txt"][:10]
        entry = daily.setdefault(day, {"date": day, "min_c": 99.0, "max_c": -99.0, "conditions": {}})
        entry["min_c"] = min(entry["min_c"], item["main"]["temp_min"])
        entry["max_c"] = max(entry["max_c"], item["main"]["temp_max"])
        cond = item["weather"][0]["description"]
        entry["conditions"][cond] = entry["conditions"].get(cond, 0) + 1
    out = []
    for entry in list(daily.values())[: max(1, min(days, 5))]:
        conditions = entry.pop("conditions")
        out.append({**entry, "condition": max(conditions, key=conditions.get)})
    return {"city": city, "forecast": out}


if __name__ == "__main__":
    mcp.run()
