"""AviationStack MCP server: which airlines actually operate a route, and live flight status.

Note: AviationStack's free plan only serves plain HTTP; use an HTTPS base URL on paid plans.
"""

import logging
import os
import re
from collections import Counter

import httpx
from mcp.server.fastmcp import FastMCP

# httpx logs full request URLs at INFO, and this API takes the key as a query parameter
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = FastMCP("Aviation MCP Server")
IATA = re.compile(r"^[A-Z]{3}$")
TIMEOUT = httpx.Timeout(15.0)


def _flights(params: dict) -> tuple[int, dict]:
    key = os.getenv("AVIATIONSTACK_API_KEY", "")
    if not key:
        return 401, {"error": "AVIATIONSTACK_API_KEY is not set"}
    base = os.getenv("AVIATIONSTACK_BASE_URL", "http://api.aviationstack.com/v1")
    try:
        response = httpx.get(f"{base}/flights", params={"access_key": key, **params}, timeout=TIMEOUT)
    except httpx.HTTPError as exc:
        return 503, {"error": f"AviationStack unreachable: {type(exc).__name__}"}
    data = response.json()
    if response.status_code != 200 or "error" in data:
        return response.status_code, {"error": (data.get("error") or {}).get("message", "lookup failed")}
    return 200, data


@mcp.tool()
def route_flights(dep_iata: str, arr_iata: str, limit: int = 50) -> dict:
    """Airlines and flight numbers currently scheduled between two airports (IATA codes, e.g. FRA, NRT)."""
    dep, arr = dep_iata.strip().upper(), arr_iata.strip().upper()
    if not (IATA.match(dep) and IATA.match(arr)):
        return {"error": "dep_iata and arr_iata must be 3-letter IATA airport codes"}
    status, data = _flights({"dep_iata": dep, "arr_iata": arr, "limit": max(1, min(limit, 100))})
    if status != 200:
        return {"route": f"{dep}-{arr}", **data}
    flights = data.get("data", [])
    airlines = Counter((f.get("airline") or {}).get("name") or "unknown" for f in flights)
    samples: dict[str, list[str]] = {}
    for f in flights:
        name = (f.get("airline") or {}).get("name") or "unknown"
        number = (f.get("flight") or {}).get("iata")
        if number and len(samples.setdefault(name, [])) < 3 and number not in samples[name]:
            samples[name].append(number)
    return {
        "route": f"{dep}-{arr}",
        "direct_flights_observed": len(flights),
        "airlines": [{"airline": a, "flights_observed": n, "example_flights": samples.get(a, [])}
                     for a, n in airlines.most_common(8)],
    }


@mcp.tool()
def flight_status(flight_iata: str) -> dict:
    """Live status of a flight by IATA flight number, e.g. LH716."""
    number = flight_iata.strip().upper()
    if not re.match(r"^[A-Z0-9]{2}\d{1,4}$", number):
        return {"error": "flight_iata must look like LH716"}
    status, data = _flights({"flight_iata": number, "limit": 1})
    if status != 200:
        return {"flight": number, **data}
    flights = data.get("data", [])
    if not flights:
        return {"flight": number, "error": "no live data"}
    f = flights[0]
    return {
        "flight": number,
        "status": f.get("flight_status"),
        "departure": {k: (f.get("departure") or {}).get(k) for k in ("airport", "iata", "scheduled", "delay")},
        "arrival": {k: (f.get("arrival") or {}).get(k) for k in ("airport", "iata", "scheduled", "delay")},
    }


if __name__ == "__main__":
    mcp.run()
