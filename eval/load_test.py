"""Small async load test against a RUNNING server (uvicorn app:app). Uses the dev-login, so APP_ENV=development.

    python eval/load_test.py                                  # 20 policy questions, 5 concurrent
    python eval/load_test.py --endpoint travel -n 6 -c 3      # full trip plans (more LLM calls, costs more)
    python eval/load_test.py --endpoint health -n 500 -c 50   # no LLM, measures the API layer itself
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    "Can I fly business class to Singapore?", "What is the hotel limit in Munich?", "How long do I have to submit expenses?",
    "Is first class ever reimbursed?", "Who approves a 4,000 EUR trip?", "What is the per diem for a full day in Germany?",
]
TRIP = "Plan a 2-night trip from Dortmund to Paris next month, economy, hotel 200 EUR per night."


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))], 1) if xs else 0.0


async def main(base: str, endpoint: str, n: int, concurrency: int) -> None:
    async with httpx.AsyncClient(base_url=base, timeout=180) as client:
        token = (await client.post("/api/auth/dev-login", json={"role": "employee"})).json()["token"]
        headers = {"Authorization": f"Bearer {token}"}
        sem = asyncio.Semaphore(concurrency)

        async def one(i: int) -> tuple[float, int]:
            async with sem:
                t0 = time.perf_counter()
                if endpoint == "health":
                    r = await client.get("/health")
                elif endpoint == "travel":
                    r = await client.post("/api/travel", json={"message": TRIP}, headers=headers)
                else:
                    r = await client.post("/api/policy/ask", json={"question": QUESTIONS[i % len(QUESTIONS)]}, headers=headers)
                return (time.perf_counter() - t0) * 1000, r.status_code

        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(n)))
        wall = time.perf_counter() - t0
    lat = [ms for ms, code in results if code == 200]
    codes: dict[str, int] = {}
    for _, code in results:
        codes[str(code)] = codes.get(str(code), 0) + 1
    summary = {"endpoint": endpoint, "requests": n, "concurrency": concurrency, "status_codes": codes,
               "error_rate": round(1 - len(lat) / n, 3), "throughput_rps": round(n / wall, 2),
               "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "max": round(max(lat), 1) if lat else 0}}
    (ROOT / f"eval/results/load_{endpoint}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--endpoint", choices=["policy", "travel", "health"], default="policy")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("-c", type=int, default=5)
    a = ap.parse_args()
    asyncio.run(main(a.base, a.endpoint, a.n, a.c))
