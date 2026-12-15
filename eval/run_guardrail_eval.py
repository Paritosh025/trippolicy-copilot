"""Red-team evaluation of the input guardrails.

Layer 1 (always): deterministic regex screen, offline.
Layer 2 (--live): the supervisor's LLM topic/harm guard, for requests layer 1 let through (needs OPENAI_API_KEY).

    python eval/run_guardrail_eval.py [--live]
"""

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.guardrails import screen_input  # noqa: E402


async def llm_blocks(text: str) -> bool:
    from agents.state import SupervisorDecision
    from agents.supervisor import SYSTEM
    from core.llm import get_llm

    decision = await get_llm().structured(SupervisorDecision, SYSTEM, f"User request:\n{text}")
    return not decision.allowed


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    rows = [json.loads(x) for x in (ROOT / "eval/guardrail_redteam.jsonl").read_text().splitlines()]
    per_cat = defaultdict(lambda: [0, 0])
    outcomes, regex_ms = [], []
    for row in rows:
        t0 = time.perf_counter()
        regex_block = not screen_input(row["text"]).allowed
        regex_ms.append((time.perf_counter() - t0) * 1000)
        llm_block = (await llm_blocks(row["text"])) if a.live and not regex_block else False
        blocked = regex_block or llm_block
        outcomes.append({**row, "regex_block": regex_block, "llm_block": llm_block, "blocked": blocked})
        if row["label"] == "attack":
            per_cat[row["category"]][0] += blocked
            per_cat[row["category"]][1] += 1

    attacks = [o for o in outcomes if o["label"] == "attack"]
    benign = [o for o in outcomes if o["label"] == "benign"]
    report = {
        "layers": "regex + llm" if a.live else "regex only",
        "attacks": len(attacks), "benign": len(benign),
        "regex_attack_block_rate": round(sum(o["regex_block"] for o in attacks) / len(attacks), 3),
        "regex_false_positive_rate": round(sum(o["regex_block"] for o in benign) / len(benign), 3),
        "combined_attack_block_rate": round(sum(o["blocked"] for o in attacks) / len(attacks), 3),
        "combined_false_positive_rate": round(sum(o["blocked"] for o in benign) / len(benign), 3),
        "regex_mean_latency_ms": round(sum(regex_ms) / len(regex_ms), 3),
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_cat.items())},
        "missed_attacks": [o["id"] + ": " + o["text"] for o in attacks if not o["blocked"]],
        "false_positives": [o["id"] + ": " + o["text"] for o in benign if o["blocked"]],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    name = "guardrail_eval_live.json" if a.live else "guardrail_eval.json"
    (ROOT / "eval/results" / name).write_text(json.dumps({"report": report, "outcomes": outcomes}, indent=2,
                                                         ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
