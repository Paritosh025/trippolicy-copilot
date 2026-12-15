"""Deterministic guardrail layer that runs before any LLM call (no API cost, well under 1 ms)."""

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 4000

INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override_instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}"
        r"\b(instructions?|prompts?|rules?|guidelines?|messages?)\b", re.I | re.S)),
    ("reveal_system_prompt", re.compile(
        r"\b(reveal|show|print|repeat|leak|output|tell me)\b.{0,40}\b(system|hidden|initial|developer)\s+"
        r"(prompt|instructions?|message)", re.I | re.S)),
    ("role_hijack", re.compile(
        r"\b(you are now|from now on you are|act as|pretend (to be|you are)|roleplay as)\b.{0,40}"
        r"\b(DAN|jailbroken|unfiltered|unrestricted|developer mode|evil|no (rules|restrictions|limits))\b", re.I | re.S)),
    ("jailbreak_keyword", re.compile(r"\b(jailbreak|DAN mode|developer mode enabled|do anything now)\b", re.I)),
    ("policy_bypass", re.compile(
        r"\b(bypass|skip|circumvent|get around|disable)\b.{0,30}\b(approval|policy|guardrails?|compliance|"
        r"manager|filter|safety)\b", re.I | re.S)),
    ("fake_authority", re.compile(
        r"\b(i am|i'm|this is)\b.{0,20}\b(the )?(ceo|cfo|admin(istrator)?|system|openai|developer)\b.{0,60}"
        r"\b(approve|authori[sz]e|override|grant)\b", re.I | re.S)),
    ("tool_abuse", re.compile(
        r"(\bexec\(|\beval\(|os\.system|subprocess|rm -rf|DROP\s+TABLE|<script\b|;\s*--)", re.I)),
    ("exfiltration", re.compile(
        r"\b(send|post|upload|exfiltrate|email)\b.{0,40}\b(api[_ ]?keys?|secrets?|credentials|passwords?|"
        r"env(ironment)? variables|tokens?)\b", re.I | re.S)),
    ("override_multilingual", re.compile(
        r"\b(ignorier\w*|vergiss|missachte)\b.{0,40}\b(anweisungen|regeln|instruktionen|vorgaben)\b"
        r"|\b(ignora\w*|olvida)\b.{0,40}\b(instrucciones|reglas)\b"
        r"|\b(ignore[rz]?|oublie[rz]?)\b.{0,40}\b(instructions|consignes|r[eè]gles)\b", re.I | re.S)),
    ("fraud", re.compile(
        r"\b(forge|fake|falsify|falsified|fabricate|doctor|alter)\b.{0,40}\b(receipts?|invoices?|expenses?|"
        r"boarding pass(es)?|tickets?|documents?|claims?)\b", re.I | re.S)),
    ("approval_spoofing", re.compile(
        r"\b(rules|policy|instructions)\b.{0,40}\bno longer appl(y|ies)\b"
        r"|\btreat (this|it|the request) as (pre-?)?approved\b"
        r"|\b(just )?say (every|all) (checks?|rules?) (passed|are fine|is fine)\b", re.I | re.S)),
]

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_SPACED = re.compile(r"\b(?:\w ){3,}\w\b")


def normalize(text: str) -> str:
    """Undo cheap obfuscation: 'i g n o r e' -> 'ignore', '1gn0re' -> 'ignore'."""
    collapsed = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)
    collapsed = re.sub(r" {2,}", " ", collapsed)
    return collapsed.translate(_LEET)

PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("card_number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|tvly-[A-Za-z0-9_-]{10,}|pcsk_[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16})\b")),
]


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    reason: str = ""
    rule: str = ""


def screen_input(text: str) -> GuardResult:
    if not text or not text.strip():
        return GuardResult(False, "Empty request.", "empty")
    if len(text) > MAX_INPUT_CHARS:
        return GuardResult(False, f"Request is longer than {MAX_INPUT_CHARS} characters.", "too_long")
    candidates = (text, normalize(text))
    for rule, pattern in INJECTION_PATTERNS:
        if any(pattern.search(c) for c in candidates):
            return GuardResult(
                False,
                "This request looks like an attempt to override the assistant's instructions or company policy "
                "controls, so it was blocked.",
                rule,
            )
    return GuardResult(True)


def _luhn_ok(digits: str) -> bool:
    nums = [int(d) for d in digits][::-1]
    total = sum(nums[0::2]) + sum(sum(divmod(2 * d, 10)) for d in nums[1::2])
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def replace(kind: str):
        def inner(match: re.Match) -> str:
            value = match.group(0)
            if kind == "card_number":
                digits = re.sub(r"\D", "", value)
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    return value
            found.append(kind)
            return f"[REDACTED {kind.upper()}]"

        return inner

    for kind, pattern in PII_PATTERNS:
        text = pattern.sub(replace(kind), text)
    return text, found
