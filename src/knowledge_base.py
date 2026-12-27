# Made by Belyagoubi Abdelilah | https://github.com/BELYAGOUBIABDELILAH
"""Knowledge base and MITRE ATT&CK mapping for Incident Card metadata."""

from __future__ import annotations

from typing import Any

KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    "DOS_DDOS": {
        "severity": "CRITICAL",
        "typical_objective": "Make a service unavailable",
        "next_steps": [
            "Check service health",
            "Review source rates",
            "Consider rate limiting",
            "Contact provider",
        ],
    },
    "BOTNET": {
        "severity": "CRITICAL",
        "typical_objective": "Remote control of a compromised host",
        "next_steps": [
            "Isolate the host",
            "Inspect processes and outbound connections",
            "Rotate credentials",
        ],
    },
    "BRUTE_FORCE": {
        "severity": "HIGH",
        "typical_objective": "Guess credentials",
        "next_steps": [
            "Check authentication logs for successes",
            "Enforce keys or MFA",
            "Consider rate limiting",
        ],
    },
    "WEB_ATTACK": {
        "severity": "HIGH",
        "typical_objective": "Abuse a web application",
        "next_steps": [
            "Review web logs",
            "Check input handling",
            "Patch",
            "Consider a WAF",
        ],
    },
    "PORTSCAN": {
        "severity": "MEDIUM",
        "typical_objective": "Discover open services",
        "next_steps": [
            "Review exposed ports",
            "Close unused ones",
            "Watch the source for follow-up",
        ],
    },
    "UNKNOWN": {
        "severity": "MEDIUM",
        "typical_objective": "Not determined",
        "next_steps": [
            "Inspect the flow and host logs",
            "Decide whether it is expected traffic",
        ],
    },
}

MITRE_ATTACK_MAP: dict[str, str | None] = {
    "PORTSCAN": "T1046",
    "BRUTE_FORCE": "T1110",
    "DOS_DDOS": "T1498",
    "WEB_ATTACK": "T1190",
    "BOTNET": None,
    "UNKNOWN": None,
}


def get_mitre_attack(attack_type: str, *, dos_scope: str = "network") -> str | None:
    """Return fixed MITRE ATT&CK technique ID for attack_type (or None for BOTNET/UNKNOWN)."""
    key = str(attack_type).strip().upper()
    if key not in KNOWLEDGE_BASE:
        raise ValueError(f"Unknown attack_type {attack_type!r} not in knowledge base.")
    if key == "DOS_DDOS":
        scope = str(dos_scope).strip().lower()
        if scope == "endpoint":
            return "T1499"
        if scope == "network":
            return "T1498"
        raise ValueError(f"Invalid dos_scope {dos_scope!r}; expected 'network' or 'endpoint'.")
    return MITRE_ATTACK_MAP[key]


def get_knowledge_entry(attack_type: str) -> dict[str, Any]:
    """Return severity, typical_objective, next_steps, and mitre_attack for a known attack_type."""
    key = str(attack_type).strip().upper()
    if key not in KNOWLEDGE_BASE:
        raise ValueError(f"Unknown attack_type {attack_type!r} not in knowledge base.")
    entry = KNOWLEDGE_BASE[key]
    return {
        "severity": entry["severity"],
        "typical_objective": entry["typical_objective"],
        "next_steps": list(entry["next_steps"]),
        "mitre_attack": get_mitre_attack(key),
    }
