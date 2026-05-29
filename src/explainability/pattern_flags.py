import re
from dataclasses import dataclass

@dataclass
class PatternFlag:
    category: str
    description: str
    severity: str  # "high" | "medium" | "low"
    matched_phrases: list[str]


_PATTERNS: list[tuple[str, str, str, list[str]]] = [
    (
        "urgent_language",
        "Urgent pressure language",
        "high",
        [
            r"\burgent\b", r"\bimmediately\b", r"\bact now\b", r"\bexpire[sd]?\b",
            r"\bfinal notice\b", r"\blast chance\b", r"\blimited time\b",
            r"\bdeadline\b", r"\bwithin \d+ hours?\b", r"\bdo not ignore\b",
            r"\bfailure to (act|respond|reply)\b",
        ],
    ),
    (
        "payment_crypto",
        "Unusual payment or crypto request",
        "high",
        [
            r"\bgift card\b", r"\bitunes card\b", r"\bgoogle play card\b",
            r"\bbitcoin\b", r"\bcrypto\b", r"\bwire transfer\b",
            r"\bzelle\b", r"\bvenmo\b", r"\bcashapp\b", r"\bcash app\b",
            r"\bwestern union\b", r"\bmoney gram\b", r"\bpaypal\b.*\bsend\b",
            r"\bsend money\b", r"\btransfer funds?\b",
        ],
    ),
    (
        "impersonation",
        "Brand or authority impersonation",
        "high",
        [
            r"\birs\b", r"\binternal revenue\b", r"\bsocial security\b",
            r"\bfbi\b", r"\bmicrosoft\b.*\b(support|security|account)\b",
            r"\bamazon\b.*\b(account|order|suspended)\b",
            r"\bpaypal\b.*\b(account|verify|suspend)\b",
            r"\bapple\b.*\b(id|account|icloud)\b",
            r"\bnetflix\b.*\b(account|payment|billing)\b",
            r"\byour bank\b", r"\bfedex\b.*\b(package|delivery)\b",
            r"\bups\b.*\b(package|delivery)\b",
        ],
    ),
    (
        "prize_reward",
        "Prize or lottery claim",
        "medium",
        [
            r"\byou(\'ve| have) won\b", r"\bcongratulations\b.*\b(won|winner|prize|selected)\b",
            r"\bfree gift\b", r"\bclaim your\b", r"\bprize\b.*\b(winner|claim)\b",
            r"\blottery\b", r"\bjackpot\b", r"\bselected (as a )?winner\b",
            r"\b\$\d+(,\d+)*(\.\d+)?\s*(million|thousand|reward|prize)\b",
        ],
    ),
    (
        "account_threat",
        "Account suspension or security threat",
        "high",
        [
            r"\baccount (has been |is )?(suspended|disabled|locked|compromised|hacked)\b",
            r"\bunusual (activity|sign-?in|login|access)\b",
            r"\bverify your (account|identity|information|email)\b",
            r"\bconfirm your (account|details|information)\b",
            r"\bsuspicious (activity|login|access)\b",
            r"\bsecurity alert\b", r"\byour (account|password) (will|has) (expire[sd]?|been)\b",
        ],
    ),
    (
        "personal_info_request",
        "Requests for personal information",
        "high",
        [
            r"\bsocial security number\b", r"\bssn\b", r"\bdate of birth\b",
            r"\bcredit card (number|details|info)\b",
            r"\bpassword\b.*\b(enter|provide|send|share|confirm)\b",
            r"\bpin\b.*\b(enter|provide|send|confirm)\b",
            r"\bbank (account|routing) number\b",
            r"\bprovide your\b.*\b(details|information|credentials)\b",
        ],
    ),
    (
        "grammar_anomaly",
        "Excessive caps or punctuation anomaly",
        "low",
        [],  # handled procedurally below
    ),
]

_COMPILED: list[tuple[str, str, str, list[tuple[str, re.Pattern]]]] = [
    (cat, desc, sev, [(p, re.compile(p, re.IGNORECASE)) for p in patterns])
    for cat, desc, sev, patterns in _PATTERNS
]


def detect_flags(text: str) -> list[PatternFlag]:
    flags: list[PatternFlag] = []

    for cat, desc, sev, compiled_patterns in _COMPILED:
        if cat == "grammar_anomaly":
            continue
        matched = []
        for raw, pattern in compiled_patterns:
            m = pattern.search(text)
            if m:
                matched.append(m.group(0))
        if matched:
            flags.append(PatternFlag(category=cat, description=desc, severity=sev, matched_phrases=matched))

    # grammar anomaly: procedural check
    words = text.split()
    if words:
        upper_words = sum(1 for w in words if w.isupper() and len(w) > 2)
        exclamations = text.count("!")
        if upper_words / len(words) > 0.25 or exclamations >= 3:
            reasons = []
            if upper_words / len(words) > 0.25:
                reasons.append(f"{upper_words} ALL-CAPS words")
            if exclamations >= 3:
                reasons.append(f"{exclamations} exclamation marks")
            flags.append(PatternFlag(
                category="grammar_anomaly",
                description="Unusual capitalization or punctuation",
                severity="low",
                matched_phrases=reasons,
            ))

    return flags
