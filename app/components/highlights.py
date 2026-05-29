import re
import html as html_lib
from src.explainability.pattern_flags import PatternFlag

# color per category
_CATEGORY_COLORS: dict[str, str] = {
    "urgent_language": "#ef4444",  # red
    "payment_crypto": "#f97316",  # orange
    "impersonation": "#a855f7",  # purple
    "prize_reward": "#eab308",  # yellow
    "account_threat": "#ef4444",  # red
    "personal_info_request": "#f97316",  # orange
    "grammar_anomaly": "#6b7280",  # gray (procedural, no phrase highlight)
}


def highlight_text(original_text: str, flags: list[PatternFlag]) -> str:
    escaped = html_lib.escape(original_text)

    # collect (start, end, color, phrase) spans to avoid overlap
    spans: list[tuple[int, int, str, str]] = []

    for flag in flags:
        color = _CATEGORY_COLORS.get(flag.category, "#6b7280")
        for phrase in flag.matched_phrases:
            try:
                pattern = re.compile(re.escape(phrase), re.IGNORECASE)
            except re.error:
                continue
            for m in pattern.finditer(escaped):
                spans.append((m.start(), m.end(), color, flag.description))

    if not spans:
        return f'<p style="line-height:1.8;font-size:15px;color:#e5e7eb">{escaped}</p>'

    # sort and remove overlaps (keep first hit wins)
    spans.sort(key=lambda x: x[0])
    merged: list[tuple[int, int, str, str]] = []
    last_end = -1
    for s in spans:
        if s[0] >= last_end:
            merged.append(s)
            last_end = s[1]

    # build highlighted HTML
    result = []
    cursor = 0
    for start, end, color, desc in merged:
        result.append(escaped[cursor:start])
        snippet = escaped[start:end]
        result.append(
            f'<mark style="background:{color}22;color:{color};'
            f"border-bottom:2px solid {color};border-radius:3px;"
            f'padding:1px 2px" title="{html_lib.escape(desc)}">{snippet}</mark>'
        )
        cursor = end
    result.append(escaped[cursor:])

    body = "".join(result)
    return f'<p style="line-height:1.8;font-size:15px;color:#e5e7eb;white-space:pre-wrap">{body}</p>'
