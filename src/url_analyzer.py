import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "ow.ly", "goo.gl", "buff.ly",
    "shorte.st", "adf.ly", "bc.vc", "clck.ru", "is.gd", "v.gd",
    "cutt.ly", "rebrand.ly", "tiny.cc", "lnkd.in", "rb.gy",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".click", ".tk", ".ml", ".ga", ".cf", ".gq",
    ".top", ".win", ".download", ".review", ".country",
    ".loan", ".racing", ".stream", ".party", ".trade",
}

IP_PATTERN = re.compile(r"https?://(\d{1,3}\.){3}\d{1,3}(:\d+)?(/|$)")


@dataclass
class URLRisk:
    url: str
    risk_score: float       # 0.0 – 1.0
    risk_level: str         # "low" | "medium" | "high"
    flags: list[str] = field(default_factory=list)


def analyze_url(url: str) -> URLRisk:
    raw = url
    if not url.startswith("http"):
        url = "http://" + url

    flags: list[str] = []
    score = 0.0

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().split(":")[0]
        path = parsed.path + ("?" + parsed.query if parsed.query else "")
    except Exception:
        return URLRisk(url=raw, risk_score=0.5, risk_level="medium", flags=["Malformed URL"])

    # shortened URL
    if domain in SHORTENERS:
        flags.append("Shortened URL — hides real destination")
        score += 0.4

    # IP-based URL
    if IP_PATTERN.match(url):
        flags.append("IP address used instead of domain name")
        score += 0.35

    # suspicious TLD
    for tld in SUSPICIOUS_TLDS:
        if domain.endswith(tld):
            flags.append(f"Suspicious domain extension ({tld})")
            score += 0.25
            break

    # HTTP (not HTTPS)
    if url.startswith("http://") and not url.startswith("https://"):
        flags.append("Unencrypted HTTP connection")
        score += 0.1

    # very long URL
    if len(raw) > 100:
        flags.append(f"Unusually long URL ({len(raw)} chars)")
        score += 0.1

    # excessive subdomains (possible phishing: paypal.com.evil.com)
    parts = domain.split(".")
    if len(parts) > 4:
        flags.append("Excessive subdomains (possible domain spoofing)")
        score += 0.2

    # brand name in subdomain but different root domain
    _BRANDS = ["paypal", "apple", "amazon", "microsoft", "google", "netflix", "bank"]
    root = ".".join(parts[-2:]) if len(parts) >= 2 else domain
    for brand in _BRANDS:
        if brand in domain and brand not in root:
            flags.append(f"Brand name '{brand}' in subdomain — possible impersonation")
            score += 0.3
            break

    score = min(score, 1.0)
    if score >= 0.6:
        level = "high"
    elif score >= 0.3:
        level = "medium"
    else:
        level = "low"

    return URLRisk(url=raw, risk_score=score, risk_level=level, flags=flags)


def analyze_text_urls(text: str) -> list[URLRisk]:
    urls = URL_PATTERN.findall(text)
    return [analyze_url(u) for u in urls]
