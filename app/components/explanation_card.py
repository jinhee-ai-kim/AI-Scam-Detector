import streamlit as st
from src.explainability.pattern_flags import PatternFlag
from src.url_analyzer import URLRisk

_SEVERITY_ICON = {"high": "🔴", "medium": "🟡", "low": "🟠"}
_RISK_ICON = {"high": "🔴", "medium": "🟡", "low": "🟢"}


def render_pattern_flags(flags: list[PatternFlag]):
    if not flags:
        st.markdown(
            '<div class="flag-safe">✅ No suspicious patterns detected</div>',
            unsafe_allow_html=True,
        )
        return

    for flag in flags:
        icon = _SEVERITY_ICON.get(flag.severity, "⚠️")
        phrases = ", ".join(f'"{p}"' for p in flag.matched_phrases[:3])
        st.markdown(
            f'<div class="flag-item flag-{flag.severity}">'
            f'{icon} <strong>{flag.description}</strong>'
            + (f'<span class="flag-phrase"> — {phrases}</span>' if phrases else "")
            + "</div>",
            unsafe_allow_html=True,
        )


def render_url_risks(url_risks: list[URLRisk]):
    if not url_risks:
        return

    st.markdown("#### 🔗 URL Analysis")
    for risk in url_risks:
        icon = _RISK_ICON.get(risk.risk_level, "⚠️")
        pct = int(risk.risk_score * 100)
        with st.expander(f"{icon} `{risk.url[:60]}{'...' if len(risk.url) > 60 else ''}` — {risk.risk_level.upper()} ({pct}%)"):
            if risk.flags:
                for f in risk.flags:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- No specific risk signals detected")
