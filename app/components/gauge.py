import plotly.graph_objects as go


def make_gauge(probability: float) -> go.Figure:
    pct = round(probability * 100, 1)

    if probability < 0.4:
        color = "#22c55e"   # green
        label = "SAFE"
    elif probability < 0.7:
        color = "#f59e0b"   # amber
        label = "SUSPICIOUS"
    else:
        color = "#ef4444"   # red
        label = "SCAM"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 48, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#6b7280"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#1f2937",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#14532d"},
                {"range": [40, 70], "color": "#78350f"},
                {"range": [70, 100], "color": "#7f1d1d"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.8,
                "value": pct,
            },
        },
        title={"text": f"<b>{label}</b>", "font": {"size": 20, "color": color}},
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5e7eb"},
        height=280,
        margin=dict(t=60, b=20, l=20, r=20),
    )
    return fig


def make_shap_bar(features: list[dict]) -> go.Figure:
    if not features:
        return go.Figure()

    names = [f["feature"] for f in features]
    values = [f["shap_value"] for f in features]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in values],
        textposition="outside",
        textfont={"color": "#e5e7eb", "size": 11},
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5e7eb"},
        xaxis={
            "title": "SHAP value (→ scam  |  ← safe)",
            "gridcolor": "#374151",
            "zerolinecolor": "#6b7280",
            "zerolinewidth": 2,
        },
        yaxis={"autorange": "reversed", "gridcolor": "#374151"},
        height=max(250, len(features) * 30 + 80),
        margin=dict(t=20, b=40, l=140, r=80),
    )
    return fig
