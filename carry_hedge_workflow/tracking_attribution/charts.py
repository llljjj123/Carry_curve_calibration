"""Interactive views of the signed and variance attributions."""

import pandas as pd
import plotly.graph_objects as go

from carry_hedge_workflow import backtest_plotly

STRATEGY_LABELS = {
    "naked": "Naked near", "hedged": "Daily full hedge", "band": "Common band", "capped": "Band + far cap",
}
COMPONENT_LABELS = {
    "spot": "Spot", "time": "Time and curve roll-down", "common": "Projected common carry",
    "near_residual": "Near residual", "far_residual": "Far residual", "cost": "Incremental costs", "total": "Net difference",
}


def strategy_menu(figure, title, traces):
    """Switch strategies while keeping all components for the chosen portfolio."""
    buttons = [
        {"label": label, "method": "update",
         "args": [{"visible": [i // traces == number for i in range(len(figure.data))]}, {"title": f"{title} · {label}"}]}
        for number, label in enumerate(STRATEGY_LABELS.values())
    ]
    figure.update_layout(updatemenus=[{"buttons": buttons, "x": 1, "y": 1.14, "xanchor": "right"}])
    return figure


def cumulative_plot(daily):
    """Plot signed cumulative components and the resulting net difference."""
    figure = go.Figure()
    title = "Cumulative attribution versus entry-locked carry"
    for i, strategy in enumerate(STRATEGY_LABELS):
        rows = daily.loc[daily.method.eq("all_quotes") & daily.strategy.eq(strategy)]
        for key, label in COMPONENT_LABELS.items():
            figure.add_scatter(
                x=pd.to_datetime(rows.execution_date), y=rows[key].cumsum() / 1_000_000, name=label,
                mode="lines", visible=i == 0, line_width=3 if key == "total" else 1.5,
                hovertemplate="%{y:,.3f} RMB million<extra>%{fullData.name}</extra>",
            )
    backtest_plotly.format_figure(figure, f"{title} · Naked near", height=540)
    figure.update_layout(margin={"t": 105})
    figure.update_xaxes(title_text="Execution session")
    figure.update_yaxes(title_text="RMB million")
    return strategy_menu(figure, title, len(COMPONENT_LABELS))


def variance_plot(summary):
    """Show the method sensitivity of daily variance shares on the same dates."""
    figure = go.Figure()
    title = "Daily net-difference variance attribution"
    for i, strategy in enumerate(STRATEGY_LABELS):
        for method, label in (("all_quotes", "All futures quotes"), ("held_out", "Exclude held contracts")):
            rows = summary.loc[summary["sample"].eq("matched") & summary.method.eq(method) & summary.strategy.eq(strategy)]
            figure.add_bar(
                x=rows.component.map(COMPONENT_LABELS), y=rows.variance_share_pct, name=label, visible=i == 0,
                hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>",
            )
    figure.update_layout(title=f"{title} · Naked near", template="plotly_white", barmode="group", height=510,
                         yaxis_title="Share of daily variance (%)", margin={"t": 105})
    return strategy_menu(figure, title, 2)
