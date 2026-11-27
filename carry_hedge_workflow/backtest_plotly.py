"""Shared interactive figure formatting and offline export."""

CONFIG = {"scrollZoom": True, "displaylogo": False}
NOTEBOOK_RENDERER = "plotly_mimetype"


def format_figure(figure, title=None, height=500):
    """Apply consistent date, hover and axis behavior."""
    figure.update_layout(title=title, height=height, template="plotly_white", hovermode="x unified")
    figure.update_xaxes(tickformat="%Y-%m", hoverformat="%Y-%m-%d")
    figure.update_yaxes(zeroline=True, zerolinecolor="#9099a5")
    return figure


def export(figure, path):
    """Keep interactive HTML usable offline with a shared local Plotly bundle."""
    figure.write_html(path, include_plotlyjs="directory", config=CONFIG)


def show(figure):
    """Save a native Plotly MIME payload without embedding the rendering library."""
    figure.show(renderer=NOTEBOOK_RENDERER, config=CONFIG)
