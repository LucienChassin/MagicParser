import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from shapely import Polygon


def plot_image(
    img: np.ndarray,
    ratio=10,
    rectangles: list[Polygon] | None = None,
    texts: list[str] | None = None,
):
    """
    Display an image with optional polygon overlays using Plotly.

    Parameters
    ----------
    img : np.ndarray
        Input image array (H, W, C).
    ratio : int, optional
        Downscaling factor for display size. Default is 10.
    rectangles : list[Polygon] or None, optional
        Polygons to overlay on the image.
    texts : list[str] or None, optional
        Text labels associated with each rectangle.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure containing the image and overlays.
    """
    h, w = [int(i / ratio) for i in img.shape[:2]]
    fig = px.imshow(img)
    fig.update_layout(
        width=w,
        height=h,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    if rectangles:
        add_rectangles(rectangles, fig, texts=texts)
    return fig


def add_rectangles(
    rectangles: list[Polygon],
    fig: go.Figure,
    color="blue",
    texts: list[str] | None = None,
    plot_text_in_fig: bool = True,
):
    """
    Add polygon rectangles and optional labels to a Plotly figure.

    Each polygon is drawn with markers and dashed lines. Labels are placed
    at polygon centroids.

    Parameters
    ----------
    rectangles : list[Polygon]
        List of Shapely polygons representing rectangles.
    fig : go.Figure
        Plotly figure to update.
    color : str, optional
        Line color for rectangles. Default is "blue".
    texts : list[str] or None, optional
        Labels for each rectangle. Defaults to empty strings.
    plot_text_in_fig : bool, optional
        Whether to display text labels directly on the figure.

    Returns
    -------
    None
        The function modifies the figure in-place.
    """
    x, y = [], []
    text_point = []
    xt, yt = [], []
    texts = texts if texts else [""] * len(rectangles)
    for rect in rectangles:
        coords = np.array(rect.exterior.coords)
        cent = np.array(rect.centroid.coords).squeeze()
        x.extend(list(coords[:, 0]))
        x.append(None)
        y.extend(list(coords[:, 1]))
        y.append(None)
        xt.append(cent[0])
        yt.append(cent[1])
        text_point.extend([f"P{i}" for i in range(4)] + ["P0", None])

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            text=text_point,
            mode="lines+markers",
            line=dict(color=color, width=4, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xt,
            y=yt,
            text=texts,
            mode="markers+text" if plot_text_in_fig else "markers",
        )
    )
