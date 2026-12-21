"""Fixed-layout Matplotlib rendering for both sides of a numeric intervention."""

import json
import textwrap
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from PIL import Image

from chartqa.data.chart_spec import matrix_text, number_text, sha256
from chartqa.data.chartqa_sources import pixel_hash


def render_signature(chart, values):
    spec = chart.as_dict()
    spec.pop("source")
    spec["values"] = matrix_text(values)
    return sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode())


def wrap(value, width, lines=2):
    return textwrap.fill(value, width, max_lines=lines, placeholder="…", break_long_words=True)


def check_artist(observed, expected):
    if not np.allclose(observed, expected, atol=1e-7, rtol=1e-6):
        raise ValueError(f"Matplotlib artist disagrees with values: {observed} != {expected}")


def draw_pie(figure, axes, chart, values, numbers, style, font):
    portions = values[:, 0]
    wedges, _ = axes.pie(
        portions, colors=style["palette"][:len(portions)], startangle=style["pie_start_angle"],
        wedgeprops={"edgecolor": style["background"], "linewidth": 1.5},
    )
    check_artist([(wedge.theta2 - wedge.theta1) / 360 for wedge in wedges], portions / sum(portions))
    suffix = "%" if chart.unit == "%" else ""
    labels = [
        f"{wrap(name, 30, lines=None)}  ·  {number_text(value[0])}{suffix}"
        for name, value in zip(chart.categories, numbers, strict=True)
    ]
    figure.legend(wedges, labels, loc="center left", bbox_to_anchor=(.57, .51),
                  frameon=False, prop={"family": font, "size": 10}, labelspacing=1.1)


def point_labels(axes, labels, style, font):
    renderer = axes.figure.canvas.get_renderer()
    points_to_pixels = style["dpi"] / 72
    plot = axes.bbox
    occupied = []
    for value, anchor, dx, dy, horizontal, vertical, color in labels:
        x, y = axes.transData.transform(anchor)
        font_size = 8.5 if len(value) <= 6 else 7.5
        width, height, descent = renderer.get_text_width_height_descent(
            value, FontProperties(family=font, size=font_size), ismath=False,
        )
        for adjustment in (0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50):
            left = x + dx * points_to_pixels - (width / 2 if horizontal == "center" else
                                                 width if horizontal == "right" else 0)
            bottom = y + (dy + adjustment) * points_to_pixels - (
                height / 2 if vertical == "center" else height if vertical == "top" else 0
            )
            extent = Bbox.from_extents(left - 2, bottom - 2, left + width + 2, bottom + height + 2)
            if (extent.x0 >= 4 and extent.x1 <= style["width"] - 4 and
                    plot.y0 - 11 <= extent.y0 and extent.y1 <= plot.y1 + 7 and
                    not any(extent.overlaps(other) for other in occupied)):
                break
        else:
            raise ValueError(f"A data label cannot fit inside the chart: {value}")
        occupied.append(extent)
        axes.annotate(value, anchor, xytext=(dx, dy + adjustment), textcoords="offset points",
                      ha=horizontal, va=vertical, fontsize=font_size, fontfamily=font, color=color,
                      zorder=5, annotation_clip=False,
                      bbox={"facecolor": style["background"], "edgecolor": "none", "alpha": .92, "pad": .65},
                      arrowprops={"arrowstyle": "-", "color": "#667c8c", "lw": .55} if adjustment else None)


def stacked_labels(axes, data, numbers, style, font):
    low, high = style["axis_limits"]
    spacing = (high - low) * 16 / axes.bbox.height
    cap = high - spacing / 2
    for i, values in enumerate(data):
        centers = np.cumsum(values) - values / 2
        labels_at = np.maximum(centers, low + spacing / 2)
        for j in range(1, len(values)):
            labels_at[j] = max(labels_at[j], labels_at[j - 1] + spacing)
        if labels_at[-1] > cap:
            labels_at[-1] = cap
            for j in range(len(values) - 2, -1, -1):
                labels_at[j] = min(labels_at[j], labels_at[j + 1] - spacing)
        for j, (center, position) in enumerate(zip(centers, labels_at, strict=True)):
            label = number_text(numbers[i][j])
            axes.annotate(label, (i + .07, center), xytext=(i + .142, position),
                          ha="left", va="center", fontfamily=font, fontsize=8 if len(label) <= 6 else 6.5,
                          color="#152735", annotation_clip=False, zorder=5,
                          arrowprops={"arrowstyle": "-", "color": style["palette"][j], "lw": .85,
                                      "shrinkA": 1, "shrinkB": 0})


def draw_bars(axes, chart, data, numbers, style, font):
    kind = chart.chart_type
    count, series_count = data.shape
    positions = np.arange(count)
    stacked = kind == "stacked_bar"
    horizontal = kind == "horizontal_bar"
    width = .75 / series_count if kind == "grouped_bar" else .48 if stacked else .68
    bottom = np.zeros(count)
    mark_labels = []
    for j, series in enumerate(chart.series):
        offset = (j - (series_count - 1) / 2) * width if kind == "grouped_bar" else 0
        color = style["palette"][j]
        options = {"color": color, "label": wrap(series, 24), "zorder": 3}
        values = data[:, j]
        labels = [number_text(row[j]) for row in numbers]
        if horizontal:
            bars = axes.barh(positions, values, height=width, **options)
            check_artist([patch.get_width() for patch in bars], values)
        else:
            base = bottom if stacked else 0
            bars = axes.bar(positions + offset - (.16 if stacked else 0), values,
                            width=width * .95, bottom=base, **options)
            check_artist([patch.get_height() for patch in bars], values)
            if stacked:
                check_artist([patch.get_y() for patch in bars], bottom)
                bottom = bottom + values
        if not stacked:
            for i, (value, label) in enumerate(zip(values, labels, strict=True)):
                if horizontal:
                    anchor, dx, dy = (value, i), (3 if value >= 0 else -3), 0
                    ha, va = ("left" if value >= 0 else "right"), "center"
                else:
                    anchor, dx, dy = (i + offset, value), 0, (3 if value >= 0 else -3)
                    ha, va = "center", ("bottom" if value >= 0 else "top")
                mark_labels.append((label, anchor, dx, dy, ha, va, "#152735"))
    if stacked:
        stacked_labels(axes, data, numbers, style, font)
    else:
        point_labels(axes, mark_labels, style, font)


def draw_lines(axes, chart, data, numbers, style, font):
    positions = np.arange(len(chart.categories))
    mark_labels = []
    for j, series in enumerate(chart.series):
        color = style["palette"][j]
        line, = axes.plot(positions, data[:, j], color=color, label=wrap(series, 24),
                          marker=("o", "s", "D", "^")[j], markersize=5, linewidth=2, zorder=3)
        check_artist(line.get_xdata(), positions)
        check_artist(line.get_ydata(), data[:, j])
        for index, value in enumerate(data[:, j]):
            dx, dy = ((0, 7), (0, -8), (-8, 7), (8, -8))[j]
            mark_labels.append((number_text(numbers[index][j]), (index, value), dx, dy, "center", "center", color))
    point_labels(axes, mark_labels, style, font)


def configure_axes(axes, chart, style, font):
    horizontal = chart.chart_type == "horizontal_bar"
    lower, upper = style["axis_limits"]
    ticks = style["axis_ticks"]
    positions = np.arange(len(chart.categories))
    percent = chart.unit == "%"
    formatter = FuncFormatter(lambda value, _: f"{value:g}{'%' if percent else ''}")
    value_axis = wrap(chart.value_axis, 52, lines=1)
    category_axis = wrap(chart.category_axis, 50, lines=1)
    labels = [wrap(label, 30 if horizontal else 17, lines=None) for label in chart.categories]
    if horizontal:
        axes.set_yticks(positions, labels)
        axes.set_ylim(len(positions) - .45, -.55)
        axes.set_xticks(ticks)
        axes.xaxis.set_major_formatter(formatter)
        axes.set_xlim(lower, upper)
        axes.set_xlabel(value_axis, fontfamily=font)
        axes.set_ylabel(category_axis, fontfamily=font)
    else:
        rotate = 23 if max(map(len, chart.categories)) > 12 or len(positions) > 8 else 0
        alignment = "right" if rotate else "center"
        axes.set_xticks(positions, labels, rotation=rotate, ha=alignment, rotation_mode="anchor")
        axes.set_xlim(-.6, len(positions) - .4)
        axes.set_yticks(ticks)
        axes.yaxis.set_major_formatter(formatter)
        axes.set_ylim(lower, upper)
        axes.set_xlabel(category_axis, fontfamily=font)
        axes.set_ylabel(value_axis, fontfamily=font)
    for label in axes.get_xticklabels() + axes.get_yticklabels():
        label.set_fontfamily(font)
        label.set_fontsize(9)
        label.set_parse_math(False)
    axes.xaxis.label.set_parse_math(False)
    axes.yaxis.label.set_parse_math(False)
    axes.tick_params(length=3, color="#748492", labelcolor="#263848")
    axes.grid(axis="x" if horizontal else "y", linestyle=style["grid"], color="#cbd5df", alpha=.8, zorder=0)
    axes.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        axes.spines[edge].set_color("#8191a0")


def render_png(chart, values, output):
    style = chart.render
    font = style["font"]
    figure = Figure(
        figsize=(style["width"] / style["dpi"], style["height"] / style["dpi"]),
        dpi=style["dpi"], facecolor=style["background"],
    )
    canvas = FigureCanvasAgg(figure)
    figure.text(.055, .945, wrap(chart.title, 70), fontsize=16, va="top", color="#182c3a",
                fontfamily=font, fontweight="bold", parse_math=False)
    data = np.asarray(values, dtype=float)
    if chart.chart_type == "pie":
        axes = figure.add_axes([.055, .13, .49, .68], facecolor=style["background"])
        draw_pie(figure, axes, chart, data, values, style, font)
    else:
        horizontal = chart.chart_type == "horizontal_bar"
        bounds = [.31, .17, .62, .60] if horizontal else [.145, .24, .805, .55]
        axes = figure.add_axes(bounds, facecolor=style["background"])
        configure_axes(axes, chart, style, font)
        if chart.chart_type == "line":
            draw_lines(axes, chart, data, values, style, font)
        else:
            draw_bars(axes, chart, data, values, style, font)
        if len(chart.series) > 1:
            handles, labels = axes.get_legend_handles_labels()
            legend = figure.legend(handles, labels, ncols=len(chart.series), loc=style["legend_location"],
                                   bbox_to_anchor=(.53, .865), frameon=False, prop={"family": font, "size": 9})
            for label in legend.get_texts():
                label.set_parse_math(False)
        check_artist(axes.get_xlim() if horizontal else axes.get_ylim(), style["axis_limits"])
    path = Path(output)
    signature = render_signature(chart, values)
    canvas.print_png(path, metadata={"Software": "ChartQA Matplotlib renderer", "ChartSpec": signature})
    with Image.open(path) as image:
        image.load()
        if image.size != (style["width"], style["height"]):
            raise ValueError(f"Unexpected canvas size for {path}")
        return {"sha256": sha256(path.read_bytes()), "pixels_sha256": pixel_hash(image.convert("RGB")),
                "chart_spec_sha256": signature, "size": list(image.size)}
