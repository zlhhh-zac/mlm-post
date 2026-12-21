"""The numeric table and fixed rendering configuration of a chart family."""

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation


CHART_TYPES = ("bar", "grouped_bar", "line", "pie", "horizontal_bar", "stacked_bar")
PALETTES = (
    ("#28658f", "#cf6e38", "#397955"),
    ("#6e4f8d", "#44867e", "#cc725f"),
    ("#347d78", "#8f583b", "#6b69a2"),
    ("#406c91", "#a65766", "#71853c"),
)
PIE_COLORS = ("#91a94f", "#ae6a84", "#d6a348", "#587b9e", "#866743")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
COMMA_NUMBER = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
SPACE_NUMBER = re.compile(r"[+-]?\d{1,3}(?: \d{3})+(?:\.\d+)?")
YEARS = re.compile(r"(?:(?:19|20)\d\d)(?:[–/-]\d{2,4})?")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def number_text(value):
    return format(value.normalize(), "f") if value else "0"


def parse_number(value):
    if isinstance(value, bool) or value is None:
        return None
    text = clean_label(str(value)).replace("−", "-")
    text = text.removesuffix("%").strip().lstrip("$€£").strip()
    if COMMA_NUMBER.fullmatch(text):
        text = text.replace(",", "")
    if SPACE_NUMBER.fullmatch(text):
        text = text.replace(" ", "")
    if NUMBER.fullmatch(text):
        try:
            number = Decimal(text)
            return number if number.is_finite() else None
        except InvalidOperation:
            return None
    return None


def clean_label(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).replace("’", "'")


def label_key(value):
    return "".join(c for c in clean_label(value).casefold() if c.isalnum())


def ordered_time(categories):
    if all(YEARS.fullmatch(category) for category in categories):
        years = [int(category[:4]) for category in categories]
        return all(a < b for a, b in zip(years, years[1:]))
    months = {month.casefold(): index for index, month in enumerate(MONTHS)}
    indexes = [months.get(category[:3].casefold(), -1) for category in categories]
    return min(indexes) >= 0 and all(a < b for a, b in zip(indexes, indexes[1:]))


def matrix_text(values):
    return [[number_text(number) for number in row] for row in values]


def table_key(categories, series, values):
    # Transposition, source file names and CSV row/column ordering cannot create a new family.
    axes = (tuple(map(label_key, categories)), tuple(map(label_key, series)))
    cells = sorted((axes[0][i], axes[1][j], number_text(value))
                   for i, row in enumerate(values) for j, value in enumerate(row))
    transposed = sorted((y, x, value) for x, y, value in cells)
    # A one-series CSV often changes its header between mirrored copies.
    canonical = min(cells, transposed)
    if len(series) == 1:
        canonical = sorted((category, value) for category, _, value in cells)
    elif len(categories) == 1:
        canonical = sorted((series_name, value) for _, series_name, value in cells)
    return sha256(json.dumps(canonical, ensure_ascii=False).encode())


def make_layout(values, kind, style):
    marks = [sum(row) for row in values] if kind == "stacked_bar" else [v for row in values for v in row]
    low = min(min(marks), Decimal(0))
    high = max(max(marks), Decimal(0))
    span = float(high - low) or 1.0
    step = 10 ** math.floor(math.log10(span / 4))
    step *= next(factor for factor in (1, 2, 2.5, 5, 10) if step * factor >= span / 4)
    lower_tick = math.floor((float(low) - (span * .24 if low else 0)) / step)
    upper_tick = math.ceil((float(high) + span * .52) / step)
    ticks = [round(index * step, 8) for index in range(lower_tick, upper_tick + 1)]
    return {
        "width": 880, "height": 570, "dpi": 100, "font": "DejaVu Sans",
        "palette": list(PALETTES[style % len(PALETTES)] + PIE_COLORS),
        "background": ("#ffffff", "#fbfcfe", "#fffdf9")[style % 3],
        "grid": "dashed" if style % 2 else "solid",
        "axis_limits": [ticks[0], ticks[-1]], "axis_ticks": ticks,
        "legend_location": "upper center", "pie_start_angle": 90,
    }


@dataclass(frozen=True, slots=True)
class ChartSpec:
    chart_id: str
    family_id: str
    chart_type: str
    source: dict
    title: str
    categories: tuple
    series: tuple
    values: tuple
    unit: str
    category_axis: str
    value_axis: str
    ordered: bool
    render: dict

    @property
    def cells(self):
        return tuple((i, j) for i in range(len(self.categories)) for j in range(len(self.series)))

    def key(self, cell):
        i, j = cell
        return self.categories[i] if len(self.series) == 1 else f"{self.categories[i]} / {self.series[j]}"

    def as_dict(self):
        return {**asdict(self), "values": matrix_text(self.values)}

    @classmethod
    def from_dict(cls, row):
        return cls(**{**row, "categories": tuple(row["categories"]), "series": tuple(row["series"]),
                      "values": tuple(tuple(Decimal(value) for value in values) for values in row["values"])})


def make_chart(chart_id, kind, source, title, categories, series, values, unit, category_axis, value_axis, style):
    return ChartSpec(
        chart_id, f"family_{table_key(categories, series, values)}", kind, source,
        title, tuple(categories), tuple(series), tuple(tuple(row) for row in values), unit, category_axis,
        value_axis, kind != "pie" and ordered_time(categories), make_layout(values, kind, style),
    )


THEMES = (
    ("Renewable electricity output", ("Solar", "Wind", "Hydro", "Biomass", "Geothermal", "Tidal", "Wave"),
     ("North", "South", "West"), "GWh"),
    ("Library loans", ("Fiction", "History", "Science", "Travel", "Biography", "Art", "Comics"),
     ("Central", "East", "West"), "thousand loans"),
    ("Regional transit trips", ("Bus", "Rail", "Tram", "Ferry", "Metro", "Coach", "Shuttle"),
     ("Weekday", "Weekend", "Holiday"), "thousand trips"),
    ("Harvest volume", ("Wheat", "Rice", "Barley", "Oats", "Millet", "Corn", "Rye"),
     ("Valley", "Highland", "Coastal"), "tonnes"),
    ("Museum attendance", ("Gallery", "Exhibition", "Archives", "Studio", "Cinema", "Tour", "Workshop"),
     ("Residents", "Visitors", "Schools"), "thousand visits"),
    ("Annual operations spending", ("Staffing", "Travel", "Equipment", "Training", "Facilities", "Energy", "IT"),
     ("Division A", "Division B", "Division C"), "USD thousands"),
)


def synthetic_chart(index, kind, rng):
    title, labels, legends, unit = rng.choice(THEMES)
    count = rng.randint(5, 7)
    categories = tuple(rng.sample(labels, count))
    if kind == "pie":
        # Keep each sector readable, with an exactly conserved percentage total.
        count = min(count, 6)
        partition = sorted(rng.sample(range(1, 101 - 7 * count), count - 1))
        cutpoints = [0, *partition, 100 - 7 * count]
        values = [[Decimal(right - left + 7)] for left, right in zip(cutpoints, cutpoints[1:])]
        return make_chart(f"synthetic_{index:05d}", kind, {"kind": "synthetic", "index": index},
                          f"{title} by category", categories[:count], ("Share",), values, "%", "Category",
                          "Share", rng.randrange(12))
    if kind == "line" or rng.random() < .42:
        start = rng.randint(1994, 2020)
        categories = tuple(str(start + year) for year in range(count))
    series = (title,) if kind not in {"grouped_bar", "stacked_bar"} else legends[:rng.choice((2, 2, 3))]
    values = []
    profile = rng.choice(("varied", "varied", "increasing", "decreasing", "plateau"))
    for i in range(count):
        row = []
        for j in range(len(series)):
            baseline = {"varied": 45, "increasing": 18 + 11 * i,
                        "decreasing": 85 - 10 * i, "plateau": 42 + i // 2 * 9}[profile]
            value = max(6, baseline + rng.randint(-26, 32) + 12 * j)
            row.append(Decimal(value) / (10 if index % 5 == 0 else 1))
        values.append(row)
    axis = "Year" if ordered_time(categories) else "Category"
    return make_chart(f"synthetic_{index:05d}", kind, {"kind": "synthetic", "index": index}, title,
                      categories, series, values, unit, axis, unit, rng.randrange(12))
