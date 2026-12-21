"""Parse a chart answer in its declared units and return exact rational magnitudes."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction


NUM = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?|[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
MEASUREMENT = re.compile(rf"(?P<currency>[$€£])?\s*(?P<magnitude>{NUM})\s*(?P<unit>[^0-9.,+\-].*)?")
SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
PERCENT = {"%", "percent", "per cent"}
POINTS = {"pp", "p.p.", "percentage point", "percentage points", "percentage_points"}
CURRENCIES = {"$": "usd", "€": "eur", "£": "gbp"}
UNITS = {"usd": "usd", "us dollar": "usd", "us dollars": "usd", "dollars": "dollar",
         "eur": "eur", "euro": "eur", "euros": "eur", "gbp": "gbp", "pound sterling": "gbp",
         "pounds sterling": "gbp", "pounds": "pound",
         "metric ton": "tonne", "metric tons": "tonne", "tonnes": "tonne", "tons": "ton",
         "visits": "visit", "trips": "trip", "loans": "loan", "liters": "liter", "years": "year", "hours": "hour",
         "kilometers": "kilometer", "km": "kilometer", "kilograms": "kilogram", "kg": "kilogram"}
ENERGY = {"wh": 1, "kwh": 10**3, "mwh": 10**6, "gwh": 10**9, "twh": 10**12}
ROUNDED_OPERATIONS = {"mean", "share", "growth"}


@dataclass(frozen=True)
class Unit:
    dimension: str
    scale: int = 1


def unit(text):
    label = " ".join(text.casefold().split()).replace("u.s.", "us")
    if label in PERCENT:
        return Unit("percent")
    if label in POINTS:
        return Unit("percentage_points")
    if label in ENERGY:
        return Unit("watt_hour", ENERGY[label])
    if label in CURRENCIES:
        return Unit(CURRENCIES[label])
    parts = label.replace(" of ", " ").split()
    scale = 1
    if parts:
        if parts[0].rstrip("s") in SCALES:
            scale = SCALES[parts.pop(0).rstrip("s")]
        elif parts[-1].rstrip("s") in SCALES:
            scale = SCALES[parts.pop().rstrip("s")]
    base = " ".join(parts)
    return Unit(UNITS.get(base, base), scale)


def reference_unit(answer_type, supervision_unit):
    expected = unit(supervision_unit or ("%" if answer_type == "percentage" else ""))
    if answer_type == "percentage" and expected.dimension != "percent":
        raise ValueError("Percentage answer declared with incompatible unit metadata")
    return expected


def magnitude(text, expected):
    """Return magnitude in the gold chart's unit or None for invalid/incompatible text."""
    if not isinstance(text, str) or len(text) > 160:
        return None
    normalized = unicodedata.normalize("NFKC", text).strip().replace("−", "-")
    prefix_sign = ""
    if len(normalized) >= 2 and normalized[0] in "+-" and normalized[1] in CURRENCIES:
        prefix_sign, normalized = normalized[0], normalized[1:]
    match = MEASUREMENT.fullmatch(normalized)
    if match is None:
        return None
    prefix, raw, suffix = match.group("currency", "magnitude", "unit")
    if sum(ch.isdigit() for ch in raw) > 30 or (prefix_sign and raw[0] in "+-"):
        return None
    if not prefix and not suffix:
        found = expected
    else:
        found = unit(suffix or "")
        if prefix:
            code = CURRENCIES[prefix]
            if found.dimension not in {"", code}:
                return None
            found = Unit(code, found.scale)
        if not expected.dimension or found.dimension != expected.dimension:
            return None
    return Fraction(Decimal((prefix_sign + raw).replace(",", ""))) * found.scale / expected.scale


def at_precision(value, operation):
    if value is None or operation not in ROUNDED_OPERATIONS:
        return value
    numerator = abs(value.numerator) * 100
    cents, remainder = divmod(numerator, value.denominator)
    cents += (2 * remainder >= value.denominator)
    return Fraction(-cents if value < 0 else cents, 100)
