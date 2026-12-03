"""Unit conversion and linear calibration propagation."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext


PRECISION = 60
DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Unit:
    dimension: str
    scale: Decimal
    offset: Decimal = Decimal(0)


UNITS = {
    "K": Unit("temperature", Decimal(1)),
    "degC": Unit("temperature", Decimal(1), Decimal("273.15")),
    "m": Unit("length", Decimal(1)),
    "cm": Unit("length", Decimal("0.01")),
    "mm": Unit("length", Decimal("0.001")),
    "um": Unit("length", Decimal("0.000001")),
    "Pa": Unit("pressure", Decimal(1)),
    "kPa": Unit("pressure", Decimal(1000)),
    "bar": Unit("pressure", Decimal(100000)),
}


def number(value):
    if not isinstance(value, str) or len(value) > 40 or not DECIMAL_TEXT.fullmatch(value):
        raise ValueError("quantities must be decimal strings")
    try:
        n = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal string") from exc
    if not n.is_finite() or len(n.as_tuple().digits) > 24 or abs(n.as_tuple().exponent) > 24:
        raise ValueError("decimal is outside supported precision")
    return n


def unit(code):
    if not isinstance(code, str) or code not in UNITS:
        raise ValueError("unsupported unit")
    return UNITS[code]


def absolute(value, code):
    definition = unit(code)
    with localcontext(prec=PRECISION):
        return number(value) * definition.scale + definition.offset


def uncertainty(value, code):
    n = number(value)
    if n < 0:
        raise ValueError("uncertainty must be nonnegative")
    with localcontext(prec=PRECISION):
        return n * unit(code).scale


# A certificate may state its standard uncertainty as a percentage of the
# output reading. The canonical field is ``standard_uncertainty_percent`` and
# its value is a percent number ("0.1" means 0.1%). A few descriptive aliases
# are accepted so intake records using the same contract under another name
# still normalize to the same metrology.
PERCENT_FIELDS = (
    "standard_uncertainty_percent",
    "standard_uncertainty_percentage",
    "percent_standard_uncertainty",
    "standard_uncertainty_pct",
    "uncertainty_percent",
)
FRACTION_FIELDS = (
    "relative_standard_uncertainty",
    "standard_relative_uncertainty",
    "relative_uncertainty",
)


def percentage(value):
    """Validate a percent number and return its dimensionless fraction."""
    n = number(value)
    if n < 0:
        raise ValueError("percentage uncertainty must be nonnegative")
    with localcontext(prec=PRECISION):
        return n / Decimal(100)


def _relative_key_kind(key):
    """Classify a certificate key as a percent or fraction relative term."""
    if key in PERCENT_FIELDS:
        return "percent"
    if key in FRACTION_FIELDS:
        return "fraction"
    name = key.lower()
    # Tolerate descriptive spellings of the same contract; the baseline
    # certificate schema has no other keys containing these stems.
    if "percent" in name or "percentage" in name or "pct" in name:
        return "percent"
    if "relative" in name and ("uncertainty" in name or "standard" in name):
        return "fraction"
    return None


def relative_declaration(certificate):
    """Return ``(key, factor)`` for the single relative-uncertainty declaration.

    The factor multiplies the (absolute) converted output value. Returns
    ``(None, 0)`` when the certificate only carries an absolute uncertainty.
    Declaring more than one relative field is an input error.
    """
    matches = []
    for key in certificate:
        kind = _relative_key_kind(key)
        if kind is not None:
            matches.append((key, kind))
    if len(matches) > 1:
        raise ValueError("certificate declares more than one relative uncertainty field")
    if not matches:
        return None, Decimal(0)
    key, kind = matches[0]
    if kind == "percent":
        return key, percentage(certificate[key])
    n = number(certificate[key])
    if n < 0:
        raise ValueError("relative uncertainty must be nonnegative")
    return key, n


def shown(value):
    return format(value, "f")


@dataclass(frozen=True)
class Interval:
    low: Decimal
    high: Decimal

    def covers(self, other):
        return self.low <= other.low and other.high <= self.high


def bounds(record, code):
    result = Interval(absolute(record["min"], code), absolute(record["max"], code))
    if result.low > result.high:
        raise ValueError("minimum exceeds maximum")
    return result


@dataclass(frozen=True)
class Signal:
    value: Decimal
    standard: Decimal

    @property
    def envelope(self):
        with localcontext(prec=PRECISION):
            return Interval(self.value - self.standard, self.value + self.standard)

    def evidence(self):
        span = self.envelope
        return {
            "value": shown(self.value),
            "standard_uncertainty": shown(self.standard),
            "min": shown(span.low),
            "max": shown(span.high),
        }


def from_reading(record):
    return Signal(
        absolute(record["value"], record["unit"]),
        uncertainty(record["standard_uncertainty"], record["unit"]),
    )


def converted_envelope_interval(signal, scale, offset):
    """Map the signal's closed envelope through the certificate transform."""
    envelope = signal.envelope
    with localcontext(prec=PRECISION):
        low = envelope.low * scale + offset
        high = envelope.high * scale + offset
        if low > high:  # a negative coefficient reverses the endpoints
            low, high = high, low
        return Interval(low, high)


def relative_basis(signal, scale, offset):
    """Largest absolute converted output value over the signal interval.

    A percentage-of-reading uncertainty grows with the |output reading|. Using
    only the center value makes the term vanish at a zero center and understates
    it whenever the propagated interval crosses zero; the farthest endpoint of
    the converted interval is therefore the governing contribution.
    """
    interval = converted_envelope_interval(signal, scale, offset)
    return max(abs(interval.low), abs(interval.high))


def apply_certificate(signal, certificate):
    """Coefficients are in canonical dimensions, regardless of submitted range units."""
    with localcontext(prec=PRECISION):
        scale = number(certificate["scale"])
        offset = number(certificate["offset"])
        output_value = signal.value * scale + offset
        extra = uncertainty(certificate["standard_uncertainty"], certificate["output_unit"])
        variance = (signal.standard * scale) ** 2 + extra ** 2
        _, relative_factor = relative_declaration(certificate)
        if relative_factor != 0:
            relative = relative_factor * relative_basis(signal, scale, offset)
            variance = variance + relative ** 2
        return Signal(output_value, variance.sqrt())
