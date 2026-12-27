"""
Transmission-aware symptom validation for AutoFix AI.

This is a conservative rule-based guard, not a vehicle diagnostic system.
It flags only relatively strong transmission-specific wording and lets
shared or ambiguous symptoms continue to the ML model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


Status = Literal["valid", "possible_mismatch", "unclear"]


@dataclass(frozen=True)
class ValidationResult:
    status: Status
    selected_transmission: str
    detected_transmission: str | None
    message: str
    matched_terms: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        # Ambiguous/shared symptoms are allowed; strong mismatches are not.
        return self.status != "possible_mismatch"


# High-specificity patterns only. Avoid treating "gear", "clutch", or
# "transmission" by themselves as proof of a transmission type.
_MANUAL_PATTERNS = (
    r"\bclutch\s+pedal\b",
    r"\bpress(?:ing|ed)?\s+(?:the\s+)?clutch\b",
    r"\breleas(?:e|ing|ed)\s+(?:the\s+)?clutch\b",
    r"\bclutch\s+pedal\s+(?:stays?|remain(?:s)?|is)\s+(?:on\s+the\s+)?floor\b",
    r"\bmanual\s+gear\s+stick\b",
    r"\bgear\s+stick\b",
    r"\bstick\s+shift\b",
    r"\bmanual\s+gear\s+shifting\b",
    r"\bchange\s+gears?\s+manually\b",
    r"\bshifting\s+gears?\s+manually\b",
)

_AUTOMATIC_PATTERNS = (
    r"\bautomatic\s+transmission\b",
    r"\bcvt\b",
    r"\btorque\s+converter\b",
    r"\bselect(?:ing|ed)?\s+(?:the\s+)?(?:drive|reverse)\b",
    r"\bput(?:ting)?\s+(?:the\s+)?(?:car\s+)?(?:into|in)\s+(?:drive|reverse|park)\b",
    r"\bshift(?:ing)?\s+into\s+(?:drive|reverse|park)\b",
    r"\bgear\s+selector\b",
    r"\b(?:park|reverse|neutral|drive)\s+(?:gear\s+)?selector\b",
    r"\bshifts?\s+gears?\s+automatically\b",
    r"\bgear\s+changes?\s+automatically\b",
    r"\bautomatic\s+gear\s+changes?\b",
    r"\bjerks?\s+when\s+(?:shifting|changing)\s+(?:gears?\s+)?automatically\b",
)


def _normalise_transmission(value: str) -> str | None:
    value = str(value or "").strip().casefold()
    if value == "manual":
        return "Manual"
    if value == "automatic":
        return "Automatic"
    return None


def _find_matches(text: str, patterns: tuple[str, ...]) -> tuple[str, ...]:
    found = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            found.append(match.group(0))
    return tuple(found)


def validate_transmission_symptom(
    symptom: str,
    transmission_type: str,
) -> ValidationResult:
    """
    Check whether the symptom strongly suggests the opposite transmission.

    Returns:
      valid: selected transmission and symptom are not in conflict.
      possible_mismatch: strong opposite-transmission wording was found.
      unclear: symptom is shared/ambiguous; allow ML diagnosis to continue.
    """
    selected = _normalise_transmission(transmission_type)
    if selected is None:
        return ValidationResult(
            status="valid",
            selected_transmission=str(transmission_type or ""),
            detected_transmission=None,
            message="Please select Manual or Automatic transmission.",
        )

    text = re.sub(r"\s+", " ", str(symptom or "").casefold()).strip()
    manual_matches = _find_matches(text, _MANUAL_PATTERNS)
    automatic_matches = _find_matches(text, _AUTOMATIC_PATTERNS)

    # If the user explicitly mentions both kinds of systems, do not guess.
    if manual_matches and automatic_matches:
        return ValidationResult(
            status="unclear",
            selected_transmission=selected,
            detected_transmission=None,
            message=(
                "Your description contains details associated with both "
                "transmission types. Please check the vehicle details; "
                "the diagnosis can continue, but the symptom may need clarification."
            ),
            matched_terms=manual_matches + automatic_matches,
        )

    opposite_matches = (
        manual_matches if selected == "Automatic" else automatic_matches
    )
    opposite = "Manual" if selected == "Automatic" else "Automatic"

    if opposite_matches:
        return ValidationResult(
            status="possible_mismatch",
            selected_transmission=selected,
            detected_transmission=opposite,
            message=(
                f"Your symptom description includes wording commonly associated "
                f"with a {opposite.lower()} transmission, but you selected "
                f"{selected}. Please check the transmission selection or edit "
                f"your symptom description before continuing."
            ),
            matched_terms=opposite_matches,
        )

    # No strong conflict found. Shared and uncertain symptoms should pass.
    return ValidationResult(
        status="valid",
        selected_transmission=selected,
        detected_transmission=selected,
        message="No clear transmission mismatch detected.",
    )


if __name__ == "__main__":
    examples = [
        ("My clutch pedal feels soft and stays on the floor.", "Automatic"),
        ("The car jerks when selecting Drive.", "Manual"),
        ("The engine vibrates when idling.", "Automatic"),
        ("There is a noise from the gearbox.", "Manual"),
        ("The clutch is slipping.", "Automatic"),
        ("The CVT makes a whining noise.", "Manual"),
    ]
    for example_symptom, selected_type in examples:
        result = validate_transmission_symptom(example_symptom, selected_type)
        print(
            f"{selected_type:9} | {result.status:17} | "
            f"{example_symptom} | {result.message}"
        )
