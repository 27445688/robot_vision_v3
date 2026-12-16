"""Thin v2 compatibility adapter allowing gradual migration for Embedded & AnnieHarbor."""

from vision_v3.compat.v2_adapter import (
    FACTS_LIMIT,
    LegacyV2CompatAdapter,
    fit_v2_facts_budget,
    validate_v2_facts,
)

__all__ = [
    "FACTS_LIMIT",
    "LegacyV2CompatAdapter",
    "fit_v2_facts_budget",
    "validate_v2_facts",
]
