"""Human-readable company names for Dhan exchange segment and security ID pairs."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Final

_INSTRUMENTS_FILE: Final = Path(__file__).with_name("instruments.json")


@lru_cache(maxsize=1)
def _load_names() -> dict[str, str]:
    try:
        data = json.loads(_INSTRUMENTS_FILE.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()}
    except OSError:
        return {}


def instrument_name(exchange_segment: str, security_id: int) -> str:
    """Return the company name for ``exchange_segment:security_id``, or the raw key if unknown."""
    key = f"{exchange_segment}:{security_id}"
    return _load_names().get(key, key)
