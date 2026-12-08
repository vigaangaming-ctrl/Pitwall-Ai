import re
import unicodedata


_RACE_KEY_ALIASES = {
    "albert park": "australian",
    "baku": "azerbaijan",
    "hungary": "hungarian",
    "imola": "emilia romagna",
    "interlagos": "sao paulo",
    "monza": "italian",
    "red bull ring": "austrian",
    "silverstone": "british",
    "spa": "belgian",
    "spa francorchamps": "belgian",
    "spielberg": "austrian",
    "zandvoort": "dutch",
}


def normalize_race_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = normalized.encode("ascii", "ignore").decode("ascii").lower()
    normalized = normalized.replace("_", " ").replace("-", " ")
    normalized = re.sub(r"\bgrand prix\b|\bgp\b", " ", normalized)
    normalized = " ".join(normalized.split())
    return _RACE_KEY_ALIASES.get(normalized, normalized)
