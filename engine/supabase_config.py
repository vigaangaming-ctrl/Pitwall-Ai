def normalize_supabase_url(url: str) -> str:
    normalized = url.rstrip("/")
    if normalized.endswith("/rest/v1"):
        normalized = normalized[:-len("/rest/v1")]
    return normalized
