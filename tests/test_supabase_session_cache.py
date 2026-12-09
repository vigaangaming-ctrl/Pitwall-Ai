from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from backend import main as backend_main
from engine.supabase_config import normalize_supabase_url


class FakeSupabaseQuery:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def select(self, _columns: str) -> "FakeSupabaseQuery":
        return self

    def eq(self, _column: str, _value: Any) -> "FakeSupabaseQuery":
        return self

    def limit(self, _count: int) -> "FakeSupabaseQuery":
        return self

    def order(self, _column: str) -> "FakeSupabaseQuery":
        return self

    def execute(self) -> SimpleNamespace:
        return SimpleNamespace(data=self.rows)


class FakeSupabaseClient:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def table(self, _name: str) -> FakeSupabaseQuery:
        return FakeSupabaseQuery(self.rows)


def _cached_model() -> dict[str, Any]:
    return {
        "circuit": "Bahrain Grand Prix",
        "total_laps": 57,
        "target_driver": "VER",
        "target_driver_number": 1,
        "compound_models": {},
        "drivers": {},
        "race_summary": [],
        "weather_summary": {},
    }


def test_normalize_supabase_url_removes_rest_api_suffix() -> None:
    assert normalize_supabase_url("https://example.supabase.co/rest/v1/") == "https://example.supabase.co"


def test_cached_model_selects_requested_driver_without_mutating_cache() -> None:
    model = _cached_model()
    model.update({
        "target_driver": "VER",
        "target_driver_number": 1,
        "drivers": {"16": {"driver_name": "LEC", "team_name": "Ferrari"}},
        "driver_lap_baselines": {"16": [{"lap": 1}]},
        "race_summary": [{
            "driver_number": 16,
            "driver_name": "LEC",
            "driver_clean_race_time_seconds": 5400.0,
            "strategy": {"stints": [{"start_lap": 1, "end_lap": 57}]},
        }],
    })

    selected = backend_main._prepare_cached_session_model(model, target_driver_code="LEC")

    assert selected["target_driver"] == "LEC"
    assert selected["target_driver_number"] == 16
    assert selected["target_driver_total_time_seconds"] == 5400.0
    assert selected["driver_actual_strategy"] == [{"start_lap": 1, "end_lap": 57}]
    assert selected["driver_lap_baseline"] == [{"lap": 1}]
    assert model["target_driver_number"] == 1


def test_session_load_uses_supabase_before_fastf1(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _cached_model()
    monkeypatch.setattr(backend_main, "supabase_client", FakeSupabaseClient([{"session_data": model}]))
    monkeypatch.setattr(
        backend_main,
        "process_completed_race",
        lambda **_kwargs: pytest.fail("FastF1 should not run when Supabase has the session."),
    )
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    response = backend_main.load_session_model(
        backend_main.SessionLoadRequest(year=2024, grand_prix="Bahrain Grand Prix")
    )

    assert response["circuit"] == "Bahrain Grand Prix"
    assert response["total_laps"] == 57


def test_session_load_falls_back_when_supabase_has_no_session(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _cached_model()
    monkeypatch.setattr(backend_main, "SUPABASE_URL", None)
    monkeypatch.setattr(backend_main, "supabase_client", FakeSupabaseClient([]))
    monkeypatch.setattr(backend_main, "process_completed_race", lambda **_kwargs: model)
    monkeypatch.setattr(backend_main, "ACTIVE_RACE_MODEL", None)

    response = backend_main.load_session_model(
        backend_main.SessionLoadRequest(year=2024, grand_prix="Bahrain Grand Prix")
    )

    assert response["circuit"] == "Bahrain Grand Prix"
    assert backend_main.ACTIVE_RACE_MODEL is model


def test_configured_supabase_missing_session_does_not_fall_back_to_fastf1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(backend_main, "supabase_client", FakeSupabaseClient([]))
    monkeypatch.setattr(
        backend_main,
        "process_completed_race",
        lambda **_kwargs: pytest.fail("FastF1 must not run when Supabase is configured."),
    )

    with pytest.raises(backend_main.HTTPException) as error:
        backend_main.load_session_model(
            backend_main.SessionLoadRequest(year=2024, grand_prix="Bahrain Grand Prix")
        )

    assert error.value.status_code == 404
    assert "No stored race session found" in error.value.detail


def test_available_sessions_reads_supabase_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        backend_main,
        "supabase_client",
        FakeSupabaseClient([
            {"round_number": 1, "grand_prix": "Bahrain Grand Prix", "country": "Bahrain"}
        ]),
    )
    monkeypatch.setattr(
        backend_main.fastf1,
        "get_event_schedule",
        lambda _year: pytest.fail("FastF1 should not run when Supabase has race listings."),
    )

    response = backend_main.available_sessions(2024)

    assert response == {
        "year": 2024,
        "races": [
            {"round": 1, "grand_prix": "Bahrain Grand Prix", "country": "Bahrain"}
        ],
    }


def test_configured_supabase_available_sessions_never_falls_back_to_fastf1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend_main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(backend_main, "supabase_client", FakeSupabaseClient([]))
    monkeypatch.setattr(
        backend_main.fastf1,
        "get_event_schedule",
        lambda _year: pytest.fail("FastF1 must not run when Supabase is configured."),
    )

    assert backend_main.available_sessions(2024) == {"year": 2024, "races": []}


def test_session_loading_rejects_seasons_before_2024() -> None:
    with pytest.raises(ValueError):
        backend_main.SessionLoadRequest(year=2023, grand_prix="Bahrain Grand Prix")

    with pytest.raises(backend_main.HTTPException) as error:
        backend_main.available_sessions(2023)

    assert error.value.status_code == 422
