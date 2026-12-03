import pytest

from aware.examples.casting import (
    CastingBrief,
    CastingProfile,
    assess_casting,
    director_case,
    run_campaign,
)


def test_casting_returns_probability_for_incomplete_profile_and_fixed_threshold():
    brief = CastingBrief("Actor who can speak French", "Prefers stage experience")
    empty = CastingProfile()

    def predictor(requirements, photos, text):
        return 0.7

    assert assess_casting(brief, empty, predictor) == {"decision": "oui", "probability": 0.7}
    assert assess_casting(brief, empty, lambda requirements, photos, text: 0.69) == {
        "decision": "non",
        "probability": 0.69,
    }


def test_preferences_cannot_lower_core_probability():
    brief = CastingBrief("Actor who can speak French", "Prefers stage experience")
    profile = CastingProfile(("photo://first",), "Speaks French")
    result = assess_casting(
        brief,
        profile,
        lambda requirements, photos, text: 0.7,
        preference_bonus=lambda preferences, profile: 0.0,
    )
    assert result == {"decision": "oui", "probability": 0.7}


def test_director_labels_drive_probability_benchmark(tmp_path):
    cases = (
        director_case("one", CastingBrief("French speaker"), CastingProfile(text="French"), True),
        director_case("two", CastingBrief("French speaker"), CastingProfile(), False),
    )

    def predictor(requirements, photos, text):
        return 0.8 if text else 0.2

    report = run_campaign(tmp_path / "casting.sqlite3", "director-test", cases, predictor)
    metrics = report.metrics["fixed-threshold"]
    assert metrics["brier_denominator"] == 2
    assert metrics["brier_score"] == pytest.approx(0.04)
    assert metrics["accuracy"] == 1
