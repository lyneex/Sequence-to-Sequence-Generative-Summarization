"""Tests for the factual-consistency audit."""

from __future__ import annotations

from backend.app.services.faithfulness import FaithfulnessService


def test_faithful_summary_scores_high():
    service = FaithfulnessService()
    source = (
        "The Indian Space Research Organisation said on Friday that 1,200 new cases were "
        "reported and 15 people died. ISRO added that all systems were healthy."
    )
    summary = "ISRO reported 1,200 new cases and 15 deaths."
    report = service.analyze(source, summary, "en")
    assert report.score >= 0.7
    assert report.unsupported_numbers == []
    assert report.verdict in {"faithful", "mostly_faithful"}


def test_unsupported_number_is_flagged():
    service = FaithfulnessService()
    source = "The ministry reported 1,200 new cases and 15 deaths on Thursday."
    summary = "The ministry reported 5,000 new cases and 15 deaths."
    report = service.analyze(source, summary, "en")
    assert "5000" in report.unsupported_numbers
    assert report.components["numbers"].score < 1.0


def test_devanagari_digits_are_normalised():
    service = FaithfulnessService()
    source = "देश में 1,200 नए मामले सामने आए और 15 लोगों की मौत हुई।"
    summary = "देश में १,२०० नए मामले और १५ मौतें।"
    report = service.analyze(source, summary, "hi")
    assert report.unsupported_numbers == []


def test_summary_only_negation_is_flagged():
    service = FaithfulnessService()
    source = "The vaccine is safe and effective for adults."
    summary = "The vaccine is not safe for adults."
    report = service.analyze(source, summary, "en")
    assert report.negation_mismatch is True
    assert report.components["negation"].score == 0.0


def test_indic_inflection_is_treated_as_supported():
    service = FaithfulnessService()
    source = (
        "जम्मू एवं कश्मीर के अनंतनाग जिले में शनिवार को सुरक्षाबलों के साथ "
        "मुठभेड़ में दो आतंकवादियों को मार गिराया गया।"
    )
    summary = "अनंतनाग में सुरक्षाबलों के साथ मुठभेड़ में दो आतंकवादी ढेर"
    report = service.analyze(source, summary, "hi")
    # "आतंकवादी" and "आतंकवादियों" share the same stem; only "ढेर" is a genuine
    # abstractive addition here.
    assert "आतंकवादी" not in report.unsupported_terms
    assert report.verdict in {"mostly_faithful", "faithful"}


def test_empty_input_is_unsupported():
    service = FaithfulnessService()
    report = service.analyze("", "something", "en")
    assert report.verdict == "unsupported"
    assert report.score == 0.0


def test_sentence_level_support_is_returned():
    service = FaithfulnessService()
    source = "The rover will study lunar soil for two weeks. ISRO completed final checks."
    summary = "The rover will study lunar soil. A new planet was discovered."
    report = service.analyze(source, summary, "en")
    assert len(report.sentence_support) == 2
    assert report.sentence_support[0].score > report.sentence_support[1].score
