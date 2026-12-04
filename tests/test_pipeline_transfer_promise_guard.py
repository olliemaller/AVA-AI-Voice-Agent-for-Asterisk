"""Opt-in guard: a pipeline reply that promises a transfer without calling blind_transfer still transfers."""

from __future__ import annotations

import pytest

from src.engine import Engine

DESTINATIONS = {
    "maxwell": {"description": "Maxwell", "target": "107", "type": "extension"},
    "study": {"description": "the study", "target": "108", "type": "extension"},
    "main_bedroom": {"description": "the main bedroom", "target": "106", "type": "extension"},
    "sales_queue": None,
}


def _cfg(**overrides):
    cfg = {"enabled": True, "promise_guard": True, "destinations": DESTINATIONS}
    cfg.update(overrides)
    return cfg


ALLOWED = ["blind_transfer", "hangup_call"]


@pytest.mark.parametrize(
    "reply, destination",
    [
        ("I'll put you through to Maxwell straight away.", "maxwell"),
        ("Sure, putting you through to the study now.", "study"),
        ("Transferring you to the main bedroom.", "main_bedroom"),
        ("Connecting you with Maxwell now.", "maxwell"),
        ("No worries, I'll put you through to main bedroom.", "main_bedroom"),
    ],
)
def test_promise_naming_one_destination_becomes_blind_transfer(reply, destination):
    call = Engine._pipeline_transfer_promise_call(reply, _cfg(), ALLOWED)
    assert call is not None
    assert call["name"] == "blind_transfer"
    assert call["parameters"] == {"destination": destination}
    assert call["id"].startswith("transfer-promise-")


@pytest.mark.parametrize(
    "reply",
    [
        "Who would you like to speak to?",  # no promise
        "I'll put you through now.",  # promise but no destination named
        "I can put you through to Maxwell or the study, which would you like?",  # two destinations
        "Maxwell isn't available, can I take a message?",  # names one, no promise
        "I'll put you through to the pantry.",  # not a configured destination
        "",
    ],
)
def test_no_transfer_without_a_clear_single_promise(reply):
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(), ALLOWED) is None


def test_off_by_default_and_when_transfer_disabled():
    reply = "I'll put you through to Maxwell."
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(promise_guard=False), ALLOWED) is None
    cfg = _cfg()
    del cfg["promise_guard"]
    assert Engine._pipeline_transfer_promise_call(reply, cfg, ALLOWED) is None
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(enabled=False), ALLOWED) is None
    assert Engine._pipeline_transfer_promise_call(reply, None, ALLOWED) is None


def test_respects_agent_tool_permissions():
    reply = "I'll put you through to Maxwell."
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(), ["hangup_call"]) is None
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(), None) is None


def test_word_boundaries_avoid_partial_names():
    cfg = _cfg(destinations={"max": {"description": "Max"}})
    assert Engine._pipeline_transfer_promise_call("I'll put you through to Maxine.", cfg, ALLOWED) is None
    assert Engine._pipeline_transfer_promise_call("I'll put you through to Max.", cfg, ALLOWED) is not None


@pytest.mark.parametrize(
    "reply",
    [
        "I can't transfer you to Maxwell.",
        "I cannot put you through to the study right now.",
        "Would you like me to connect you to Maxwell?",
        "Do you want me to put you through to Maxwell",  # question without the question mark
        "I can put you through to Maxwell if you like.",
        "If you'd like, I'll put you through to Maxwell.",
        "Unfortunately I'm unable to transfer you to Maxwell.",
        "I'm not able to put you through to Maxwell, but I can take a message.",
        "Once I have your name, I'll put you through to Maxwell.",
        "Maxwell's line is busy. I'll put you through now.",  # promise sentence names no destination
    ],
)
def test_refusals_offers_and_conditions_never_transfer(reply):
    assert Engine._pipeline_transfer_promise_call(reply, _cfg(), ALLOWED) is None


def test_promise_sentence_is_found_among_others():
    reply = "Thanks, Alex. I'll put you through to Maxwell now. Please hold."
    call = Engine._pipeline_transfer_promise_call(reply, _cfg(), ALLOWED)
    assert call is not None and call["parameters"] == {"destination": "maxwell"}
    assert Engine._transfer_promise_sentence("Would you like me to connect you to Maxwell?") == ""
