"""Unit tests for the defensive JSON parser."""

from __future__ import annotations

import pytest

from app.core.utils.json_parser import parse_model_json


def test_parses_plain_json() -> None:
    assert parse_model_json('{"a": 1}') == {"a": 1}


def test_parses_fenced_json() -> None:
    raw = "Here you go:\n```json\n{\"a\": 1}\n```"
    assert parse_model_json(raw) == {"a": 1}


def test_parses_embedded_json() -> None:
    raw = "prefix {\"a\": 1, \"b\": [2, 3]} suffix"
    assert parse_model_json(raw) == {"a": 1, "b": [2, 3]}


@pytest.mark.parametrize("raw", ["", "   ", "not json", "[1, 2, 3]"])
def test_rejects_unparseable_or_non_object(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_model_json(raw)
