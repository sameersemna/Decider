import base64
import json
import math

import pytest

from decider.schema import (
    MAX_IMAGE_BYTES,
    DeciderValidationError,
    answer_from_distribution,
    candidates,
    entropy_confidence,
    load_images,
    normalize_distribution,
    normalize_questions,
    normalize_state,
    sniff_mime,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff" + b"\x00" * 32
WEBP = b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 32


@pytest.mark.parametrize(
    ("questions", "expected"),
    [
        (
            '{"q":{"type":"noul","instructions":"Proceed?"}}',
            {"q": {"type": "noul", "instructions": "Proceed?"}},
        ),
        (
            {"q": {"type": "choice", "instructions": "Team?", "criteria": ["billing", "infra"]}},
            {"q": {"type": "choice", "instructions": "Team?", "criteria": {"billing": None, "infra": None}}},
        ),
        (
            {"q": {"type": "score", "instructions": "Urgency?", "criteria": ["low", "high"]}},
            {"q": {"type": "score", "instructions": "Urgency?", "criteria": ["low", "high"]}},
        ),
    ],
)
def test_normalize_questions_supported_shapes(questions, expected):
    assert normalize_questions(questions) == expected


def test_normalize_questions_rejects_invalid_json_and_limits():
    with pytest.raises(DeciderValidationError, match="valid JSON"):
        normalize_questions("{")
    with pytest.raises(DeciderValidationError, match="non-empty"):
        normalize_questions([])
    with pytest.raises(DeciderValidationError, match="at most 64"):
        normalize_questions({
            f"q{i}": {"type": "noul", "instructions": "?"}
            for i in range(65)
        })


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        ({"bad name!": {"type": "noul", "instructions": "?"}}, "question name"),
        ({"q": "bad"}, "must be an object"),
        ({"q": {"type": "noul"}}, "instructions"),
        ({"q": {"type": "noul", "instructions": 42}}, "instructions"),
        ({"q": {"type": "noul", "instructions": "?", "criteria": []}}, "true.*false"),
        ({"q": {"type": "noul", "instructions": "?", "criteria": {"yes": "yes"}}}, "true.*false"),
        ({"q": {"type": "choice", "instructions": "?", "criteria": []}}, "2-255"),
        ({"q": {"type": "choice", "instructions": "?", "criteria": {"": "blank", "b": "valid"}}}, "blank option"),
        ({"q": {"type": "score", "instructions": "?", "criteria": ["only"]}}, "2-10"),
        ({"q": {"type": "unknown", "instructions": "?"}}, "use 'noul'"),
    ],
)
def test_normalize_questions_rejects_bad_shapes(questions, message):
    with pytest.raises(DeciderValidationError, match=message):
        normalize_questions(questions)


def test_normalize_questions_choice_limits_and_noul_criteria():
    choices = {f"option{i}": str(i) for i in range(255)}
    assert len(normalize_questions({
        "q": {"type": "choice", "instructions": "?", "criteria": choices}
    })["q"]["criteria"]) == 255
    with pytest.raises(DeciderValidationError, match="2-255"):
        normalize_questions({
            "q": {"type": "choice", "instructions": "?", "criteria": {
                f"option{i}": str(i) for i in range(256)
            }}
        })
    normalized = normalize_questions({
        "q": {"type": "noul", "instructions": "?", "criteria": {"true": "Yes", "false": "No"}}
    })
    assert normalized["q"]["criteria"] == {"true": "Yes", "false": "No"}


def test_normalize_state():
    assert normalize_state("  diff  ") == "  diff  "
    assert json.loads(normalize_state({"title": "Refund"})) == {"title": "Refund"}
    assert json.loads(normalize_state(["a", "b"])) == ["a", "b"]
    assert normalize_state(42) == "42"
    with pytest.raises(DeciderValidationError, match="required"):
        normalize_state(None)
    with pytest.raises(DeciderValidationError, match="blank"):
        normalize_state(" \n ")


@pytest.mark.parametrize(
    ("raw", "mime"),
    [
        (PNG, "image/png"),
        (JPEG, "image/jpeg"),
        (WEBP, "image/webp"),
        (b"GIF89a" + b"\x00" * 32, "image/gif"),
        (b"RIFF\x00\x00\x00\x00WAVE", "audio/wav"),
        (b"random bytes", "application/octet-stream"),
    ],
)
def test_sniff_mime(raw, mime):
    assert sniff_mime(raw) == mime


def test_load_images_accepts_paths_base64_and_data_urls(tmp_path):
    png_path = tmp_path / "image.png"
    png_path.write_bytes(PNG)
    images = load_images([
        str(png_path),
        base64.b64encode(JPEG).decode("ascii"),
        "data:image/webp;base64," + base64.b64encode(WEBP).decode("ascii"),
    ])
    assert [mime for _, mime in images] == ["image/png", "image/jpeg", "image/webp"]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([""], "image 0 is empty"),
        ([None], "image 0 is empty"),
        (["https://example.com/a.png"], "URLs are not supported"),
        ([base64.b64encode(PNG).decode("ascii")] * 5, "at most 4"),
        (["/no/such/file.png"], "neither an existing file"),
        ([base64.b64encode(b"GIF89a" + b"\x00" * 32).decode("ascii")], "unsupported image type 'image/gif'"),
        ([base64.b64encode(b"RIFF\x00\x00\x00\x00WAVE").decode("ascii")], "unsupported image type 'audio/wav'"),
        ([base64.b64encode(b"random").decode("ascii")], "unsupported image type 'application/octet-stream'"),
    ],
)
def test_load_images_rejects_bad_inputs(value, message):
    with pytest.raises(DeciderValidationError, match=message):
        load_images(value)


def test_load_images_rejects_size_limits():
    oversized = base64.b64encode(PNG + b"\x00" * (MAX_IMAGE_BYTES - len(PNG) + 1)).decode("ascii")
    with pytest.raises(DeciderValidationError, match="larger than 4 MiB"):
        load_images([oversized])

    raw = PNG + b"\x00" * (MAX_IMAGE_BYTES - len(PNG))
    encoded = base64.b64encode(raw).decode("ascii")
    with pytest.raises(DeciderValidationError, match="exceed 8 MiB"):
        load_images([encoded, encoded, encoded])


def test_candidates_and_entropy():
    assert candidates({"type": "noul", "instructions": "?"}) == ["false", "true"]
    assert candidates({"type": "choice", "instructions": "?", "criteria": {"a": None, "b": None}}) == ["a", "b"]
    assert candidates({"type": "score", "instructions": "?", "criteria": ["low", "high"]}) == ["0", "1"]
    assert entropy_confidence([1.0]) == 1.0
    assert entropy_confidence([0.5, 0.5]) == 0.0
    assert entropy_confidence([1.0, 0.0]) == 1.0


@pytest.mark.parametrize(
    ("raw", "keys", "expected"),
    [
        (None, ["a", "b"], {"a": 0.5, "b": 0.5}),
        ({"a": 3, "b": 1}, ["a", "b"], {"a": 0.75, "b": 0.25}),
        ({"a": -1, "b": "bad"}, ["a", "b"], {"a": 0.5, "b": 0.5}),
        ({"a": math.inf, "b": math.nan}, ["a", "b"], {"a": 0.5, "b": 0.5}),
        ({"a": 0, "b": 0}, ["a", "b"], {"a": 0.5, "b": 0.5}),
    ],
)
def test_normalize_distribution(raw, keys, expected):
    assert normalize_distribution(raw, keys) == expected


def test_answer_from_distribution_shapes_and_ties():
    noul = {"type": "noul", "instructions": "?"}
    assert answer_from_distribution(noul, {"false": 0.25, "true": 0.75}) == {
        "type": "noul",
        "noul": 0.75,
    }

    choice = {"type": "choice", "instructions": "?", "criteria": {"a": None, "b": None}}
    result = answer_from_distribution(choice, {"a": 0.5, "b": 0.5})
    assert result["choice"] == "a"
    assert result["probabilities"] == {"a": 0.5, "b": 0.5}

    score = {"type": "score", "instructions": "?", "criteria": ["low", "mid", "high"]}
    result = answer_from_distribution(score, {"0": 0.1, "1": 0.2, "2": 0.7})
    assert result["score"] == 1.6
    assert result["legend"] == {"0": "low", "1": "mid", "2": "high"}
