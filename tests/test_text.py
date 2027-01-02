import pytest

from tunewright.text import clean_text, normalize_label, ticket_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<p>Hello <b>World</b></p>", "hello world"),
        ("mail me: Ana.B+1@example.co.uk now", "mail me: <email> now"),
        ("call +1 555 123 4567 today", "call <phone> today"),
        ("see https://example.com/a?b=1 please", "see <url> please"),
        ("  lots \n\t of   space ", "lots of space"),
        (None, ""),
        ("<DIV class=x>a&nbsp;&amp;&nbsp;b</DIV>", "a & b"),
        ("under < 5 minutes > 3", "under < 5 minutes > 3"),
        ("ring 555.123.4567", "ring <phone>"),
        ("order 1234567 is late", "order 1234567 is late"),
        ("order #24528 is late", "order #24528 is late"),
    ],
)
def test_clean_text(raw: str | None, expected: str) -> None:
    assert clean_text(raw) == expected


def test_ticket_text_joins_subject_and_body() -> None:
    assert ticket_text("Refund", "<p>Please refund me</p>") == "refund . please refund me"
    assert ticket_text("", "") == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("BILLING ", "billing"), ("Bug", "bug_report"), ("idea", "feature_request"), ("other", None), (None, None)],
)
def test_normalize_label(raw: str | None, expected: str | None) -> None:
    assert normalize_label(raw) == expected
