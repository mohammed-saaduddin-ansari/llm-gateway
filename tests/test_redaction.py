import pytest

from llm_gateway.redaction import preview, redact


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("mail me at jane.doe+x@example.co.uk please", "email"),
        ("key sk-ant-api03-" + "a" * 40, "anthropic_key"),
        ("key sk-proj-" + "b" * 40, "openai_key"),
        ("AKIA" + "ABCDEFGHIJKLMNOP", "aws_access_key"),
        ("ghp_" + "c" * 36, "github_token"),
        ("Authorization: Bearer abcdefghijklmnop1234", "bearer_token"),
        ("password=hunter2!", "credential_assignment"),
        ("card 4111 1111 1111 1111 exp", "card_number"),
        ("call +44 20 7946 0958 now", "phone"),
        ("host 10.20.30.40 down", "ipv4"),
        (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "jwt",
        ),
        ("-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----", "private_key"),
    ],
)
def test_rules_match(text: str, rule: str) -> None:
    out, counts = redact(text)
    assert counts[rule] == 1, (out, counts)
    assert f"[REDACTED:{rule}]" in out


def test_luhn_check_avoids_false_positive_on_order_numbers() -> None:
    out, counts = redact("order 1234 5678 9012 3456 shipped")
    assert counts["card_number"] == 0
    assert "1234 5678 9012 3456" in out


def test_keeps_assignment_prefix() -> None:
    out, _ = redact("api_key: s3cr3t-value")
    assert out == "api_key: [REDACTED:credential_assignment]"


def test_plain_text_untouched() -> None:
    text = "The deploy at 14:05 rolled back 3 pods in eu-west-1."
    assert redact(text) == (text, {})


def test_preview_redacts_before_truncating() -> None:
    text = "x" * 10 + " contact a@b.io " + "y" * 100
    out = preview(text, 30)
    assert "a@b.io" not in out
    assert out.endswith("chars]")
