import pytest

from speech_coach.oidc import LoginRejected, check_identity, load_oidc_config

ENV = {
    "OKTA_ISSUER": "https://example.okta.com",
    "OKTA_CLIENT_ID": "client_id",
    "OKTA_CLIENT_SECRET": "client_secret",
    "ALLOWED_EMAIL": "Me@Example.com",
    "PUBLIC_URL": "https://pc.example.ts.net/",
    "SESSION_SECRET": "x" * 43,
}
GOOD_CLAIMS = {
    "sub": "00u123",
    "email": "me@example.com",
    "email_verified": True,
    "amr": ["pwd", "mfa"],
    "name": "Me",
}


def test_not_configured_at_all_means_none() -> None:
    assert load_oidc_config({}) is None


def test_partial_config_is_an_error_not_a_fallback() -> None:
    with pytest.raises(ValueError, match="OKTA_CLIENT_SECRET"):
        load_oidc_config(ENV | {"OKTA_CLIENT_SECRET": ""})


def test_urls_must_be_https() -> None:
    with pytest.raises(ValueError, match="https"):
        load_oidc_config(ENV | {"PUBLIC_URL": "http://pc.example.ts.net"})


def test_short_session_secret_is_rejected() -> None:
    with pytest.raises(ValueError, match="SESSION_SECRET"):
        load_oidc_config(ENV | {"SESSION_SECRET": "too-short"})


def test_config_normalises_urls_and_email() -> None:
    config = load_oidc_config(ENV)
    assert config.redirect_uri == "https://pc.example.ts.net/auth"
    assert config.metadata_url == "https://example.okta.com/.well-known/openid-configuration"
    assert config.allowed_email == "me@example.com"


def test_allowed_user_with_mfa_gets_in() -> None:
    assert check_identity(GOOD_CLAIMS, "me@example.com")["email"] == "me@example.com"


def test_email_comparison_ignores_case() -> None:
    assert check_identity(GOOD_CLAIMS | {"email": "ME@Example.com"}, "me@example.com")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"email": "someone@example.com"}, "not allowed"),
        ({"email": ""}, "not allowed"),
        ({"email_verified": False}, "not verified"),
        ({"amr": ["pwd"]}, "multi-factor"),
        ({"sub": ""}, "subject"),
    ],
)
def test_rejected_sign_ins(change: dict, reason: str) -> None:
    with pytest.raises(LoginRejected, match=reason):
        check_identity(GOOD_CLAIMS | change, "me@example.com")


def test_missing_amr_claim_fails_closed() -> None:
    claims = {key: value for key, value in GOOD_CLAIMS.items() if key != "amr"}
    with pytest.raises(LoginRejected, match="multi-factor"):
        check_identity(claims, "me@example.com")

