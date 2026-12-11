import pytest

from speech_coach.oidc import (
    REQUIRED_ACR,
    LoginRejected,
    check_identity,
    load_oidc_config,
    session_identity,
)

ENV = {
    "OKTA_ISSUER": "https://example.okta.com/",
    "OKTA_CLIENT_ID": "client_id",
    "OKTA_CLIENT_SECRET": "client_secret",
    "ALLOWED_SUBJECT": "00u123",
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


def test_config_normalises_urls() -> None:
    config = load_oidc_config(ENV)
    assert config.redirect_uri == "https://pc.example.ts.net/auth"
    assert config.metadata_url == "https://example.okta.com/.well-known/openid-configuration"
    assert config.allowed_subject == "00u123"


def test_allowed_user_with_mfa_gets_in() -> None:
    assert check_identity(GOOD_CLAIMS, "00u123", REQUIRED_ACR)["sub"] == "00u123"


def test_unverified_email_does_not_matter_when_matching_on_subject() -> None:
    assert check_identity(GOOD_CLAIMS | {"email_verified": False}, "00u123", REQUIRED_ACR)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"sub": "00uSOMEONEELSE"}, "not allowed"),
        ({"sub": ""}, "not allowed"),
        ({"amr": ["pwd"]}, "multi-factor"),
        ({"amr": "not-mfa"}, "multi-factor"),
        ({"amr": ["pop"]}, "multi-factor"),
        ({"amr": ["pop"], "acr": "urn:okta:loa:1fa:any"}, "multi-factor"),
    ],
)
def test_rejected_sign_ins(change: dict, reason: str) -> None:
    with pytest.raises(LoginRejected, match=reason):
        check_identity(GOOD_CLAIMS | change, "00u123", REQUIRED_ACR)


def test_missing_amr_claim_fails_closed() -> None:
    claims = {key: value for key, value in GOOD_CLAIMS.items() if key != "amr"}
    with pytest.raises(LoginRejected, match="multi-factor"):
        check_identity(claims, "00u123", REQUIRED_ACR)


def test_one_multi_factor_authenticator_passes_via_acr() -> None:
    # A passkey or FastPass unlocked by biometrics: amr says only "pop", acr confirms 2FA
    claims = GOOD_CLAIMS | {"amr": ["pop"], "acr": REQUIRED_ACR}
    assert check_identity(claims, "00u123", REQUIRED_ACR)


def test_empty_required_acr_never_matches() -> None:
    claims = GOOD_CLAIMS | {"amr": ["pop"], "acr": ""}
    with pytest.raises(LoginRejected, match="multi-factor"):
        check_identity(claims, "00u123", "")


def test_no_session_means_not_signed_in() -> None:
    assert session_identity(None, "00u123") is None


def test_allowed_session_is_recognised() -> None:
    assert session_identity({"sub": "00u123", "email": "me@example.com"}, "00u123") == "me@example.com"


def test_session_ends_when_user_is_no_longer_allowed() -> None:
    # Signed in earlier, then removed from ALLOWED_SUBJECT: refused on the next request
    assert session_identity({"sub": "00u123", "email": "me@example.com"}, "00uOTHER") is None
