"""OIDC login settings and identity checks. Pure: no network, no Authlib, easy to test."""

from collections.abc import Mapping
from dataclasses import dataclass

OIDC_KEYS = (
    "OKTA_ISSUER",
    "OKTA_CLIENT_ID",
    "OKTA_CLIENT_SECRET",
    "ALLOWED_SUBJECT",
    "PUBLIC_URL",
    "SESSION_SECRET",
)
MIN_SESSION_SECRET_LENGTH = 32

# Ask Okta for two factors on every sign-in, then verify it in the token. acr_values alone
# would let an existing Okta session that already met 2FA through without asking again,
# so the login route also sends prompt=login (FORCE_REAUTH) to make Okta ask every time.
REQUIRED_ACR = "urn:okta:loa:2fa:any"
FORCE_REAUTH = "login"


def _proves_mfa(claims: Mapping, required_acr: str) -> bool:
    """Okta signals MFA in two ways. Separate factors (password + passkey) list 'mfa' in amr.
    One multi-factor authenticator (a passkey or FastPass unlocked by biometrics) may list only
    'pop' in amr, but acr then confirms the two-factor assurance level the app asked for."""
    amr = claims.get("amr")
    if isinstance(amr, list) and "mfa" in amr:
        return True
    return bool(required_acr) and claims.get("acr") == required_acr


class LoginRejected(Exception):
    """Okta signed someone in, but this app doesn't let them use it."""


@dataclass(frozen=True)
class OidcConfig:
    issuer: str
    client_id: str
    client_secret: str
    allowed_subject: str
    public_url: str
    session_secret: str

    @property
    def metadata_url(self) -> str:
        return f"{self.issuer}/.well-known/openid-configuration"

    @property
    def redirect_uri(self) -> str:
        return f"{self.public_url}/auth"


def load_oidc_config(env: Mapping[str, str]) -> OidcConfig | None:
    """None if OIDC isn't configured at all. Partial or unsafe settings are an error,
    never a silent fallback to a weaker login."""
    values = {key: env.get(key, "").strip() for key in OIDC_KEYS}
    if not any(values.values()):
        return None
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise ValueError(f"OIDC is partly configured; missing in .env: {', '.join(missing)}")
    for key in ("OKTA_ISSUER", "PUBLIC_URL"):
        if not values[key].startswith("https://"):
            raise ValueError(f"{key} must start with https://")
    if len(values["SESSION_SECRET"]) < MIN_SESSION_SECRET_LENGTH:
        raise ValueError(f"SESSION_SECRET must be at least {MIN_SESSION_SECRET_LENGTH} characters")
    return OidcConfig(
        issuer=values["OKTA_ISSUER"].rstrip("/"),
        client_id=values["OKTA_CLIENT_ID"],
        client_secret=values["OKTA_CLIENT_SECRET"],
        allowed_subject=values["ALLOWED_SUBJECT"],
        public_url=values["PUBLIC_URL"].rstrip("/"),
        session_secret=values["SESSION_SECRET"],
    )


def check_identity(claims: Mapping, allowed_subject: str, required_acr: str) -> dict[str, str]:
    """Authorization, after authentication. Authlib has already verified the ID token's
    signature, issuer, audience, expiry, and nonce. This decides whether that person may use this app.
    It matches on 'sub', Okta's permanent user ID, not on email, which can change or be unverified."""
    sub = str(claims.get("sub", ""))
    if not sub or sub != allowed_subject:
        raise LoginRejected("this account is not allowed to use Speech Coach")
    if not _proves_mfa(claims, required_acr):
        raise LoginRejected("sign-in did not use multi-factor authentication")
    email = str(claims.get("email", ""))
    return {"sub": sub, "email": email, "name": str(claims.get("name", email or sub))}


def session_identity(session_user: Mapping | None, allowed_subject: str) -> str | None:
    """Who is signed in, re-checked on every request, so changing the allowlist
    ends existing sessions immediately instead of when the cookie expires."""
    if not session_user or session_user.get("sub") != allowed_subject:
        return None
    return session_user.get("email") or session_user["sub"]

