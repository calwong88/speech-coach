"""OIDC login settings and identity checks. Pure: no network, no Authlib, easy to test."""
from collections.abc import Mapping
from dataclasses import dataclass

OIDC_KEYS = (
    "OKTA_ISSUER",
    "OKTA_CLIENT_ID",
    "OKTA_CLIENT_SECRET",
    "ALLOWED_EMAIL",
    "PUBLIC_URL",
    "SESSION_SECRET",
)
MIN_SESSION_SECRET_LENGTH = 32


class LoginRejected(Exception):
    """Okta signed someone in, but this app doesn't let them use it."""


@dataclass(frozen=True)
class OidcConfig:
    issuer: str
    client_id: str
    client_secret: str
    allowed_email: str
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
        allowed_email=values["ALLOWED_EMAIL"].lower(),
        public_url=values["PUBLIC_URL"].rstrip("/"),
        session_secret=values["SESSION_SECRET"],
    )


def check_identity(claims: Mapping, allowed_email: str) -> dict[str, str]:
    """Authorization, after authentication. Authlib has already verified the ID token's
    signature, issuer, audience, expiry, and nonce. This decides whether that person may use this app."""
    email = str(claims.get("email", "")).lower()
    if not email or email != allowed_email.lower():
        raise LoginRejected("this account is not allowed to use Speech Coach")
    if claims.get("email_verified") is not True:
        raise LoginRejected("the account's email address is not verified")
    if "mfa" not in claims.get("amr", []):
        raise LoginRejected("sign-in did not use multi-factor authentication")
    sub = claims.get("sub")
    if not sub:
        raise LoginRejected("the ID token has no subject")
    return {"sub": str(sub), "email": email, "name": str(claims.get("name", email))}

