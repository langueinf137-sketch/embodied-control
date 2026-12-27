"""Two-stage static OAuth 2.1 Authorization Server for Gemini App Custom MCP.

Spec compliance:
- RFC 9728 Protected Resource Metadata (/.well-known/oauth-protected-resource)
- RFC 8414 Authorization Server Metadata (/.well-known/oauth-authorization-server)
- RFC 7636 PKCE S256 (mandatory)
- RFC 9207 Authorization Server Issuer Identification (explicit `iss` query param)
- Static client_id + client_secret (no Dynamic Client Registration required)
- Strict redirect_uri allowlist matching Google's 6 official Gemini App callbacks
- Persistent Firestore token storage (no 7-day Google Testing refresh-token expiry)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import re
import secrets
import time
import urllib.parse
from typing import Any, Dict, Optional, Tuple

import httpx

from .config import GatewayConfig
from .store import BaseStateStore

# Official Gemini App / Google Assistant OAuth redirect callback domains.
GEMINI_REDIRECT_RE = re.compile(
    r"^https://oauth-redirect(?:-sandbox|-test)?\.googleusercontent\.com/[ra]/[^\s#]+$"
)
LOCALHOST_REDIRECT_RE = re.compile(r"^http://(?:127\.0\.0\.1|localhost)(?::\d+)?/[^\s#]*$")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
MAX_STATE_LEN = 16384
MAX_PASSKEY_FAILURES = 5
LOCKOUT_WINDOW_S = 900


def _sha256_hex(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def _pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def is_allowed_redirect_uri(uri: str, *, allow_localhost: bool = False) -> bool:
    if not uri or len(uri) > 2048:
        return False
    if GEMINI_REDIRECT_RE.match(uri):
        return True
    if allow_localhost and LOCALHOST_REDIRECT_RE.match(uri):
        return True
    return False


def append_query_params(url: str, params: Dict[str, str]) -> str:
    parsed = urllib.parse.urlsplit(url)
    existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    merged = existing + [(k, v) for k, v in params.items() if v is not None]
    new_query = urllib.parse.urlencode(merged)
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment)
    )


class OAuth2Service:
    """Implements OAuth 2.1 discovery, authorization, token exchange, and bearer checks."""

    def __init__(self, config: GatewayConfig, store: BaseStateStore) -> None:
        self.config = config
        self.store = store

    def issuer(self, request_base_url: Optional[str] = None) -> str:
        base = self.config.normalized_base_url()
        if base:
            return base
        return (request_base_url or "").rstrip("/")

    def protected_resource_metadata(
        self, resource_path: str = "", request_base_url: Optional[str] = None
    ) -> Dict[str, Any]:
        iss = self.issuer(request_base_url)
        resource = f"{iss}{resource_path}" if resource_path else iss
        return {
            "resource": resource,
            "authorization_servers": [iss],
            "bearer_methods_supported": ["header"],
            "scopes_supported": ["mcp:exec", "mcp:audit"],
        }

    def authorization_server_metadata(
        self, request_base_url: Optional[str] = None
    ) -> Dict[str, Any]:
        iss = self.issuer(request_base_url)
        return {
            "issuer": iss,
            "authorization_endpoint": f"{iss}/oauth/authorize",
            "token_endpoint": f"{iss}/oauth/token",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": [
                "client_secret_post",
                "client_secret_basic",
            ],
            "scopes_supported": ["mcp:exec", "mcp:audit"],
            "authorization_response_iss_parameter_supported": True,
        }

    def _match_client_id(self, client_id: str) -> Optional[str]:
        """Return client_role ('exec' or 'audit') if client_id matches a configured static client."""
        if self.config.mcp_client_id and hmac.compare_digest(
            client_id, self.config.mcp_client_id
        ):
            return "exec"
        if self.config.audit_mcp_client_id and hmac.compare_digest(
            client_id, self.config.audit_mcp_client_id
        ):
            return "audit"
        return None

    def validate_authorize_params(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        response_type: str,
        code_challenge: str,
        code_challenge_method: str,
        state: str,
        scope: str,
    ) -> Tuple[bool, str]:
        if not self._match_client_id(client_id):
            return False, "invalid_client"
        if response_type != "code":
            return False, "unsupported_response_type"
        if not is_allowed_redirect_uri(
            redirect_uri, allow_localhost=self.config.allow_localhost_redirects
        ):
            return False, "invalid_redirect_uri"
        if code_challenge_method != "S256" or not code_challenge or len(code_challenge) < 32:
            return False, "invalid_pkce_challenge"
        if len(state) > MAX_STATE_LEN:
            return False, "state_too_large"
        return True, ""

    def start_authorization(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        response_type: str,
        code_challenge: str,
        code_challenge_method: str,
        state: str,
        scope: str,
        request_base_url: Optional[str] = None,
    ) -> Tuple[str, Any]:
        """Validate params and return either ('redirect', google_url) or ('html', consent_page)."""
        ok, err = self.validate_authorize_params(
            client_id=client_id,
            redirect_uri=redirect_uri,
            response_type=response_type,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            state=state,
            scope=scope,
        )
        if not ok:
            return "error", err

        login_id = secrets.token_urlsafe(32)
        csrf_nonce = secrets.token_urlsafe(24)
        now = time.time()
        self.store.put_doc(
            "oauth_pending_logins",
            login_id,
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "code_challenge_method": code_challenge_method,
                "client_state": state,
                "scope": scope or "mcp:exec mcp:audit",
                "csrf_nonce": csrf_nonce,
                "created_at": now,
                "expires_at": now + 600,
            },
        )

        iss = self.issuer(request_base_url)
        if self.config.google_oidc_enabled:
            google_cb = f"{iss}/auth/google/callback"
            google_url = append_query_params(
                GOOGLE_AUTH_URL,
                {
                    "client_id": self.config.google_oauth_client_id,
                    "redirect_uri": google_cb,
                    "response_type": "code",
                    "scope": "openid email profile",
                    "state": login_id,
                    "prompt": "select_account",
                },
            )
            return "redirect", google_url

        if not self.config.owner_passkey:
            return "error", "owner_auth_not_configured"

        return "html", self.render_passkey_consent_html(
            login_id=login_id,
            csrf_nonce=csrf_nonce,
            scope=scope or "mcp:exec mcp:audit",
            error_msg="",
        )

    def render_passkey_consent_html(
        self,
        *,
        login_id: str,
        csrf_nonce: str,
        scope: str,
        error_msg: str = "",
    ) -> str:
        err_block = (
            f'<p style="color:#b91c1c;background:#fee2e2;padding:10px;border-radius:8px;">'
            f"{html.escape(error_msg)}</p>"
            if error_msg
            else ""
        )
        return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Embodied Control MCP — Owner Authorization</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background:#0f172a; color:#f8fafc; margin:0; padding:24px; }}
  .card {{ max-width:420px; margin:32px auto; background:#1e293b; border-radius:16px; padding:24px; box-shadow:0 12px 32px rgba(0,0,0,.35); }}
  h1 {{ font-size:1.25rem; margin:0 0 8px; }}
  p {{ color:#cbd5e1; font-size:0.92rem; line-height:1.5; }}
  input {{ width:100%; box-sizing:border-box; padding:12px; border-radius:10px; border:1px solid #475569; background:#0f172a; color:#f8fafc; font-size:1rem; margin:12px 0 16px; }}
  button {{ width:100%; padding:12px; border:0; border-radius:10px; background:#2563eb; color:#fff; font-weight:600; font-size:1rem; cursor:pointer; }}
  .meta {{ font-size:0.8rem; color:#94a3b8; margin-top:14px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>Authorize Embodied Control MCP</h1>
    <p>Confirm owner passkey to grant Gemini App access (scope: <code>{html.escape(scope)}</code>).</p>
    {err_block}
    <form method="post" action="/oauth/approve" onsubmit="var b=this.querySelector('button');b.disabled=true;b.textContent='Authorizing...';">
      <input type="hidden" name="login_id" value="{html.escape(login_id)}" />
      <input type="hidden" name="csrf_nonce" value="{html.escape(csrf_nonce)}" />
      <label for="passkey">Owner Passkey</label>
      <input id="passkey" name="passkey" type="password" autocomplete="current-password" required autofocus />
      <button type="submit">Approve &amp; Return to Gemini</button>
    </form>
    <p class="meta">Zero-trust OAuth 2.1 (PKCE S256 + RFC 9207 iss) · Single-owner gateway</p>
  </div>
</body>
</html>"""

    def complete_passkey_approval(
        self,
        *,
        login_id: str,
        csrf_nonce: str,
        passkey: str,
        request_base_url: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Verify owner passkey with brute-force lockout and issue one-time OAuth code."""
        now = time.time()
        guard = self.store.get_doc("oauth_rate_limit", "owner_passkey") or {}
        locked_until = float(guard.get("locked_until", 0) or 0)
        if locked_until > now:
            return "error", "temporarily_locked_too_many_failures"

        pending = self.store.get_doc("oauth_pending_logins", login_id)
        if not pending or float(pending.get("expires_at", 0)) < now:
            return "error", "expired_or_invalid_login_session"
        if not hmac.compare_digest(csrf_nonce, str(pending.get("csrf_nonce", ""))):
            return "error", "invalid_csrf_nonce"

        if not self.config.owner_passkey or not hmac.compare_digest(
            passkey.strip(), self.config.owner_passkey
        ):
            fails = int(guard.get("failures", 0)) + 1
            updates: Dict[str, Any] = {"failures": fails, "updated_at": now}
            if fails >= MAX_PASSKEY_FAILURES:
                updates["locked_until"] = now + LOCKOUT_WINDOW_S
            self.store.put_doc("oauth_rate_limit", "owner_passkey", updates)
            return (
                "retry_html",
                self.render_passkey_consent_html(
                    login_id=login_id,
                    csrf_nonce=csrf_nonce,
                    scope=str(pending.get("scope", "")),
                    error_msg=f"Invalid owner passkey ({fails}/{MAX_PASSKEY_FAILURES}).",
                ),
            )

        # Success: clear lockout; replay same redirect cleanly if mobile double-submits within 30s
        self.store.delete_doc("oauth_rate_limit", "owner_passkey")
        if pending.get("completed_redirect_url"):
            if float(pending.get("completed_at", 0) or 0) + 30.0 >= now:
                return "redirect", str(pending["completed_redirect_url"])
            return "error", "login_already_consumed"

        redirect_url = self._mint_auth_code_redirect(
            pending, owner_email=self.config.owner_email, request_base_url=request_base_url
        )
        self.store.update_doc(
            "oauth_pending_logins",
            login_id,
            {
                "completed_redirect_url": redirect_url,
                "completed_at": now,
                "expires_at": now + 30.0,
            },
        )
        return "redirect", redirect_url

    async def complete_google_oidc_callback(
        self,
        *,
        code: str,
        state: str,
        request_base_url: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Exchange Google OIDC code, verify id_token email == owner_email, issue Gateway code."""
        now = time.time()
        pending = self.store.consume_doc("oauth_pending_logins", state)
        if not pending or float(pending.get("expires_at", 0)) < now:
            return "error", "expired_or_invalid_oauth_state"

        iss = self.issuer(request_base_url)
        google_cb = f"{iss}/auth/google/callback"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": self.config.google_oauth_client_id,
                    "client_secret": self.config.google_oauth_client_secret,
                    "redirect_uri": google_cb,
                    "grant_type": "authorization_code",
                },
            )
            if resp.status_code != 200:
                return "error", "google_token_exchange_failed"
            tok_data = resp.json()
            raw_id_token = tok_data.get("id_token")
            if not raw_id_token:
                return "error", "missing_google_id_token"

        from google.auth.transport import requests as google_requests  # type: ignore
        from google.oauth2 import id_token as google_id_token  # type: ignore

        try:
            claims = google_id_token.verify_oauth2_token(
                raw_id_token,
                google_requests.Request(),
                self.config.google_oauth_client_id,
            )
        except Exception:
            return "error", "invalid_google_id_token"

        email = str(claims.get("email", "")).strip().lower()
        verified = bool(claims.get("email_verified"))
        if not verified or not self.config.owner_email or not hmac.compare_digest(
            email, self.config.owner_email
        ):
            return "error", "owner_email_mismatch"

        return "redirect", self._mint_auth_code_redirect(
            pending, owner_email=email, request_base_url=request_base_url
        )

    def _mint_auth_code_redirect(
        self,
        pending: Dict[str, Any],
        *,
        owner_email: str,
        request_base_url: Optional[str] = None,
    ) -> str:
        auth_code = secrets.token_urlsafe(32)
        now = time.time()
        self.store.put_doc(
            "oauth_auth_codes",
            auth_code,
            {
                "client_id": pending["client_id"],
                "redirect_uri": pending["redirect_uri"],
                "code_challenge": pending["code_challenge"],
                "code_challenge_method": pending["code_challenge_method"],
                "scope": pending.get("scope", "mcp:exec mcp:audit"),
                "owner_email": owner_email,
                "created_at": now,
                "expires_at": now + 300,
            },
        )
        iss = self.issuer(request_base_url)
        params: Dict[str, str] = {"code": auth_code, "iss": iss}
        if pending.get("client_state"):
            params["state"] = str(pending["client_state"])
        return append_query_params(str(pending["redirect_uri"]), params)

    def _verify_client_auth(
        self,
        *,
        authorization_header: Optional[str],
        form_client_id: Optional[str],
        form_client_secret: Optional[str],
    ) -> Optional[str]:
        """Verify static client_id + client_secret; return matched client_role or None."""
        cid = form_client_id or ""
        csec = form_client_secret or ""
        if authorization_header and authorization_header.lower().startswith("basic "):
            try:
                raw = base64.b64decode(authorization_header.split(" ", 1)[1].strip()).decode(
                    "utf-8"
                )
                b_cid, b_csec = raw.split(":", 1)
                cid = urllib.parse.unquote(b_cid)
                csec = urllib.parse.unquote(b_csec)
            except Exception:
                return None
        if (
            self.config.mcp_client_id
            and self.config.mcp_client_secret
            and hmac.compare_digest(cid, self.config.mcp_client_id)
            and hmac.compare_digest(csec, self.config.mcp_client_secret)
        ):
            return "exec"
        if (
            self.config.audit_mcp_client_id
            and self.config.audit_mcp_client_secret
            and hmac.compare_digest(cid, self.config.audit_mcp_client_id)
            and hmac.compare_digest(csec, self.config.audit_mcp_client_secret)
        ):
            return "audit"
        return None

    def exchange_token(
        self,
        *,
        grant_type: str,
        authorization_header: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        code: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        code_verifier: Optional[str] = None,
        refresh_token: Optional[str] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        client_role = self._verify_client_auth(
            authorization_header=authorization_header,
            form_client_id=client_id,
            form_client_secret=client_secret,
        )
        if not client_role:
            return 401, {"error": "invalid_client"}

        now = time.time()
        if grant_type == "authorization_code":
            if not code or not code_verifier or not redirect_uri:
                return 400, {"error": "invalid_request"}
            rec = self.store.consume_doc("oauth_auth_codes", code)
            if not rec or float(rec.get("expires_at", 0)) < now:
                return 400, {"error": "invalid_grant"}
            if self._match_client_id(str(rec.get("client_id", ""))) != client_role:
                return 400, {"error": "invalid_grant"}
            if rec.get("redirect_uri") != redirect_uri:
                return 400, {"error": "invalid_grant"}
            if not hmac.compare_digest(_pkce_s256(code_verifier), str(rec.get("code_challenge", ""))):
                return 400, {"error": "invalid_grant"}
            return 200, self._issue_token_pair(
                owner_email=str(rec.get("owner_email", "")),
                scope=str(rec.get("scope", "mcp:exec mcp:audit")),
                client_role=client_role,
            )

        if grant_type == "refresh_token":
            if not refresh_token:
                return 400, {"error": "invalid_request"}
            rt_hash = _sha256_hex(refresh_token)
            rec = self.store.get_doc("oauth_refresh_tokens", rt_hash)
            if not rec or rec.get("revoked") or float(rec.get("expires_at", 0)) < now:
                return 400, {"error": "invalid_grant"}
            # Rolling refresh: keep token valid without 7-day expiry
            self.store.update_doc(
                "oauth_refresh_tokens",
                rt_hash,
                {"last_used_at": now, "expires_at": now + self.config.refresh_token_ttl_s},
            )
            access_token = secrets.token_urlsafe(40)
            self.store.put_doc(
                "oauth_access_tokens",
                _sha256_hex(access_token),
                {
                    "owner_email": rec.get("owner_email", ""),
                    "scope": rec.get("scope", "mcp:exec mcp:audit"),
                    "client_role": rec.get("client_role", client_role),
                    "created_at": now,
                    "expires_at": now + self.config.access_token_ttl_s,
                    "revoked": False,
                },
            )
            return 200, {
                "access_token": access_token,
                "token_type": "Bearer",
                "expires_in": self.config.access_token_ttl_s,
                "refresh_token": refresh_token,
                "scope": rec.get("scope", "mcp:exec mcp:audit"),
            }

        return 400, {"error": "unsupported_grant_type"}

    def _issue_token_pair(
        self, *, owner_email: str, scope: str, client_role: str = "exec"
    ) -> Dict[str, Any]:
        now = time.time()
        access_token = secrets.token_urlsafe(40)
        refresh_token = secrets.token_urlsafe(48)
        self.store.put_doc(
            "oauth_access_tokens",
            _sha256_hex(access_token),
            {
                "owner_email": owner_email,
                "scope": scope,
                "client_role": client_role,
                "created_at": now,
                "expires_at": now + self.config.access_token_ttl_s,
                "revoked": False,
            },
        )
        self.store.put_doc(
            "oauth_refresh_tokens",
            _sha256_hex(refresh_token),
            {
                "owner_email": owner_email,
                "scope": scope,
                "client_role": client_role,
                "created_at": now,
                "expires_at": now + self.config.refresh_token_ttl_s,
                "revoked": False,
            },
        )
        return {
            "access_token": access_token,
            "token_type": "Bearer",
            "expires_in": self.config.access_token_ttl_s,
            "refresh_token": refresh_token,
            "scope": scope,
        }

    def verify_bearer(self, authorization_header: Optional[str]) -> Optional[Dict[str, Any]]:
        if not authorization_header or not authorization_header.lower().startswith("bearer "):
            return None
        token = authorization_header.split(" ", 1)[1].strip()
        if not token:
            return None
        rec = self.store.get_doc("oauth_access_tokens", _sha256_hex(token))
        if not rec or rec.get("revoked"):
            return None
        if float(rec.get("expires_at", 0)) < time.time():
            return None
        return rec
