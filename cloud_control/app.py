"""FastAPI ASGI entrypoint for the Phase 20-23 zero-cost dual-path MCP gateway."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, Form, Header, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from .colab_dispatcher import ColabJobDispatcher
from .config import GatewayConfig, load_gateway_config
from .drive_client import DriveClient
from .github_client import GitHubClient
from .mcp_server import EmbodiedMCPServer
from .oauth2 import OAuth2Service
from .store import BaseStateStore, create_state_store


def _request_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}".rstrip("/")


def create_app(
    config: Optional[GatewayConfig] = None,
    store: Optional[BaseStateStore] = None,
    github: Optional[GitHubClient] = None,
    drive: Optional[DriveClient] = None,
    dispatcher: Optional[ColabJobDispatcher] = None,
) -> FastAPI:
    cfg = config or load_gateway_config()
    st = store or create_state_store(
        cfg.store_backend,
        cfg.gcp_project,
        pool_capacities=cfg.gpu_pool_capacities(),
    )
    gh = github or GitHubClient(cfg)
    drv = drive or DriveClient(cfg.drive_oauth, cfg.drive_root_folder)
    disp = dispatcher or ColabJobDispatcher(cfg)

    oauth = OAuth2Service(cfg, st)
    mcp = EmbodiedMCPServer(cfg, st, gh, drv, disp)

    app = FastAPI(
        title="Embodied Control MCP Gateway",
        version="0.23.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.config = cfg
    app.state.store = st
    app.state.oauth = oauth
    app.state.mcp = mcp

    @app.get("/healthz")
    @app.get("/status")
    async def healthz() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "embodied-mcp-gateway",
            "version": "0.23.0",
            "auth_mode": "google_oidc" if cfg.google_oidc_enabled else "owner_passkey",
            "drive_connected": drv.configured,
            "github_write_enabled": cfg.github_write_enabled,
            "gpu_pool_capacities": cfg.gpu_pool_capacities(),
            "hard_cu_budget_ceiling": cfg.hard_cu_budget_ceiling,
        }

    # --- RFC 9728 Protected Resource Metadata ---
    @app.get("/.well-known/oauth-protected-resource")
    async def prm_root(request: Request) -> Dict[str, Any]:
        return oauth.protected_resource_metadata("", _request_base_url(request))

    @app.get("/.well-known/oauth-protected-resource/mcp/{role}")
    async def prm_role(role: str, request: Request) -> JSONResponse:
        if role not in {"exec", "audit"}:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return JSONResponse(
            oauth.protected_resource_metadata(f"/mcp/{role}", _request_base_url(request))
        )

    # --- RFC 8414 Authorization Server Metadata ---
    @app.get("/.well-known/oauth-authorization-server")
    @app.get("/.well-known/openid-configuration")
    async def as_metadata(request: Request) -> Dict[str, Any]:
        return oauth.authorization_server_metadata(_request_base_url(request))

    # --- OAuth 2.1 Authorization Endpoint ---
    @app.get("/oauth/authorize")
    async def oauth_authorize(
        request: Request,
        client_id: str = Query(...),
        redirect_uri: str = Query(...),
        response_type: str = Query("code"),
        code_challenge: str = Query(""),
        code_challenge_method: str = Query("S256"),
        state: str = Query(""),
        scope: str = Query("mcp:exec mcp:audit"),
    ) -> Response:
        kind, payload = oauth.start_authorization(
            client_id=client_id,
            redirect_uri=redirect_uri,
            response_type=response_type,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            state=state,
            scope=scope,
            request_base_url=_request_base_url(request),
        )
        if kind == "redirect":
            return RedirectResponse(url=str(payload), status_code=302)
        if kind == "html":
            return HTMLResponse(content=str(payload), status_code=200)
        return JSONResponse({"error": str(payload)}, status_code=400)

    @app.post("/oauth/approve")
    async def oauth_approve(
        request: Request,
        login_id: str = Form(...),
        csrf_nonce: str = Form(...),
        passkey: str = Form(...),
    ) -> Response:
        kind, payload = oauth.complete_passkey_approval(
            login_id=login_id,
            csrf_nonce=csrf_nonce,
            passkey=passkey,
            request_base_url=_request_base_url(request),
        )
        if kind == "redirect":
            return RedirectResponse(url=payload, status_code=303)
        if kind == "retry_html":
            return HTMLResponse(content=payload, status_code=401)
        return JSONResponse({"error": payload}, status_code=403)

    @app.get("/auth/google/callback")
    async def google_oidc_callback(
        request: Request,
        code: str = Query(""),
        state: str = Query(""),
        error: str = Query(""),
    ) -> Response:
        if error or not code or not state:
            return JSONResponse({"error": error or "invalid_callback"}, status_code=400)
        kind, payload = await oauth.complete_google_oidc_callback(
            code=code, state=state, request_base_url=_request_base_url(request)
        )
        if kind == "redirect":
            return RedirectResponse(url=payload, status_code=303)
        return JSONResponse({"error": payload}, status_code=403)

    @app.post("/oauth/token")
    async def oauth_token(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> JSONResponse:
        content_type = (request.headers.get("content-type") or "").lower()
        if "application/json" in content_type:
            body = await request.json()
        else:
            form = await request.form()
            body = dict(form)
        status_code, resp_data = oauth.exchange_token(
            grant_type=str(body.get("grant_type") or ""),
            authorization_header=authorization,
            client_id=body.get("client_id"),
            client_secret=body.get("client_secret"),
            code=body.get("code"),
            redirect_uri=body.get("redirect_uri"),
            code_verifier=body.get("code_verifier"),
            refresh_token=body.get("refresh_token"),
        )
        return JSONResponse(
            resp_data,
            status_code=status_code,
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    # --- Dual-Path Streamable HTTP MCP (/mcp/exec and /mcp/audit) ---
    def _unauthorized(role: str, request: Request) -> JSONResponse:
        iss = oauth.issuer(_request_base_url(request))
        meta_url = f"{iss}/.well-known/oauth-protected-resource/mcp/{role}"
        return JSONResponse(
            {"error": "unauthorized"},
            status_code=401,
            headers={"WWW-Authenticate": f'Bearer resource_metadata="{meta_url}"'},
        )

    @app.post("/mcp/{role}")
    async def mcp_post(
        role: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        if role not in {"exec", "audit"}:
            return JSONResponse({"error": "not_found"}, status_code=404)
        token_rec = oauth.verify_bearer(authorization)
        if not token_rec:
            return _unauthorized(role, request)
        if token_rec.get("client_role") == "audit" and role == "exec":
            return JSONResponse({"error": "forbidden_role_mismatch"}, status_code=403)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                },
                status_code=400,
            )

        if isinstance(body, list):
            responses = []
            for item in body:
                if isinstance(item, dict):
                    res = await mcp.handle_jsonrpc(role, item)
                    if res is not None:
                        responses.append(res)
            if not responses:
                return Response(status_code=202)
            return JSONResponse(responses)

        if not isinstance(body, dict):
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request"},
                },
                status_code=400,
            )

        res = await mcp.handle_jsonrpc(role, body)
        method = str(body.get("method") or "")
        tool_name = str((body.get("params") or {}).get("name") or "") if method == "tools/call" else ""
        is_err = bool(isinstance(res, dict) and ((res.get("result") or {}).get("isError") or "error" in res))
        print(f"[mcp:{role}] method={method} tool={tool_name or '-'} err={is_err}", flush=True)
        if res is None:
            return Response(status_code=202)
        resp_headers: Dict[str, str] = {}
        if method == "initialize":
            import secrets as _sec

            resp_headers["Mcp-Session-Id"] = request.headers.get("mcp-session-id") or _sec.token_hex(16)
        elif request.headers.get("mcp-session-id"):
            resp_headers["Mcp-Session-Id"] = request.headers["mcp-session-id"]
        return JSONResponse(res, headers=resp_headers)

    @app.get("/mcp/{role}")
    async def mcp_get(
        role: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        if role not in {"exec", "audit"}:
            return JSONResponse({"error": "not_found"}, status_code=404)
        if not oauth.verify_bearer(authorization):
            return _unauthorized(role, request)
        return Response(status_code=405, headers={"Allow": "POST, DELETE"})

    @app.delete("/mcp/{role}")
    async def mcp_delete(
        role: str,
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        if role not in {"exec", "audit"}:
            return JSONResponse({"error": "not_found"}, status_code=404)
        if not oauth.verify_bearer(authorization):
            return _unauthorized(role, request)
        return JSONResponse({"closed": True})

    return app


def get_asgi_app() -> FastAPI:
    return create_app()
