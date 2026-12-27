"""Pure-HTTPS Google Drive v3 client for private Embodied_AI_Cloud artifact inspection."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import httpx

from .config import DriveOAuthConfig

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


class DriveClient:
    """Async Google Drive v3 client using OAuth refresh token strictly in memory."""

    def __init__(self, oauth: DriveOAuthConfig, root_folder: str = "Embodied_AI_Cloud") -> None:
        self.oauth = oauth
        self.root_folder = root_folder
        self._access_token: str = ""
        self._token_expiry: float = 0.0

    @property
    def configured(self) -> bool:
        return self.oauth.configured

    async def _get_access_token(self) -> str:
        if not self.configured:
            raise RuntimeError("Drive OAuth credentials are not configured in gateway secrets.")
        now = time.time()
        if self._access_token and now < self._token_expiry - 60:
            return self._access_token
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                self.oauth.token_uri,
                data={
                    "client_id": self.oauth.client_id,
                    "client_secret": self.oauth.client_secret,
                    "refresh_token": self.oauth.refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            resp.raise_for_status()
            data = resp.json()
        self._access_token = str(data["access_token"])
        self._token_expiry = now + float(data.get("expires_in", 3500))
        return self._access_token

    async def mint_short_lived_token(self) -> Dict[str, Any]:
        """Return a short-lived access_token ONLY (never refresh_token/client_secret)."""
        token = await self._get_access_token()
        return {
            "access_token": token,
            "token_type": "Bearer",
            "expires_at": int(self._token_expiry),
        }

    @staticmethod
    def _escape_q(val: str) -> str:
        return val.replace("\\", "\\\\").replace("'", "\\'")

    async def _resolve_folder_id(self, path_parts: List[str]) -> Optional[str]:
        token = await self._get_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        parent_id = "root"
        async with httpx.AsyncClient(timeout=20.0) as client:
            for part in path_parts:
                if not part:
                    continue
                q = (
                    f"name = '{self._escape_q(part)}' and '{parent_id}' in parents "
                    f"and mimeType = '{FOLDER_MIME}' and trashed = false"
                )
                resp = await client.get(
                    f"{DRIVE_API_V3}/files",
                    headers=headers,
                    params={"q": q, "fields": "files(id,name)", "pageSize": 5},
                )
                resp.raise_for_status()
                files = resp.json().get("files", [])
                if not files:
                    return None
                parent_id = files[0]["id"]
        return parent_id

    async def list_artifacts(self, subpath: str = "") -> Dict[str, Any]:
        """List files under Embodied_AI_Cloud/<subpath> with private view & download links."""
        parts = [self.root_folder] + [p for p in subpath.strip("/").split("/") if p]
        folder_id = await self._resolve_folder_id(parts)
        if not folder_id:
            return {"found": False, "path": "/".join(parts), "files": []}

        token = await self._get_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        q = f"'{folder_id}' in parents and trashed = false"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                f"{DRIVE_API_V3}/files",
                headers=headers,
                params={
                    "q": q,
                    "fields": "files(id,name,mimeType,size,modifiedTime,webViewLink,md5Checksum)",
                    "orderBy": "modifiedTime desc",
                    "pageSize": 50,
                },
            )
            resp.raise_for_status()
            items = resp.json().get("files", [])

        out = []
        for f in items:
            fid = f["id"]
            is_dir = f.get("mimeType") == FOLDER_MIME
            out.append(
                {
                    "name": f["name"],
                    "id": fid,
                    "is_folder": is_dir,
                    "mime_type": f.get("mimeType"),
                    "size_bytes": int(f["size"]) if f.get("size") else 0,
                    "modified_time": f.get("modifiedTime"),
                    "view_url": f.get("webViewLink")
                    or (
                        f"https://drive.google.com/drive/folders/{fid}"
                        if is_dir
                        else f"https://drive.google.com/file/d/{fid}/view"
                    ),
                    "download_url": (
                        None
                        if is_dir
                        else f"https://drive.google.com/uc?export=download&id={fid}"
                    ),
                }
            )
        return {
            "found": True,
            "path": "/".join(parts),
            "folder_view_url": f"https://drive.google.com/drive/folders/{folder_id}",
            "files": out,
        }

    async def read_json_file(self, file_id: str, *, max_bytes: int = 262144) -> Dict[str, Any]:
        """Download and parse a small JSON report/manifest from private Drive."""
        token = await self._get_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                f"{DRIVE_API_V3}/files/{file_id}",
                headers=headers,
                params={"alt": "media"},
            )
            resp.raise_for_status()
            if len(resp.content) > max_bytes:
                raise ValueError(f"Drive JSON file exceeds {max_bytes} bytes limit")
            return resp.json()
