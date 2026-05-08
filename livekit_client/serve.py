"""Issue participant tokens for the browser UI (laptop mic + speaker).

Run from ``local_test``::

  uvicorn livekit_client.serve:app --host 0.0.0.0 --port 3000

Self-hosted LiveKit: set ``LIVEKIT_URL`` / ``LIVEKIT_PUBLIC_URL`` to your server
(``wss://…`` behind TLS for production microphone access).

Optional ``LIVEKIT_CLIENT_ISSUER_SECRET`` — token requests must include ``?secret=``.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from livekit import api

_DIR = Path(__file__).resolve().parent
_ROOT = _DIR.parent
load_dotenv(_ROOT / ".env.local")
load_dotenv(_ROOT / ".env", override=False)

app = FastAPI(title="Annexmed LiveKit browser helper")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("LIVEKIT_CLIENT_CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ISSUER_SECRET = os.getenv("LIVEKIT_CLIENT_ISSUER_SECRET", "").strip()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_DIR / "index.html")


@app.get("/api/token")
def issue_token(
    room: str = Query("claim-demo", min_length=1, max_length=128),
    identity: str = Query("browser-user", min_length=1, max_length=128),
    secret: str | None = Query(None),
) -> dict[str, str]:
    if _ISSUER_SECRET and secret != _ISSUER_SECRET:
        raise HTTPException(status_code=401, detail="invalid or missing secret")

    api_key = os.getenv("LIVEKIT_API_KEY", "")
    api_secret = os.getenv("LIVEKIT_API_SECRET", "")
    if not api_key or not api_secret:
        raise HTTPException(status_code=500, detail="LIVEKIT_API_KEY / LIVEKIT_API_SECRET not set")

    grant = api.VideoGrants(
        room_join=True,
        room=room,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name("Browser user")
        .with_grants(grant)
        .to_jwt()
    )

    server_url = os.getenv("LIVEKIT_PUBLIC_URL", os.getenv("LIVEKIT_URL", "")).strip()
    if not server_url:
        raise HTTPException(status_code=500, detail="LIVEKIT_URL or LIVEKIT_PUBLIC_URL not set")

    return {"serverUrl": server_url, "token": token, "room": room}


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}
