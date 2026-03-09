from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib import error, parse, request


SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_TRACK_URL = "https://api.spotify.com/v1/tracks/{track_id}"
SPOTIFY_SEARCH_URL = "https://api.spotify.com/v1/search"
SPOTIFY_OEMBED_URL = "https://open.spotify.com/oembed"
_TOKEN_CACHE: dict[str, "SpotifyToken"] = {}


@dataclass
class SpotifyToken:
    access_token: str
    expires_at: float


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    req = request.Request(url=url, method=method, headers=headers or {}, data=body)
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read().decode("utf-8", errors="ignore")
        if not payload:
            return None
        return json.loads(payload)
    except (error.HTTPError, error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def fetch_client_token(client_id: str, client_secret: str, timeout: float = 5.0) -> SpotifyToken | None:
    if not client_id or not client_secret:
        return None

    cache_key = f"{client_id}:{client_secret}"
    cached = _TOKEN_CACHE.get(cache_key)
    if cached is not None and cached.expires_at > time.time():
        return cached

    auth = base64.b64encode(f"{client_id}:{client_secret}".encode("utf-8")).decode("ascii")
    body = parse.urlencode({"grant_type": "client_credentials"}).encode("utf-8")
    data = _http_json(
        SPOTIFY_TOKEN_URL,
        method="POST",
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        body=body,
        timeout=timeout,
    )
    if not data:
        return None
    token = str(data.get("access_token", "")).strip()
    expires_in = int(data.get("expires_in", 0) or 0)
    if not token or expires_in <= 0:
        return None
    # Refresh one minute early.
    token_obj = SpotifyToken(access_token=token, expires_at=time.time() + expires_in - 60)
    _TOKEN_CACHE[cache_key] = token_obj
    return token_obj


def fetch_track_image_url(
    track_id: str,
    client_id: str,
    client_secret: str,
    track_name: str | None = None,
    artist_name: str | None = None,
    timeout: float = 5.0,
) -> str | None:
    token = fetch_client_token(client_id, client_secret, timeout=timeout)

    if token is not None:
        headers = {"Authorization": f"Bearer {token.access_token}"}
        if track_id:
            data = _http_json(
                SPOTIFY_TRACK_URL.format(track_id=track_id),
                method="GET",
                headers=headers,
                timeout=timeout,
            )
            url = _extract_first_album_image(data)
            if url:
                return url

        # Fallback when dataset IDs are missing/invalid for Spotify API.
        q_track = str(track_name or "").strip()
        q_artist = str(artist_name or "").split(",")[0].strip()
        if q_track:
            query = f"track:{q_track}"
            if q_artist:
                query += f" artist:{q_artist}"
            search_url = f"{SPOTIFY_SEARCH_URL}?q={parse.quote(query)}&type=track&limit=1"
            sdata = _http_json(search_url, method="GET", headers=headers, timeout=timeout)
            tracks = sdata.get("tracks") if isinstance(sdata, dict) else None
            items = tracks.get("items") if isinstance(tracks, dict) else None
            if isinstance(items, list) and items:
                url = _extract_first_album_image(items[0])
                if url:
                    return url

    if track_id:
        oembed_url = f"{SPOTIFY_OEMBED_URL}?url={parse.quote(f'https://open.spotify.com/track/{track_id}')}"
        oembed = _http_json(oembed_url, method="GET", timeout=timeout)
        if isinstance(oembed, dict):
            thumbnail = oembed.get("thumbnail_url")
            if isinstance(thumbnail, str) and thumbnail.strip():
                return thumbnail.strip()
    return None


def _extract_first_album_image(payload: dict[str, Any] | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    album = payload.get("album")
    if not isinstance(album, dict):
        return None
    images = album.get("images")
    if not isinstance(images, list) or not images:
        return None
    first = images[0]
    if not isinstance(first, dict):
        return None
    url = first.get("url")
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None
