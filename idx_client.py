"""
idx_client.py
=============

QuantPulse — Klien HTTP bersama untuk situs BEI (idx.co.id).

BEI membatasi laju request (HTTP 429) dan memakai proteksi bot. Semua modul yang mengakses BEI
(catalyst_engine, idx_flow, macro_sentiment_fetcher) memakai klien ini agar:

* SATU sesi untuk semua thread + kunci global → request berurutan, jarak minimum MIN_INTERVAL detik.
* Warm-up: buka halaman HTML BEI dulu untuk mendapat cookie seperti browser biasa.
* 429/503: hormati header Retry-After, lalu backoff (5 → 15 → 40 detik), maksimal 3 kali.
* 403 / respons HTML: warm-up ulang sekali (cookie kedaluwarsa).
* Circuit breaker: 3 kegagalan beruntun → berhenti mencoba selama 10 menit (atau sesuai Retry-After).
* curl_cffi (impersonasi Chrome; terpasang bersama yfinance) → fallback requests.

Diagnosa dari terminal:
    python idx_client.py
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("quantpulse.idx_client")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

IDX_BASE = "https://www.idx.co.id"
WARMUP_URL = f"{IDX_BASE}/id/data-pasar/ringkasan-perdagangan/ringkasan-saham/"
REQUEST_TIMEOUT = 20
MIN_INTERVAL = float(os.getenv("QP_IDX_INTERVAL", "1.2"))   # detik antar request (global)
BACKOFF = (5, 15, 40)
BREAKER_FAILS = 3
BREAKER_COOLDOWN = 600
WARMUP_EVERY = 20 * 60
CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
PROFILE_FILE = CACHE_DIR / "idx_client.json"
# Profil browser curl_cffi yang dicoba diagnose(); profil yang berhasil disimpan & dipakai otomatis
PROFILES: List[str] = ["chrome", "chrome131", "chrome124", "edge101", "safari18_0", "safari17_0", "firefox133"]


def _profile() -> str:
    env = os.getenv("QP_IDX_IMPERSONATE")
    if env:
        return env
    try:
        return json.loads(PROFILE_FILE.read_text(encoding="utf-8")).get("impersonate") or "chrome"
    except Exception:
        return "chrome"

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
       "Chrome/124.0.0.0 Safari/537.36")
_HTML_HEADERS = {
    "User-Agent": _UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}
_JSON_HEADERS = {
    "User-Agent": _UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
    "X-Requested-With": "XMLHttpRequest",
}


class IdxUnavailable(Exception):
    pass


_lock = threading.RLock()                 # serialisasi SEMUA request BEI
_state: Dict[str, Any] = {"session": None, "kind": "", "last_req": 0.0, "warm_at": 0.0,
                          "fails": 0, "open_until": 0.0, "last_error": ""}


def _new_session(profile: Optional[str] = None):
    try:
        from curl_cffi import requests as creq
        prof = profile or _profile()
        return creq.Session(impersonate=prof), f"curl_cffi:{prof}"
    except Exception:
        import requests
        return requests.Session(), "requests"


def _hdr(base: Dict[str, str], kind: str, **extra: str) -> Dict[str, str]:
    """curl_cffi sudah mengirim User-Agent yang cocok dengan sidik TLS profilnya → jangan ditimpa."""
    h = {k: v for k, v in base.items() if not (k == "User-Agent" and kind.startswith("curl_cffi"))}
    h.update(extra)
    return h


def _throttle() -> None:
    wait = _state["last_req"] + MIN_INTERVAL - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _state["last_req"] = time.monotonic()


def _warmup(force: bool = False) -> Optional[int]:
    if not force and _state["session"] is not None and time.monotonic() - _state["warm_at"] < WARMUP_EVERY:
        return None
    if _state["session"] is None or force:
        _state["session"], _state["kind"] = _new_session()
    _throttle()
    try:
        r = _state["session"].get(WARMUP_URL, headers=_hdr(_HTML_HEADERS, _state["kind"]), timeout=REQUEST_TIMEOUT)
        _state["warm_at"] = time.monotonic()
        return int(r.status_code)
    except Exception as exc:
        logger.info("Warm-up BEI gagal: %s", exc)
        _state["warm_at"] = time.monotonic()
        return None


def breaker_state() -> Dict[str, Any]:
    return {"open": time.time() < _state["open_until"], "last_error": _state["last_error"],
            "retry_in_s": max(0, int(_state["open_until"] - time.time()))}


def reset() -> None:
    with _lock:
        _state.update({"fails": 0, "open_until": 0.0, "last_error": "", "warm_at": 0.0})


def _fail(msg: str, cooldown: Optional[float] = None) -> None:
    _state["fails"] += 1
    _state["last_error"] = msg[:200]
    if _state["fails"] >= BREAKER_FAILS or cooldown:
        _state["open_until"] = time.time() + max(BREAKER_COOLDOWN if _state["fails"] >= BREAKER_FAILS else 0,
                                                 cooldown or 0)
        _state["fails"] = 0


def _retry_after(r) -> Optional[float]:
    try:
        v = r.headers.get("Retry-After")
        return float(v) if v else None
    except Exception:
        return None


def get_json(url: str, referer: Optional[str] = None) -> Any:
    """GET JSON dari BEI dengan rate limit global, warm-up, dan retry. Raise IdxUnavailable bila gagal."""
    with _lock:
        if breaker_state()["open"]:
            st = breaker_state()
            raise IdxUnavailable(f"BEI dijeda {st['retry_in_s']} dtk lagi ({st['last_error']})")
        _warmup()
        headers = _hdr(_JSON_HEADERS, _state["kind"], Referer=referer or WARMUP_URL)
        rewarmed = False
        attempt = 0
        while True:
            _throttle()
            try:
                r = _state["session"].get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                _fail(msg)
                raise IdxUnavailable(msg)
            code = int(r.status_code)
            if code in (429, 503) and attempt < len(BACKOFF):
                wait = min(_retry_after(r) or BACKOFF[attempt], 90)
                logger.info("BEI %s, tunggu %.0f dtk (percobaan %d)", code, wait, attempt + 1)
                time.sleep(wait)
                attempt += 1
                continue
            if code in (403,) and not rewarmed:
                _warmup(force=True)
                rewarmed = True
                continue
            if code != 200:
                msg = f"HTTP {code}" + (" (BEI membatasi laju request)" if code == 429 else "")
                _fail(msg, cooldown=(_retry_after(r) or 120) if code == 429 else None)
                raise IdxUnavailable(msg)
            try:
                data = r.json()
            except Exception:
                if not rewarmed:
                    _warmup(force=True)
                    rewarmed = True
                    continue
                _fail("respons bukan JSON (proteksi bot)")
                raise IdxUnavailable("respons bukan JSON (kemungkinan diblokir proteksi bot)")
            _state["fails"] = 0
            return data


def get_bytes(url: str, referer: Optional[str] = None, timeout: float = 60) -> bytes:
    """GET berkas (mis. lampiran PDF Keterbukaan Informasi) dengan sesi, rate limit & breaker yang sama.
    Raise IdxUnavailable bila gagal."""
    with _lock:
        if breaker_state()["open"]:
            st = breaker_state()
            raise IdxUnavailable(f"BEI dijeda {st['retry_in_s']} dtk lagi ({st['last_error']})")
        _warmup()
        headers = _hdr(_HTML_HEADERS, _state["kind"], Referer=referer or WARMUP_URL,
                       Accept="application/pdf,application/octet-stream,*/*")
        rewarmed, attempt = False, 0
        while True:
            _throttle()
            try:
                r = _state["session"].get(url, headers=headers, timeout=timeout)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:120]}"
                _fail(msg)
                raise IdxUnavailable(msg)
            code = int(r.status_code)
            if code in (429, 503) and attempt < len(BACKOFF):
                time.sleep(min(_retry_after(r) or BACKOFF[attempt], 90))
                attempt += 1
                continue
            if code == 403 and not rewarmed:
                _warmup(force=True)
                rewarmed = True
                continue
            if code != 200:
                _fail(f"HTTP {code}", cooldown=(_retry_after(r) or 120) if code == 429 else None)
                raise IdxUnavailable(f"HTTP {code}")
            _state["fails"] = 0
            return bytes(r.content or b"")


def _interpret(status: Optional[int], body: str, headers: Dict[str, str]) -> str:
    b = (body or "").lower()
    if status == 200 and b.lstrip().startswith(("{", "[")):
        return "OK"
    if "1015" in b:
        return "Cloudflare 1015: IP Anda sementara diblokir karena terlalu banyak request — tunggu (bisa 1–24 jam)"
    if headers.get("cf-mitigated") or "challenge" in b or "just a moment" in b:
        return "Cloudflare challenge: BEI meminta verifikasi browser"
    if status == 429:
        return "Rate limit BEI (429)"
    if status == 403:
        return "Ditolak (403)"
    return f"Status {status}"


def diagnose(pause: float = 3.0) -> Dict[str, Any]:
    """
    Cek akses BEI per profil browser curl_cffi. Profil pertama yang berhasil disimpan ke
    .qp_cache/idx_client.json dan dipakai otomatis oleh semua modul.
    """
    from datetime import date, timedelta
    d = date.today() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    url = f"{IDX_BASE}/primary/TradingSummary/GetStockSummary?length=5&start=0&date={d:%Y%m%d}"
    out: Dict[str, Any] = {"url": url, "profiles": {}, "working_profile": None}
    with _lock:
        for prof in PROFILES:
            try:
                sess, kind = _new_session(prof)
                w = sess.get(WARMUP_URL, headers=_hdr(_HTML_HEADERS, kind), timeout=REQUEST_TIMEOUT)
                time.sleep(pause)
                r = sess.get(url, headers=_hdr(_JSON_HEADERS, kind, Referer=WARMUP_URL), timeout=REQUEST_TIMEOUT)
                h = {k.lower(): v for k, v in r.headers.items()}
                body = r.text[:200].replace("\n", " ")
                res = {"warmup": int(w.status_code), "status": int(r.status_code), "server": h.get("server"),
                       "retry_after": h.get("retry-after"), "cf_mitigated": h.get("cf-mitigated"),
                       "body": body, "arti": _interpret(int(r.status_code), body, h)}
            except Exception as exc:
                res = {"error": f"{type(exc).__name__}: {str(exc)[:150]}"}
            out["profiles"][prof] = res
            if res.get("arti") == "OK":
                out["working_profile"] = prof
                try:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    PROFILE_FILE.write_text(json.dumps({"impersonate": prof, "checked": str(date.today())}),
                                            encoding="utf-8")
                except Exception:
                    pass
                _state["session"] = None   # sesi berikutnya memakai profil yang berhasil
                reset()
                break
            if "1015" in str(res.get("arti", "")):
                break   # IP diblokir: mencoba profil lain hanya memperpanjang blokir
            time.sleep(pause)
    return out


__all__ = ["IDX_BASE", "IdxUnavailable", "get_json", "get_bytes", "breaker_state", "reset", "diagnose", "MIN_INTERVAL"]


if __name__ == "__main__":
    res = diagnose()
    for prof, r in res["profiles"].items():
        print(f"{prof:12s} -> {r.get('arti') or r.get('error')}  [status {r.get('status')}, warmup {r.get('warmup')}, "
              f"server {r.get('server')}, retry-after {r.get('retry_after')}]")
        if r.get("body") and r.get("arti") != "OK":
            print(f"{'':15s}body: {r['body'][:150]}")
    print()
    if res["working_profile"]:
        print(f"BERHASIL dengan profil '{res['working_profile']}' — disimpan, dipakai otomatis oleh app.")
    else:
        print("Belum ada profil yang berhasil. Kirim seluruh output ini ke pengembang.")
