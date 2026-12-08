import hashlib
import os
import re
import time
import threading
import xml.sax.saxutils as saxutils
from collections import deque
from typing import Any, Dict, Iterable, Optional, Tuple
from urllib.parse import urlsplit

import bcrypt
from werkzeug.utils import secure_filename

from config import Config

PREHASH_PREFIX = "$mealpe-sha256-bcrypt$"
COMMON_WEAK_PASSWORDS = {
    "password", "password123", "123456", "12345678", "qwerty", "qwerty123",
    "admin", "admin123", "staff123", "student123", "admin@123", "staff@123",
    "student@123", "smartcanteen", "welcome123", "letmein",
}
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
DATE_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_AUTH_LOCK = threading.Lock()
_AUTH_FAILURES: Dict[str, Dict[str, Any]] = {}
_MAX_LOCKOUT_BUCKETS = 5000

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, deque] = {}
_MAX_RATE_BUCKETS = 10000


def _prehash_sha256_ascii(password: str) -> bytes:
    """Produces fixed 64-byte ASCII SHA-256 hex digest so bcrypt handles >72-byte passphrases safely."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest().encode("ascii")


def hash_password(password: str, rounds: Optional[int] = None) -> str:
    """Hashes a password with bcrypt over full-entropy SHA-256 pre-hash (bcrypt 5.0 safe)."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password cannot be empty.")
    cost = max(4, min(14, int(rounds if rounds is not None else getattr(Config, "BCRYPT_LOG_ROUNDS", 12))))
    salt = bcrypt.gensalt(rounds=cost)
    digest = _prehash_sha256_ascii(password)
    bhash = bcrypt.hashpw(digest, salt).decode("utf-8")
    return f"{PREHASH_PREFIX}{bhash}"


def verify_password(password: str, stored_hash: str) -> Tuple[bool, bool]:
    """
    Verifies password against stored hash.
    Returns (is_valid, needs_rehash). Never raises ValueError on >72-byte inputs.
    """
    if not isinstance(password, str) or not isinstance(stored_hash, str) or not password or not stored_hash:
        return False, False
    if stored_hash.startswith("!LOCKED"):
        return False, False

    try:
        if stored_hash.startswith(PREHASH_PREFIX):
            raw_hash = stored_hash[len(PREHASH_PREFIX):].encode("utf-8")
            ok = bcrypt.checkpw(_prehash_sha256_ascii(password), raw_hash)
            return ok, False

        pw_bytes = password.encode("utf-8")
        if len(pw_bytes) > 72:
            return False, False
        ok = bcrypt.checkpw(pw_bytes, stored_hash.encode("utf-8"))
        return ok, ok  # Upgrade legacy raw $2b$ hashes to full-entropy pre-hashed format on login
    except Exception:
        return False, False


def validate_password_strength(password: str) -> Optional[str]:
    """Returns error message if password violates policy, else None."""
    min_len = getattr(Config, "PASSWORD_MIN_LENGTH", 8)
    if not isinstance(password, str) or len(password) < min_len:
        return f"Password must be at least {min_len} characters long."
    if len(password.encode("utf-8")) > 512:
        return "Password exceeds maximum supported length."
    if password.strip().lower() in COMMON_WEAK_PASSWORDS:
        return "This password is too common or has been publicly exposed. Choose a stronger password."
    has_letter = any(c.isalpha() for c in password)
    has_digit_or_sym = any(c.isdigit() or not c.isalnum() for c in password)
    if not (has_letter and has_digit_or_sym):
        return "Password must include at least one letter and one number or special character."
    return None


def validate_email(email: str) -> bool:
    return bool(email and len(email) <= 120 and EMAIL_RE.match(email.strip()))


def is_safe_redirect_url(target: Optional[str]) -> bool:
    """Prevents Open Redirect vulnerabilities including //evil.com, /\\evil.com, and external schemes."""
    if not target or not isinstance(target, str):
        return False
    cleaned = target.strip()
    if any(ch in cleaned for ch in ("\x00", "\r", "\n", "\\")):
        return False
    if not cleaned.startswith("/") or cleaned.startswith("//"):
        return False
    parsed = urlsplit(cleaned)
    return not parsed.scheme and not parsed.netloc


def sanitize_image_url(url: Optional[str], default: Optional[str] = None) -> str:
    """Allows only http(s) URLs or safe local /static/ image paths without quotes or control chars."""
    raw = (url or "").strip()
    if not raw:
        return default or "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=500"
    if any(c in raw for c in ('"', "'", "<", ">", "\r", "\n", "\x00")):
        raise ValueError("Invalid characters in image URL.")
    if raw.startswith("/static/"):
        return raw
    parsed = urlsplit(raw)
    if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
        return raw
    raise ValueError("Image URL must use http(s) or a local /static/ path.")


def escape_pdf_text(val: Any) -> str:
    """Escapes XML markup characters before rendering dynamic text inside ReportLab Paragraphs."""
    if val is None:
        return ""
    return saxutils.escape(str(val), entities={'"': "&quot;", "'": "&apos;"})


def sanitize_csv_cell(val: Any) -> str:
    """Neutralizes spreadsheet formula injection (=, +, -, @, tab, CR) on CSV exports."""
    s = "" if val is None else str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def validate_upload_file(file_storage: Any, upload_dir: str, allowed_exts: Optional[Iterable[str]] = None) -> str:
    """
    Validates a Werkzeug FileStorage upload safely: enforces secure_filename, allowed extensions,
    magic header signature checks, and canonical directory confinement inside upload_dir.
    """
    if not file_storage or not getattr(file_storage, "filename", ""):
        raise ValueError("No upload file provided.")
    clean_name = secure_filename(file_storage.filename)
    if not clean_name or "." not in clean_name:
        raise ValueError("Invalid upload filename.")
    ext = clean_name.rsplit(".", 1)[1].lower()
    allowed = set(allowed_exts or getattr(Config, "ALLOWED_UPLOAD_EXTENSIONS", {"png", "jpg", "jpeg", "webp", "pdf"}))
    if ext not in allowed:
        raise ValueError(f"Unsupported file extension '.{ext}'.")

    stream = file_storage.stream
    head = stream.read(16)
    stream.seek(0)
    magic_ok = (
        (ext == "png" and head.startswith(b"\x89PNG\r\n\x1a\n"))
        or (ext in ("jpg", "jpeg") and head.startswith(b"\xff\xd8\xff"))
        or (ext == "webp" and head.startswith(b"RIFF") and b"WEBP" in head[:16])
        or (ext == "pdf" and head.startswith(b"%PDF-"))
    )
    if not magic_ok:
        raise ValueError("Uploaded file content does not match its declared file extension.")

    base_real = os.path.realpath(upload_dir)
    os.makedirs(base_real, exist_ok=True)
    target = os.path.realpath(os.path.join(base_real, clean_name))
    if not (target == base_real or target.startswith(base_real + os.sep)):
        raise ValueError("Unsafe destination path rejected.")
    return target


def check_sliding_rate_limit(bucket_key: str, max_hits: int, window_sec: int) -> Tuple[bool, int]:
    """Bounded thread-safe sliding window rate limiter. Returns (allowed, retry_after_seconds)."""
    now = time.monotonic()
    with _RATE_LOCK:
        if len(_RATE_BUCKETS) >= _MAX_RATE_BUCKETS:
            stale = [k for k, dq in _RATE_BUCKETS.items() if not dq or dq[-1] < now - window_sec]
            for k in stale:
                _RATE_BUCKETS.pop(k, None)
            if len(_RATE_BUCKETS) >= _MAX_RATE_BUCKETS:
                oldest_key = next(iter(_RATE_BUCKETS))
                _RATE_BUCKETS.pop(oldest_key, None)

        dq = _RATE_BUCKETS.setdefault(bucket_key, deque())
        cutoff = now - window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= max_hits:
            retry_after = max(1, int(window_sec - (now - dq[0])) + 1)
            return False, retry_after
        dq.append(now)
        return True, 0


def reset_rate_limits() -> None:
    """Clears rate-limiter and auth-lockout state cleanly (for test isolation)."""
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()
    with _AUTH_LOCK:
        _AUTH_FAILURES.clear()


def _lockout_key(identifier: str, ip: str) -> str:
    return f"{(identifier or '').strip().lower()}|{ip or 'local'}"


def check_auth_lockout(identifier: str, ip: str) -> Tuple[bool, int]:
    """Checks whether identifier/IP pair is currently locked out after repeated failed logins."""
    now = time.monotonic()
    k = _lockout_key(identifier, ip)
    with _AUTH_LOCK:
        rec = _AUTH_FAILURES.get(k)
        if not rec:
            return False, 0
        locked_until = float(rec.get("locked_until", 0.0))
        if locked_until > now:
            return True, max(1, int(locked_until - now) + 1)
        if locked_until > 0.0 and locked_until <= now:
            _AUTH_FAILURES.pop(k, None)
        return False, 0


def record_auth_failure(identifier: str, ip: str) -> Tuple[bool, int]:
    """Records a failed login attempt; triggers temporary lockout once threshold is reached."""
    max_attempts = max(3, int(getattr(Config, "AUTH_LOCKOUT_MAX_ATTEMPTS", 5)))
    lock_secs = max(30, int(getattr(Config, "AUTH_LOCKOUT_SECONDS", 300)))
    now = time.monotonic()
    k = _lockout_key(identifier, ip)
    with _AUTH_LOCK:
        if len(_AUTH_FAILURES) >= _MAX_LOCKOUT_BUCKETS:
            expired = [key for key, v in _AUTH_FAILURES.items() if v.get("window_exp", 0) < now and v.get("locked_until", 0) < now]
            for key in expired:
                _AUTH_FAILURES.pop(key, None)
            if len(_AUTH_FAILURES) >= _MAX_LOCKOUT_BUCKETS:
                _AUTH_FAILURES.pop(next(iter(_AUTH_FAILURES)), None)

        rec = _AUTH_FAILURES.get(k)
        if not rec or rec.get("window_exp", 0.0) < now:
            rec = {"count": 0, "window_exp": now + lock_secs, "locked_until": 0.0}
        rec["count"] += 1
        rec["window_exp"] = now + lock_secs
        if rec["count"] >= max_attempts:
            rec["locked_until"] = now + lock_secs
            _AUTH_FAILURES[k] = rec
            return True, lock_secs
        _AUTH_FAILURES[k] = rec
        return False, 0


def clear_auth_failures(identifier: str, ip: str) -> None:
    k = _lockout_key(identifier, ip)
    with _AUTH_LOCK:
        _AUTH_FAILURES.pop(k, None)
