import gc
import hashlib
import hmac
import os
import random
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.inference import PhishGuardPredictor, extract_safe_text_from_eml

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("PHISHGUARD_DB_PATH", str(BASE_DIR / "phishguard_users.db")))
SECRET_KEY = os.environ.get("PHISHGUARD_SECRET", secrets.token_hex(32)).encode("utf-8")

ACTIVE_SESSIONS: dict[str, str] = {}
USED_NONCES: set[str] = set()
predictor: Optional[PhishGuardPredictor] = None


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                recovery_key_hash TEXT NOT NULL,
                emails_checked_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        # Safe migration if DB was created in earlier step without recovery_key_hash
        cols = [row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()]
        if "recovery_key_hash" not in cols:
            conn.execute("ALTER TABLE users ADD COLUMN recovery_key_hash TEXT NOT NULL DEFAULT ''")
        conn.commit()


def hash_secret(secret_val: str, salt: Optional[str] = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", secret_val.encode("utf-8"), salt.encode("utf-8"), 120_000
    ).hex()
    return f"{salt}${digest}"


def verify_secret(secret_val: str, stored_hash: str) -> bool:
    try:
        salt, _ = stored_hash.split("$", 1)
        return hmac.compare_digest(hash_secret(secret_val, salt), stored_hash)
    except ValueError:
        return False


def generate_recovery_key() -> str:
    raw = secrets.token_hex(6).upper()
    return f"PG-{raw[:4]}-{raw[4:8]}-{raw[8:12]}"


def create_puzzle() -> dict:
    a = random.randint(4, 19)
    b = random.randint(2, 12)
    op = random.choice(["+", "-"])
    if op == "-" and b > a:
        a, b = b, a
    answer = a + b if op == "+" else a - b
    nonce = secrets.token_hex(8)
    expires = int(time.time()) + 300
    payload = f"{nonce}:{answer}:{expires}".encode("utf-8")
    sig = hmac.new(SECRET_KEY, payload, hashlib.sha256).hexdigest()
    return {
        "question": f"Human Verification: What is {a} {op} {b}?",
        "puzzle_token": f"{nonce}:{expires}:{sig}",
    }


def verify_puzzle(puzzle_token: str, user_answer: str) -> bool:
    if puzzle_token in USED_NONCES:
        return False
    try:
        nonce, exp_str, sig = puzzle_token.split(":")
        expires = int(exp_str)
        if time.time() > expires:
            return False
        ans_int = int(user_answer.strip())
        expected_payload = f"{nonce}:{ans_int}:{expires}".encode("utf-8")
        expected_sig = hmac.new(SECRET_KEY, expected_payload, hashlib.sha256).hexdigest()
        if hmac.compare_digest(sig, expected_sig):
            USED_NONCES.add(puzzle_token)
            return True
        return False
    except Exception:
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    init_db()
    predictor = PhishGuardPredictor(project_root=BASE_DIR)
    yield
    predictor = None


app = FastAPI(title="PhishGuard Zero-Retention API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_]+$")
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str
    puzzle_token: str
    puzzle_answer: str


class RecoverRequest(BaseModel):
    recovery_key: str
    new_password: str = Field(..., min_length=6, max_length=128)
    puzzle_token: str
    puzzle_answer: str


def get_current_user(authorization: Optional[str] = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid session token.")
    token = authorization.split(" ", 1)[1].strip()
    username = ACTIVE_SESSIONS.get(token)
    if not username:
        raise HTTPException(status_code=401, detail="Session expired or destroyed.")
    return username


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None}


@app.get("/api/puzzle")
def get_puzzle():
    return create_puzzle()


@app.post("/api/register")
def register(req: RegisterRequest):
    pw_hash = hash_secret(req.password)
    raw_recovery_key = generate_recovery_key()
    rec_hash = hash_secret(raw_recovery_key)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, recovery_key_hash, emails_checked_count)
                VALUES (?, ?, ?, 0)
                """,
                (req.username.strip(), pw_hash, rec_hash),
            )
            conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username already exists.")
    return {
        "message": "Account created! Save your one-time Recovery Key below—we never ask for your email.",
        "username": req.username.strip(),
        "recovery_key": raw_recovery_key,
    }


@app.post("/api/login")
def login(req: LoginRequest):
    if not verify_puzzle(req.puzzle_token, req.puzzle_answer):
        raise HTTPException(status_code=400, detail="Human verification puzzle failed or expired.")

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT password_hash, emails_checked_count FROM users WHERE username = ?",
            (req.username.strip(),),
        ).fetchone()

    if not row or not verify_secret(req.password, row[0]):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    session_token = secrets.token_urlsafe(32)
    ACTIVE_SESSIONS[session_token] = req.username.strip()
    return {
        "session_token": session_token,
        "username": req.username.strip(),
        "emails_checked_count": int(row[1]),
    }


@app.post("/api/recover")
def recover_account(req: RecoverRequest):
    if not verify_puzzle(req.puzzle_token, req.puzzle_answer):
        raise HTTPException(status_code=400, detail="Human verification puzzle failed or expired.")

    clean_key = req.recovery_key.strip().upper()
    matched_user_id = None
    matched_username = None

    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT id, username, recovery_key_hash FROM users").fetchall()
        for uid, uname, rec_hash in rows:
            if rec_hash and verify_secret(clean_key, rec_hash):
                matched_user_id = uid
                matched_username = uname
                break

        if matched_user_id is None:
            raise HTTPException(status_code=401, detail="Invalid Recovery Key.")

        # Rotate password AND issue a fresh one-time Recovery Key
        new_pw_hash = hash_secret(req.new_password)
        new_recovery_key = generate_recovery_key()
        new_rec_hash = hash_secret(new_recovery_key)
        conn.execute(
            "UPDATE users SET password_hash = ?, recovery_key_hash = ? WHERE id = ?",
            (new_pw_hash, new_rec_hash, matched_user_id),
        )
        conn.commit()

    return {
        "message": f"Account '{matched_username}' recovered! Password updated and a new Recovery Key was generated.",
        "username": matched_username,
        "new_recovery_key": new_recovery_key,
    }


@app.post("/api/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1].strip()
        ACTIVE_SESSIONS.pop(token, None)
    return {"message": "Session destroyed."}


@app.post("/api/analyze")
async def analyze_email(
    email_text: Optional[str] = Form(default=None),
    email_file: Optional[UploadFile] = File(default=None),
    username: str = Depends(get_current_user),
):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")

    raw_bytes: Optional[bytes] = None
    parsed_text: Optional[str] = None
    subject_preview: str = ""

    try:
        if email_file is not None and email_file.filename:
            raw_bytes = await email_file.read()
            if len(raw_bytes) > 2 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="File exceeds 2 MB limit.")
            if email_file.filename.lower().endswith(".eml"):
                parsed = extract_safe_text_from_eml(raw_bytes)
                subject_preview = parsed["subject"][:120]
                parsed_text = parsed["body_text"]
            else:
                parsed_text = raw_bytes.decode("utf-8", errors="replace")
        elif email_text and email_text.strip():
            parsed_text = email_text.strip()
        else:
            raise HTTPException(status_code=400, detail="Provide either email text or a .eml/.txt file.")

        start_t = time.perf_counter()
        result = predictor.predict(parsed_text)
        latency_ms = round((time.perf_counter() - start_t) * 1000, 1)

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "UPDATE users SET emails_checked_count = emails_checked_count + 1 WHERE username = ?",
                (username,),
            )
            new_count = conn.execute(
                "SELECT emails_checked_count FROM users WHERE username = ?",
                (username,),
            ).fetchone()[0]
            conn.commit()

        return {
            **result,
            "subject_preview": subject_preview,
            "latency_ms": latency_ms,
            "emails_checked_count": int(new_count),
            "privacy_notice": "Email payload analyzed in RAM and purged immediately. Zero email content saved.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        raw_bytes = None
        parsed_text = None
        gc.collect()


@app.get("/")
def serve_frontend():
    index_file = BASE_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return {"message": "PhishGuard API running."}