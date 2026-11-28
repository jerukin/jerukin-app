"""uvicorn api.main:app --reload"""

import re
import time
import logging
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import (
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from api import inference
from api.config import get_settings
from api.services import cloudinary_service, supabase_service


settings = get_settings()
logger = logging.getLogger("uvicorn.error")

SESSION_RE = re.compile(
    r"^[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}$"
)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

WINDOW_SECONDS = 60

# Batas request per IP dan per session
IP_RATE_LIMIT = settings.rate_limit_per_minute
SESSION_RATE_LIMIT = settings.rate_limit_per_minute

# Penyimpanan request sementara di memory
ip_hits: dict[str, deque] = defaultdict(deque)
session_hits: dict[str, deque] = defaultdict(deque)


@asynccontextmanager
async def lifespan(_: FastAPI):
    inference.load_model()
    yield


app = FastAPI(
    title="Jeruk Classifier API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["*"],
)


# =========================
# SESSION VALIDATION
# =========================

def valid_session(session_id: str | None) -> str:
    if not session_id or not SESSION_RE.fullmatch(session_id):
        raise HTTPException(
            status_code=400,
            detail="Header X-Session-Id (UUID) wajib diisi.",
        )

    return session_id


# =========================
# RATE LIMIT
# =========================

def check_rate_limit(
    request: Request,
    session_id: str,
):
    ip = request.client.host if request.client else "unknown"
    now = time.monotonic()

    limits = [
        (ip_hits[ip], IP_RATE_LIMIT, "IP"),
        (session_hits[session_id], SESSION_RATE_LIMIT, "Session"),
    ]

    for q, _, _ in limits:
        while q and now - q[0] >= WINDOW_SECONDS:
            q.popleft()

    for q, limit, name in limits:
        if len(q) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit {name} terlampaui. Coba lagi nanti.",
            )

    for q, _, _ in limits:
        q.append(now)


# =========================
# HEALTH CHECK
# =========================

@app.get("/health")
def health():
    return {"status": "ok"}


# =========================
# IMAGE PREDICTION
# =========================

@app.post("/predict")
def predict(
    request: Request,
    file: UploadFile = File(...),
    x_session_id: str | None = Header(default=None),
):
    session_id = valid_session(x_session_id)

    # Rate limit berdasarkan IP dan session
    check_rate_limit(request, session_id)

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Format harus JPEG, PNG, atau WebP.",
        )

    data = file.file.read(
        settings.max_upload_mb * 1024 * 1024 + 1
    )

    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Maksimal {settings.max_upload_mb} MB.",
        )

    try:
        Image.open(BytesIO(data)).verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="File bukan gambar yang valid.",
        )

    result = inference.predict(data)

    up = cloudinary_service.upload_image(
        data,
        session_id,
    )

    try:
        row = supabase_service.save_prediction(
            {
                "session_id": session_id,
                "image_url": up["url"],
                "cloudinary_public_id": up["public_id"],
                "predicted_label": result["label"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
            }
        )

    except Exception:
        logger.exception("save_prediction gagal")

        cloudinary_service.delete_image(
            up["public_id"]
        )

        raise HTTPException(
            status_code=502,
            detail="Gagal menyimpan hasil.",
        )

    return {
        "id": row["id"],
        "image_url": up["url"],
        **result,
    }


# =========================
# PREDICTION HISTORY
# =========================

@app.get("/history")
def history(
    request: Request,
    x_session_id: str | None = Header(default=None),
):
    session_id = valid_session(x_session_id)

    check_rate_limit(request, session_id)

    return supabase_service.list_history(session_id)
