from pathlib import Path
from collections import deque
from threading import Lock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.main import app as api_app


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend" / "dist"

MAX_BODY_SIZE = 128 * 1024

RATE_LIMITS = {
    "prediction": (20, 60),
    "classical_experiment": (3, 300),
    "transformer_evaluation": (1, 300),
}

request_history = {}
rate_lock = Lock()
computation_lock = Lock()

app = FastAPI(
    title="ReviewGuard Research Platform",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def get_request_category(path):
    if path.startswith("/api/predict/"):
        return "prediction"

    if path == "/api/lab/run":
        return "classical_experiment"

    if path == "/api/lab/evaluate-distilbert":
        return "transformer_evaluation"

    return None


def check_rate_limit(client_ip, category):
    limit, window = RATE_LIMITS[category]
    now = monotonic()
    key = (client_ip, category)

    with rate_lock:

        # Remove expired request records
        for old_key in list(request_history):
            old_category = old_key[1]
            old_window = RATE_LIMITS[old_category][1]
            history = request_history[old_key]

            while history and now - history[0] >= old_window:
                history.popleft()

            if not history:
                del request_history[old_key]

        history = request_history.setdefault(key, deque())

        if len(history) >= limit:
            retry_after = max(
                1,
                int(window - (now - history[0])) + 1
            )
            return False, retry_after

        history.append(now)

    return True, 0


@app.middleware("http")
async def protect_public_api(request: Request, call_next):

    path = request.url.path.rstrip("/")

    if request.method != "POST" or not path.startswith("/api/"):
        return await call_next(request)

    # Reject oversized declared request bodies
    content_length = request.headers.get("content-length")
    if content_length is None:
        return JSONResponse(
            status_code=411,
            content={
                "detail": "Content-Length header is required."
            },
        )

    if content_length is not None:
        try:
            declared_size = int(content_length)

            if declared_size < 0:
                raise ValueError

            if declared_size > MAX_BODY_SIZE:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body is too large."
                    },
                )

        except ValueError:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": "Invalid Content-Length header."
                },
            )

    category = get_request_category(path)

    if category is None:
        return await call_next(request)

    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    allowed, retry_after = check_rate_limit(
        client_ip,
        category,
    )

    if not allowed:
        return JSONResponse(
            status_code=429,
            headers={
                "Retry-After": str(retry_after)
            },
            content={
                "detail": (
                    "Request limit reached. "
                    f"Please try again in {retry_after} seconds."
                )
            },
        )
        # Enforce the actual request body size
    body = await request.body()

    if len(body) > MAX_BODY_SIZE:
        return JSONResponse(
            status_code=413,
            content={
                "detail": "Request body is too large."
            },
        )



    # Prevent simultaneous expensive computations
    acquired = computation_lock.acquire(blocking=False)

    if not acquired:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": "10"},
            content={
                "detail": (
                    "The server is currently processing "
                    "another computational request. "
                    "Please try again shortly."
                )
            },
        )

    try:
       return await call_next(request)

    finally:
        computation_lock.release()


# Mount the existing backend
app.mount("/api", api_app)


# Ensure the frontend has been built
if not (FRONTEND_DIR / "index.html").is_file():
    raise RuntimeError(
        "Frontend build not found. "
        "Run npm run build inside the frontend folder."
    )


# Serve compiled frontend assets
app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_DIR / "assets"),
    name="assets",
)


# Serve the React application
@app.get("/{full_path:path}", include_in_schema=False)
def serve_frontend(full_path: str):

    requested_file = (FRONTEND_DIR / full_path).resolve()

    if not requested_file.is_relative_to(
        FRONTEND_DIR.resolve()
    ):
        raise HTTPException(status_code=404)

    if requested_file.is_file():
        return FileResponse(requested_file)

    return FileResponse(FRONTEND_DIR / "index.html")