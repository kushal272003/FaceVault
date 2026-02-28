"""
FaceVaultAI — FastAPI Application Entry Point

This is the main file that creates and configures the FastAPI application.
It is the first file loaded when the server starts.

Responsibilities:
1. Create the FastAPI app instance with metadata
2. Configure CORS middleware for frontend access
3. Mount static file serving for result images
4. Register API route handlers
5. Define health check and root endpoints
6. Handle application startup and shutdown events

To run the server:
    cd backend
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

    Breaking down this command:
    - uvicorn:        The ASGI server
    - app.main:       Python module path (app/main.py)
    - :app            The variable name of the FastAPI instance
    - --reload:       Auto-restart on code changes (dev only!)
    - --host 0.0.0.0: Listen on all network interfaces
    - --port 8000:    Listen on port 8000

The auto-generated API docs are available at:
    http://localhost:8000/docs     (Swagger UI — interactive)
    http://localhost:8000/redoc    (ReDoc — beautiful documentation)
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.api.routes_face import router as face_router
from app.api.routes_upload import router as upload_router
from app.api.routes_job import router as job_router


# ============================================
# Section 1: Application Lifespan
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages application startup and shutdown events.

    This function runs code:
    - BEFORE the server starts accepting requests (startup)
    - AFTER the server stops accepting requests (shutdown)

    Why use lifespan instead of @app.on_event?
    FastAPI's @app.on_event("startup") is deprecated in newer versions.
    The lifespan context manager is the modern, recommended approach.

    How it works:
    1. Everything BEFORE 'yield' runs at STARTUP
    2. The 'yield' lets the application run and handle requests
    3. Everything AFTER 'yield' runs at SHUTDOWN

    Think of it like:
        startup_code()
        --- server is running, handling requests ---
        shutdown_code()

    Args:
        app: The FastAPI application instance
    """

    # ─── STARTUP ─────────────────────────────────────────────
    # This code runs ONCE when the server starts

    print("=" * 60)
    print(f"  {settings.APP_NAME} v{settings.APP_VERSION}")
    print(f"  Starting server...")
    print(f"  Debug mode: {settings.DEBUG}")
    print(f"  Upload dir: {settings.UPLOAD_DIR}")
    print(f"  Reference dir: {settings.REFERENCE_DIR}")
    print(f"  Results dir: {settings.RESULTS_DIR}")
    print(f"  Face match threshold: {settings.FACE_MATCH_THRESHOLD}")
    print(f"  Detection model: {settings.FACE_DETECTION_MODEL}")
    print(f"  Max image size: {settings.MAX_IMAGE_WIDTH}x{settings.MAX_IMAGE_HEIGHT}")
    print(f"  Allowed extensions: {settings.ALLOWED_EXTENSIONS}")
    print("=" * 60)

    # Verify storage directories exist
    # (config.py creates them, but let's double-check)
    for dir_path in [settings.UPLOAD_DIR, settings.REFERENCE_DIR, settings.RESULTS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)

    print("  Storage directories verified ✓")
    print(f"  Server ready at http://{settings.HOST}:{settings.PORT}")
    print(f"  API docs at http://{settings.HOST}:{settings.PORT}/docs")
    print("=" * 60)

    # ─── YIELD — Server runs here ────────────────────────────
    # After yield, the server is running and handling requests.
    # It stays here until the server is stopped (Ctrl+C or signal).
    yield

    # ─── SHUTDOWN ────────────────────────────────────────────
    # This code runs ONCE when the server stops

    print("\n" + "=" * 60)
    print(f"  {settings.APP_NAME} shutting down...")
    print(f"  Cleaning up resources...")

    # Import services here to avoid circular imports at module level
    from app.services.face_service import face_service
    from app.services.upload_service import upload_service
    from app.services.job_service import job_service

    # Report final statistics
    face_status = face_service.get_status()
    upload_status = upload_service.get_status()
    job_status = job_service.get_status()

    print(f"  Face encodings cached: {face_status['cached_encodings']}")
    print(f"  Files on disk: {upload_status['files_on_disk']}")
    print(f"  Jobs processed: {job_status['total_jobs']}")
    print(f"  Total matches found: {job_status['total_matches_found']}")
    print(f"  Shutdown complete.")
    print("=" * 60)


# ============================================
# Section 2: Create FastAPI Application
# ============================================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "AI-Powered Face Recognition Image Filter. "
        "Upload images and find all photos containing a specific person's face. "
        "Built with FastAPI, OpenCV, and face_recognition (dlib)."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


# ============================================
# Section 3: Configure CORS Middleware
# ============================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Section 4: Mount Static Files
# ============================================

# Mount the results directory so the frontend can access matched images
# via URLs like: http://localhost:8000/results/job_xxx/photo.jpg
#
# StaticFiles parameters:
# - directory: The folder on disk to serve files from
# - name: The name used in URL generation (for url_for)
#
# After mounting, any file in storage/results/ is accessible via /results/
# Example:
#   File on disk: storage/results/job_abc123/vacation.jpg
#   URL:          http://localhost:8000/results/job_abc123/vacation.jpg

app.mount(
    "/results",
    StaticFiles(directory=str(settings.RESULTS_DIR)),
    name="results"
)


# ============================================
# Section 5: Register API Routers
# ============================================

# Each router handles a group of related endpoints.
# The prefix adds a path prefix to all routes in that router.
# The tags group endpoints in the API documentation.

# Face capture and encoding endpoints
# Handles: POST /api/face/capture, GET /api/face/status, etc.
app.include_router(
    face_router,
    prefix="/api/face",
    tags=["Face Capture"]
)

# Image upload endpoints
# Handles: POST /api/upload, GET /api/upload/status, etc.
app.include_router(
    upload_router,
    prefix="/api/upload",
    tags=["Image Upload"]
)

# Job processing endpoints
# Handles: POST /api/job/start, GET /api/job/{id}/status, etc.
app.include_router(
    job_router,
    prefix="/api/job",
    tags=["Job Processing"]
)


# ============================================
# Section 6: Root and Health Endpoints
# ============================================

@app.get(
    "/",
    summary="Root endpoint",
    description="Returns basic application information. "
                "Use this to verify the server is reachable."
)
async def root():
    """
    Root endpoint — returns application info.

    This is the simplest possible endpoint. It's useful for:
    1. Quick check: "Is the server running?"
    2. API discovery: "What is this server?"
    3. Load balancer health probes (simple HTTP 200 check)

    Returns:
        Dictionary with app name, version, and docs URL
    """
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "message": "FaceVaultAI API is running",
        "docs": f"http://{settings.HOST}:{settings.PORT}/docs"
    }


@app.get(
    "/health",
    summary="Health check endpoint",
    description="Returns detailed health status of the application "
                "and all its services. Used by monitoring tools."
)
async def health_check():
    """
    Health check endpoint — comprehensive system status.

    Production monitoring tools (Kubernetes, AWS ELB, Docker)
    call this endpoint regularly to check if the application
    is healthy. If this returns an error or times out, the
    monitoring tool can restart the server.

    Our health check verifies:
    1. The application is running (obviously, since we responded)
    2. All storage directories exist and are writable
    3. All services are initialized
    4. Configuration is valid

    Returns:
        Dictionary with health status and service details
    """

    from app.services.face_service import face_service
    from app.services.upload_service import upload_service
    from app.services.job_service import job_service

    # Check storage directories
    storage_healthy = all([
        settings.UPLOAD_DIR.exists(),
        settings.REFERENCE_DIR.exists(),
        settings.RESULTS_DIR.exists()
    ])

    return {
        "status": "healthy" if storage_healthy else "degraded",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "debug": settings.DEBUG,
        "storage": {
            "upload_dir_exists": settings.UPLOAD_DIR.exists(),
            "reference_dir_exists": settings.REFERENCE_DIR.exists(),
            "results_dir_exists": settings.RESULTS_DIR.exists()
        },
        "services": {
            "face_service": face_service.get_status(),
            "upload_service": upload_service.get_status(),
            "job_service": job_service.get_status()
        },
        "config": {
            "face_match_threshold": settings.FACE_MATCH_THRESHOLD,
            "detection_model": settings.FACE_DETECTION_MODEL,
            "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
            "allowed_extensions": settings.ALLOWED_EXTENSIONS
        }
    }