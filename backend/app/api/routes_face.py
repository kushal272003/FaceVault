"""
FaceVaultAI — Face Capture API Routes

HTTP endpoints for face capture and encoding operations.
These routes are the entry point for the face capture workflow.

Endpoints:
    POST   /api/face/capture         Upload face image, generate encoding
    GET    /api/face/status           Check if encoding exists
    GET    /api/face/encoding/{id}    Get encoding details by ID
    DELETE /api/face/clear            Remove all face data

Architecture:
    Route handlers are THIN — they only handle HTTP concerns:
    - Extracting data from requests (file bytes, parameters)
    - Calling the service layer
    - Formatting HTTP responses (status codes, headers)

    All business logic lives in face_service.py.

URL prefix: /api/face (configured in main.py)
    So @router.post("/capture") becomes POST /api/face/capture
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

from app.models.schemas import FaceEncodingResponse, ErrorResponse
from app.services.face_service import face_service


# ============================================
# Create the Router
# ============================================

# APIRouter is like a "mini FastAPI app" that groups related endpoints.
# It's registered in main.py with a prefix and tags.
router = APIRouter()


# ============================================
# Endpoint 1: Capture Face
# ============================================

@router.post(
    "/capture",
    response_model=FaceEncodingResponse,
    summary="Capture face and generate encoding",
    description=(
        "Upload a face image (from webcam capture or file). "
        "The server will detect the face, generate a 128-dimensional "
        "encoding, and return an encoding ID for use in subsequent "
        "face matching operations. "
        "Expects exactly ONE face in the image."
    ),
    responses={
        200: {
            "description": "Face encoding generated successfully",
            "model": FaceEncodingResponse
        },
        400: {
            "description": "Invalid image or no face detected",
            "model": ErrorResponse
        },
        422: {
            "description": "Invalid file format or request"
        }
    }
)
async def capture_face(
    file: UploadFile = File(
        ...,
        description="Image file containing a face. "
                    "Supported formats: JPG, JPEG, PNG, BMP, WebP. "
                    "Maximum size: 10MB."
    )
):
    """
    Captures a face from an uploaded image and generates an encoding.

    This is the FIRST step in the face recognition workflow:
    1. User captures their face via webcam (on the frontend)
    2. Frontend sends the image to this endpoint
    3. Backend preprocesses, detects face, generates encoding
    4. Returns encoding_id to the frontend
    5. Frontend uses encoding_id when starting a matching job

    How the UploadFile parameter works:

    FastAPI sees the parameter type 'UploadFile' and knows:
    - This endpoint accepts multipart/form-data
    - The form field is named "file"
    - FastAPI will parse the multipart body and provide an UploadFile object

    File(...) means:
    - The '...' (Ellipsis) means this parameter is REQUIRED
    - If the client doesn't send a file, FastAPI returns 422 automatically

    The UploadFile object provides:
    - file.filename: Original filename (e.g., "selfie.jpg")
    - file.content_type: MIME type (e.g., "image/jpeg")
    - file.size: File size in bytes (may be None for streamed uploads)
    - file.read(): Async method to read all bytes
    - file.seek(0): Reset read position (if you need to read twice)

    Args:
        file: The uploaded image file

    Returns:
        FaceEncodingResponse with success status and encoding_id
    """

    # ─── Step 1: Read the file bytes ─────────────────────────
    # await file.read() reads ALL bytes into memory at once.
    # For a 5MB image, this uses 5MB of RAM.
    #
    # Why read all at once?
    # Our processing pipeline (OpenCV, face_recognition) needs
    # the complete image in memory anyway. Streaming would just
    # add complexity without benefit for images under 10MB.
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}"
        )

    # ─── Step 2: Get the filename ────────────────────────────
    # file.filename could be None in some edge cases
    # (e.g., programmatic uploads without a filename)
    filename = file.filename or "capture.jpg"

    # ─── Step 3: Call the service layer ──────────────────────
    # The service handles ALL business logic:
    # - Validation
    # - Preprocessing
    # - Face detection
    # - Encoding generation
    # - Storage
    #
    # The route handler doesn't need to know HOW any of that works.
    result = await face_service.process_reference_face(
        file_bytes=file_bytes,
        original_filename=filename
    )

    # ─── Step 4: Return appropriate HTTP response ────────────
    # The service returns a dict with "success" key.
    # We convert it to the proper HTTP response.
    if result["success"]:
        # 200 OK — face encoding generated successfully
        return FaceEncodingResponse(
            success=True,
            message=result["message"],
            face_count=result["face_count"],
            encoding_id=result["encoding_id"]
        )
    else:
        # 400 Bad Request — something wrong with the image
        # We use JSONResponse instead of raising HTTPException
        # because we want to return our custom error format,
        # not FastAPI's default error format.
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "message": result["message"],
                "face_count": result["face_count"],
                "encoding_id": result["encoding_id"]
            }
        )


# ============================================
# Endpoint 2: Face Status
# ============================================

@router.get(
    "/status",
    summary="Check face encoding status",
    description=(
        "Returns the current status of the face service, "
        "including cached encodings and stored reference images. "
        "Use this to check if a face has been captured before "
        "starting a matching job."
    )
)
async def get_face_status():
    """
    Returns the current status of the face capture service.

    The frontend calls this to check:
    - Has the user already captured their face?
    - Is there an encoding ready for matching?
    - How many encodings are cached?

    This helps the UI decide what to show:
    - If no encoding exists → show "Capture Face" button
    - If encoding exists → show "Start Matching" button

    Returns:
        Dictionary with face service status
    """

    service_status = face_service.get_status()

    return {
        "has_encoding": service_status["cached_encodings"] > 0,
        "cached_encodings": service_status["cached_encodings"],
        "stored_encodings": service_status["stored_encodings"],
        "reference_images": service_status["reference_images"],
        "encoding_ids": service_status["cache_ids"]
    }


# ============================================
# Endpoint 3: Get Encoding Details
# ============================================

@router.get(
    "/encoding/{encoding_id}",
    summary="Get face encoding details",
    description=(
        "Returns details about a specific face encoding. "
        "Does NOT return the actual encoding values (security). "
        "Use this to verify an encoding exists before starting a job."
    ),
    responses={
        200: {"description": "Encoding found"},
        404: {"description": "Encoding not found"}
    }
)
async def get_encoding_details(encoding_id: str):
    """
    Returns information about a specific face encoding.

    The path parameter {encoding_id} is automatically extracted
    by FastAPI from the URL:
    GET /api/face/encoding/enc_20250115_103045_a1b2c3d4
                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                           This becomes encoding_id parameter

    FastAPI does:
    1. Matches the URL pattern /encoding/{encoding_id}
    2. Extracts "enc_20250115_103045_a1b2c3d4" from the URL
    3. Passes it as the encoding_id parameter (as a string)

    Why not return the actual 128 float values?
    1. Security — face encodings are biometric data
    2. Size — 128 floats = ~1KB of JSON, unnecessary for status checks
    3. Privacy — the frontend doesn't need the raw encoding

    Args:
        encoding_id: The unique encoding identifier (from URL path)

    Returns:
        Encoding existence and basic info, or 404 if not found
    """

    # Check if the encoding exists
    if not face_service.has_encoding(encoding_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Encoding '{encoding_id}' not found"
        )

    # Get the encoding to verify it's valid
    # (but don't send the actual values to the client)
    encoding = face_service.get_encoding(encoding_id)

    if encoding is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Encoding '{encoding_id}' could not be loaded"
        )

    return {
        "encoding_id": encoding_id,
        "exists": True,
        "dimensions": len(encoding),
        "message": "Encoding is ready for face matching"
    }


# ============================================
# Endpoint 4: Clear Face Data
# ============================================

@router.delete(
    "/clear",
    summary="Clear all face data",
    description=(
        "Removes all captured face images and encodings. "
        "Use this when the user wants to start over with a new face. "
        "This action cannot be undone."
    )
)
async def clear_face_data():
    """
    Removes all face data — cached encodings and reference images.

    HTTP DELETE method is used because we're removing resources.
    REST convention:
    - GET    = read
    - POST   = create
    - PUT    = update
    - DELETE = remove

    This endpoint is called when:
    1. User wants to recapture their face
    2. User is done with the session
    3. Admin wants to reset the system

    Returns:
        Dictionary with cleanup statistics
    """

    result = face_service.clear_all()

    return {
        "success": True,
        "message": result["message"],
        "details": result
    }