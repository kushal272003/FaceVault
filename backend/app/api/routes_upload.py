"""
FaceVaultAI — Image Upload API Routes

HTTP endpoints for batch image upload operations.
These routes handle receiving, validating, and storing
multiple image files for face matching.

Endpoints:
    POST   /api/upload         Upload multiple images
    GET    /api/upload/status   Check upload service status
    GET    /api/upload/files    List all uploaded files
    DELETE /api/upload/clear    Remove all uploaded files

Upload Flow:
    1. Frontend sends multiple files in one POST request
    2. Route handler reads each file's bytes
    3. Upload service validates and saves each file
    4. Route returns summary (accepted/rejected counts)

URL prefix: /api/upload (configured in main.py)
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

from app.models.schemas import UploadResponse
from app.services.upload_service import upload_service
from app.config import settings


# ============================================
# Create the Router
# ============================================

router = APIRouter()


# ============================================
# Endpoint 1: Upload Multiple Images
# ============================================

@router.post(
    "",
    response_model=UploadResponse,
    summary="Upload images for face matching",
    description=(
        "Upload one or more images to search for matching faces. "
        "Each image is validated for format, size, and readability. "
        "Valid images are saved for processing. Invalid images are "
        "rejected with specific reasons. "
        f"Supported formats: {', '.join(settings.ALLOWED_EXTENSIONS)}. "
        f"Maximum file size: {settings.MAX_FILE_SIZE_MB}MB per file."
    ),
    responses={
        200: {
            "description": "Upload processed (some files may be rejected)",
            "model": UploadResponse
        },
        400: {
            "description": "No files received or all files rejected"
        }
    }
)
async def upload_images(
    files: list[UploadFile] = File(
        ...,
        description=(
            "One or more image files to upload. "
            "Each file is validated independently. "
            "Valid files are saved, invalid files are rejected "
            "with specific reasons."
        )
    )
):
    """
    Uploads multiple images for face recognition processing.

    This is the SECOND step in the face recognition workflow:
    1. User captured their face → got encoding_id
    2. User selects images → sends to THIS endpoint
    3. Backend validates and saves each image
    4. User starts a matching job (next step)

    How list[UploadFile] works:

    When the frontend sends multiple files with the same form field name
    ("files"), FastAPI collects them all into a Python list:

        <input type="file" name="files" multiple />

        or in JavaScript:
        formData.append("files", file1);
        formData.append("files", file2);
        formData.append("files", file3);

    FastAPI sees 3 form parts all named "files" and creates:
        files = [UploadFile(file1), UploadFile(file2), UploadFile(file3)]

    Why read ALL files before processing?
    We read all file bytes FIRST, then process. This is because:
    1. UploadFile objects are connected to the HTTP stream
    2. Once we start processing (which takes time), the HTTP
       connection might timeout
    3. Reading first ensures we have all data safely in memory
    4. Then we can take our time validating and saving

    Args:
        files: List of uploaded image files

    Returns:
        UploadResponse with accepted/rejected counts and details
    """

    # ─── Step 1: Validate we received files ──────────────────
    if not files:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "message": "No files received. Please select at least one image.",
                "total_files": 0,
                "accepted_files": 0,
                "rejected_files": 0,
                "rejected_reasons": [],
                "job_id": ""
            }
        )

    # ─── Step 2: Read all file bytes ─────────────────────────
    # We read ALL files into memory first, then process.
    #
    # Why not process one-by-one as we read?
    # Because await file.read() is an I/O operation tied to the
    # HTTP request. If we intersperse reading with processing
    # (which is CPU-heavy), the HTTP connection could timeout.
    #
    # Memory consideration:
    # 50 files × 5MB each = 250MB in RAM
    # For a single-user application, this is fine.
    # For production with thousands of users, you'd stream
    # files to disk first, then process from disk.

    files_data = []

    for file in files:
        try:
            # Read the file content
            file_bytes = await file.read()

            # Get the filename (default to "unknown.jpg" if missing)
            filename = file.filename or "unknown.jpg"

            files_data.append((filename, file_bytes))

        except Exception as e:
            # If we can't even READ a file, record it as rejected
            filename = file.filename or "unknown"
            files_data.append((filename, b""))
            # Empty bytes will be caught by the service's
            # validation (rejected as "empty file")

    # ─── Step 3: Delegate to service layer ───────────────────
    # The upload service handles ALL validation and storage.
    # The route handler doesn't know about file extensions,
    # size limits, or image validation — that's the service's job.
    result = await upload_service.process_uploads(files_data)

    # ─── Step 4: Return appropriate response ─────────────────
    if result["success"]:
        return UploadResponse(
            success=True,
            message=result["message"],
            total_files=result["total_files"],
            accepted_files=result["accepted_files"],
            rejected_files=result["rejected_files"],
            rejected_reasons=result["rejected_reasons"],
            job_id=""  # Job ID is assigned when processing starts
        )
    else:
        # All files rejected or other failure
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "message": result["message"],
                "total_files": result["total_files"],
                "accepted_files": result["accepted_files"],
                "rejected_files": result["rejected_files"],
                "rejected_reasons": result["rejected_reasons"],
                "job_id": ""
            }
        )


# ============================================
# Endpoint 2: Upload Status
# ============================================

@router.get(
    "/status",
    summary="Check upload service status",
    description=(
        "Returns information about currently uploaded files, "
        "including count, total size, and upload history. "
        "Use this to check if images are ready for processing."
    )
)
async def get_upload_status():
    """
    Returns the current status of the upload service.

    The frontend calls this to:
    - Check if images have been uploaded
    - Show the number of uploaded images
    - Show the total size of uploaded images
    - Decide whether to show "Upload Images" or "Start Matching"

    Why is this a separate endpoint from the upload itself?
    Because the frontend might need to check status on page load
    (e.g., user refreshed the page) without re-uploading.

    Returns:
        Dictionary with upload service status
    """

    service_status = upload_service.get_status()

    return {
        "has_uploads": service_status["files_on_disk"] > 0,
        "files_count": service_status["files_on_disk"],
        "total_size_mb": service_status["total_size_mb"],
        "upload_sessions": service_status["upload_sessions"],
        "upload_dir": service_status["upload_dir"]
    }


# ============================================
# Endpoint 3: List Uploaded Files
# ============================================

@router.get(
    "/files",
    summary="List all uploaded files",
    description=(
        "Returns a list of all currently uploaded image files "
        "with their names and sizes. Useful for the frontend "
        "to show a preview of uploaded images."
    )
)
async def list_uploaded_files():
    """
    Returns a list of all uploaded files with basic metadata.

    This endpoint is called by the frontend to show:
    - File names in a list/grid
    - File sizes
    - Total count
    - Preview of what will be processed

    Why list from disk, not from memory?
    The get_saved_file_paths() method reads the actual disk
    directory. This ensures accuracy even if:
    - Files were deleted manually
    - The server was restarted (losing in-memory state)
    - Disk errors occurred

    Returns:
        Dictionary with file list and summary
    """

    file_paths = upload_service.get_saved_file_paths()

    # Build file info list
    files_info = []
    total_size = 0

    for file_path in file_paths:
        if file_path.exists():
            size = file_path.stat().st_size
            total_size += size

            files_info.append({
                "filename": file_path.name,
                "size_bytes": size,
                "size_mb": round(size / (1024 * 1024), 2),
                "extension": file_path.suffix.lower()
            })

    return {
        "total_files": len(files_info),
        "total_size_mb": round(total_size / (1024 * 1024), 2),
        "files": files_info
    }


# ============================================
# Endpoint 4: Clear Uploads
# ============================================

@router.delete(
    "/clear",
    summary="Clear all uploaded files",
    description=(
        "Removes all uploaded images from the server. "
        "Use this when the user wants to start over with "
        "new images. This action cannot be undone."
    )
)
async def clear_uploads():
    """
    Removes all uploaded files and resets upload state.

    Called when:
    1. User wants to upload different images
    2. Processing is complete and cleanup is needed
    3. User navigates away and comes back
    4. Admin wants to free disk space

    Why DELETE method?
    REST convention: DELETE removes resources.
    This endpoint removes all uploaded files (resources).

    Returns:
        Dictionary with cleanup statistics
    """

    result = upload_service.clear_uploads()

    return {
        "success": True,
        "message": result["message"],
        "details": result
    }