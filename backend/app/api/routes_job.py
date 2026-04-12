"""
FaceVaultAI — Job Processing API Routes

HTTP endpoints for face matching job management.
These routes handle the core face recognition workflow:
starting jobs, tracking progress, and retrieving results.

Endpoints:
    POST   /api/job/start            Start a face matching job
    GET    /api/job/{job_id}/status   Get job progress/status
    GET    /api/job/{job_id}/results  Get match results
    GET    /api/job/list              List all jobs
    DELETE /api/job/{job_id}          Delete a specific job
    DELETE /api/job/clear             Clear all jobs

Polling Pattern:
    The frontend starts a job, then polls the status endpoint
    every 1-2 seconds to get real-time progress updates.
    When status is "completed", it fetches the full results.

URL prefix: /api/job (configured in main.py)
"""

from fastapi import APIRouter, HTTPException, status, Body
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse

from app.models.schemas import JobStatusResponse, ErrorResponse
from app.services.job_service import job_service
from app.services.face_service import face_service
from app.services.upload_service import upload_service


# ============================================
# Create the Router
# ============================================

router = APIRouter()


# ============================================
# Endpoint 1: Start Processing Job
# ============================================

@router.post(
    "/start",
    summary="Start a face matching job",
    description=(
        "Starts the face recognition pipeline. Requires a valid "
        "encoding_id (from face capture) and uploaded images. "
        "Returns a job_id immediately. Use the status endpoint "
        "to track progress."
    ),
    responses={
        200: {
            "description": "Job started successfully"
        },
        400: {
            "description": "Missing encoding or no images uploaded"
        }
    }
)
async def start_job(
    encoding_id: str = Body(
        ...,
        embed=True,
        description=(
            "The face encoding ID obtained from POST /api/face/capture. "
            "This identifies which face to search for in the uploaded images."
        ),
        examples=["enc_20250115_103045_a1b2c3d4"]
    )
):
    """
    Starts a face matching job.

    This is the THIRD and most critical step in the workflow:
    1. ✅ User captured face → encoding_id
    2. ✅ User uploaded images → files saved
    3. 🔨 User clicks "Start Matching" → THIS endpoint

    What happens when this is called:
    1. Validates that the encoding_id exists
    2. Checks that images have been uploaded
    3. Creates a new job with a unique job_id
    4. Runs the AI pipeline on ALL uploaded images:
       - Preprocess each image
       - Detect faces in each image
       - Encode each detected face
       - Compare each encoding against the reference
       - Record matches with confidence scores
    5. Returns the job_id for status polling

    How Body(embed=True) works:

    Without embed=True:
        Request body must be JUST the string:
        "enc_20250115_103045_a1b2c3d4"
        
        This is unusual and hard to extend.

    With embed=True:
        Request body is a JSON object with the parameter name as key:
        {"encoding_id": "enc_20250115_103045_a1b2c3d4"}
        
        This is standard JSON and easy to extend with more fields later.

    Why not use query parameter or path parameter?
    - Query parameter: GET /api/job/start?encoding_id=xxx
      → GET shouldn't have side effects (starting a job IS a side effect)
    - Path parameter: POST /api/job/start/enc_xxx
      → Makes the URL structure messy
    - Body parameter: POST /api/job/start with {"encoding_id": "xxx"}
      → Clean, standard REST practice for POST requests

    Args:
        encoding_id: The face encoding ID from the capture step

    Returns:
        Dictionary with job_id and status message
    """

    # ─── Pre-validation ──────────────────────────────────────
    # Check encoding exists BEFORE creating the job
    # This gives an immediate, clear error instead of
    # creating a job that immediately fails

    if not encoding_id or encoding_id.strip() == "":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "job_id": "",
                "message": "encoding_id is required. Please capture your face first."
            }
        )

    # Verify encoding exists
    if not face_service.has_encoding(encoding_id):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "job_id": "",
                "message": (
                    f"Face encoding '{encoding_id}' not found. "
                    f"Please capture your face again."
                )
            }
        )

    # Verify images have been uploaded
    upload_count = upload_service.get_upload_count()
    if upload_count == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "job_id": "",
                "message": "No images uploaded. Please upload images first."
            }
        )

    # ─── Start the job ───────────────────────────────────────
    # This calls job_service.create_and_run_job() which:
    # 1. Creates a job record
    # 2. Runs the AI pipeline on all images
    # 3. Returns the result

    result = await job_service.create_and_run_job(encoding_id)

    # ─── Return result ───────────────────────────────────────
    if result["success"]:
        return {
            "success": True,
            "job_id": result["job_id"],
            "message": result["message"],
            "images_to_process": upload_count
        }
    else:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "success": False,
                "job_id": result["job_id"],
                "message": result["message"]
            }
        )


# ============================================
# Endpoint 2: Get Job Status (Polling)
# ============================================

@router.get(
    "/{job_id}/status",
    summary="Get job processing status",
    description=(
        "Returns the current status and progress of a processing job. "
        "The frontend should poll this endpoint every 1-2 seconds "
        "while the job is running to show real-time progress. "
        "When status is 'completed', stop polling and fetch results."
    ),
    responses={
        200: {
            "description": "Job status retrieved",
            "model": JobStatusResponse
        },
        404: {
            "description": "Job not found"
        }
    }
)
async def get_job_status(job_id: str):
    """
    Returns the current status of a processing job.

    This is the endpoint that the frontend POLLS repeatedly.
    It's designed to be:
    - FAST (no heavy computation, just reading from memory)
    - LIGHTWEIGHT (small response payload)
    - IDEMPOTENT (calling it multiple times has no side effects)

    The frontend polling loop looks like:

    ```javascript
    const pollStatus = async (jobId) => {
        const response = await fetch(`/api/job/${jobId}/status`);
        const data = await response.json();
        
        updateProgressBar(data.progress_percent);
        updateStatusText(data.status);
        
        if (data.status === "completed") {
            fetchResults(jobId);  // Stop polling, get results
        } else if (data.status === "failed") {
            showError(data.error_message);  // Stop polling, show error
        } else {
            setTimeout(() => pollStatus(jobId), 2000);  // Poll again in 2s
        }
    };
    ```

    Path parameter {job_id}:
    FastAPI extracts "job_20250115_103045_a1b2c3d4" from the URL
    and passes it as the job_id parameter.

    GET /api/job/job_20250115_103045_a1b2c3d4/status
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                 This becomes job_id

    Args:
        job_id: The unique job identifier (from URL path)

    Returns:
        JobStatusResponse with progress info, or 404 if not found
    """

    # Retrieve job status from the job service
    job_status = job_service.get_job_status(job_id)

    # Job not found
    if job_status is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found. It may have been deleted or expired."
        )

    # Return the status
    # We return JobStatusResponse to ensure consistent format
    return JobStatusResponse(
        job_id=job_status["job_id"],
        status=job_status["status"],
        total_images=job_status["total_images"],
        processed_images=job_status["processed_images"],
        matched_images=job_status["matched_images"],
        progress_percent=job_status["progress_percent"],
        matches=job_status["matches"],
        created_at=job_status["created_at"],
        error_message=job_status["error_message"]
    )


# ============================================
# Endpoint 3: Get Job Results
# ============================================

@router.get(
    "/{job_id}/results",
    summary="Get job match results",
    description=(
        "Returns the detailed match results for a completed job. "
        "Each match includes the filename, confidence score, "
        "Euclidean distance, face location, and image URL. "
        "Results are sorted by confidence (highest first)."
    ),
    responses={
        200: {
            "description": "Results retrieved successfully"
        },
        404: {
            "description": "Job not found"
        },
        409: {
            "description": "Job not yet completed"
        }
    }
)
async def get_job_results(job_id: str):
    """
    Returns the match results for a completed job.

    This endpoint is called ONCE after the status endpoint
    reports "completed". It returns the full results including
    image URLs that the frontend uses to display the gallery.

    Why a separate endpoint from status?
    - Status is called MANY times (polling) → should be lightweight
    - Results are called ONCE → can include full data
    - Status response is small (~500 bytes)
    - Results response can be large (many matches with details)

    HTTP 409 Conflict:
    If the job exists but isn't completed yet, we return 409.
    This tells the frontend "the resource exists, but it's not
    ready yet — try again later."

    Status codes used:
    - 200: Job completed, here are the results
    - 404: Job doesn't exist
    - 409: Job exists but isn't completed yet

    Why not just return empty results for incomplete jobs?
    Because the frontend needs to KNOW that results aren't ready.
    If we returned [], the frontend couldn't distinguish between
    "no matches found" and "not done processing yet."

    Args:
        job_id: The unique job identifier

    Returns:
        Dictionary with match results and summary statistics
    """

    # Check if job exists
    job_status = job_service.get_job_status(job_id)

    if job_status is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found."
        )

    # Check if job is completed
    if not job_service.is_job_complete(job_id):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "success": False,
                "message": (
                    f"Job '{job_id}' is still {job_status['status']}. "
                    f"Progress: {job_status['progress_percent']}%. "
                    f"Please wait for completion."
                ),
                "status": job_status["status"],
                "progress_percent": job_status["progress_percent"]
            }
        )

    # Get the results
    results = job_service.get_job_results(job_id)

    if results is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Results for job '{job_id}' not found."
        )

    # Build comprehensive response
    return {
        "success": True,
        "job_id": job_id,
        "status": job_status["status"],
        "total_images_processed": job_status["total_images"],
        "total_matches": len(results),
        "matches": results,
        "summary": {
            "match_rate": (
                round(len(results) / job_status["total_images"] * 100, 1)
                if job_status["total_images"] > 0
                else 0.0
            ),
            "highest_confidence": (
                round(max(m["confidence"] for m in results) * 100, 1)
                if results
                else 0.0
            ),
            "lowest_confidence": (
                round(min(m["confidence"] for m in results) * 100, 1)
                if results
                else 0.0
            ),
            "average_confidence": (
                round(
                    sum(m["confidence"] for m in results)
                    / len(results) * 100,
                    1
                )
                if results
                else 0.0
            )
        }
    }


# ============================================
# Endpoint 4: List All Jobs
# ============================================

@router.get(
    "/list",
    summary="List all processing jobs",
    description=(
        "Returns a summary of all processing jobs. "
        "Jobs are sorted by creation time (newest first). "
        "Useful for job history and debugging."
    )
)
async def list_jobs():
    """
    Returns a list of all jobs with their basic info.

    Why this endpoint exists:
    1. Admin can see all jobs at a glance
    2. Frontend can show job history
    3. Debugging: "What jobs have been run?"
    4. If user refreshes the page, they can find their job

    Returns:
        Dictionary with job list and service statistics
    """

    jobs = job_service.list_jobs()
    service_status = job_service.get_status()

    return {
        "total_jobs": len(jobs),
        "jobs": jobs,
        "service_status": service_status
    }


# ============================================
# Endpoint 5: Delete a Specific Job
# ============================================

@router.delete(
    "/{job_id}",
    summary="Delete a specific job",
    description=(
        "Deletes a job and its associated result files. "
        "This frees disk space used by matched image copies. "
        "This action cannot be undone."
    ),
    responses={
        200: {"description": "Job deleted successfully"},
        404: {"description": "Job not found"}
    }
)
async def delete_job(job_id: str):
    """
    Deletes a specific job and its results.

    Called when:
    1. User is done viewing results
    2. User wants to free disk space
    3. Admin cleanup

    What gets deleted:
    - Job data from memory (status, matches, progress)
    - Result files from disk (copied matched images)
    - The job directory (storage/results/job_xxx/)

    What does NOT get deleted:
    - The original uploaded images (in storage/uploads/)
    - The face encoding (in storage/reference/)
    These are kept so the user can start a new job without
    re-uploading.

    Args:
        job_id: The unique job identifier

    Returns:
        Success message or 404 if not found
    """

    deleted = job_service.delete_job(job_id)

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found."
        )

    return {
        "success": True,
        "message": f"Job '{job_id}' and its results have been deleted.",
        "job_id": job_id
    }


# ============================================
# Endpoint 6: Clear All Jobs
# ============================================

@router.delete(
    "/clear",
    summary="Clear all jobs",
    description=(
        "Removes ALL jobs and their result files. "
        "This is a bulk cleanup operation. "
        "This action cannot be undone."
    )
)
async def clear_all_jobs():
    """
    Removes all jobs and their associated data.

    Nuclear cleanup — removes everything job-related.

    IMPORTANT: Route ordering matters!
    This route is DELETE /api/job/clear
    The single job delete is DELETE /api/job/{job_id}

    FastAPI matches routes in ORDER. If /{job_id} was registered
    FIRST, then /clear would be matched as job_id="clear"!

    We registered /clear AFTER /{job_id} in this file,
    BUT FastAPI actually handles this correctly because it checks
    exact matches before parameterized matches.

    However, to be safe, in some frameworks you'd need to
    register the exact match (/clear) BEFORE the parameterized
    one (/{job_id}).

    Returns:
        Dictionary with cleanup statistics
    """

    result = job_service.clear_all_jobs()

    return {
        "success": True,
        "message": result["message"],
        "details": result
    }
@router.get(
    "/{job_id}/download",
    summary="Download matched images as ZIP",
    description="Returns a ZIP file containing all images that matched the reference face."
)
async def download_matches(job_id: str):
    """
    Generates and downloads a ZIP file of all matched images.
    """
    # Verify job exists and is complete
    if not job_service.is_job_complete(job_id):
         raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Job is not complete or does not exist."
        )

    # Create ZIP
    zip_path = job_service.create_zip_of_matches(job_id)

    if not zip_path:
         raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No matches found to download."
        )

    # Return file
    return FileResponse(
        path=zip_path,
        filename=f"FaceVault_Matches_{job_id[-8:]}.zip",
        media_type="application/zip"
    )