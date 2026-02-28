"""
FaceVaultAI — Pydantic Data Models (Schemas)

These models define the exact shape of all data flowing through the API.
They serve as contracts between frontend and backend.

Three categories:
1. Request models  — What the client sends TO the API
2. Response models — What the API sends BACK to the client
3. Internal models — Data structures used within the backend

Every field has:
- A type annotation (str, float, int, etc.)
- A description (for auto-generated API docs)
- A default value or validation constraint
"""

from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


# ============================================
# Section 1: Enums (Fixed Set of Values)
# ============================================

class JobStatus(str, Enum):
    """
    Represents the current state of a processing job.

    A job goes through these states in order:
    PENDING → PROCESSING → COMPLETED
                        → FAILED (if something goes wrong)

    Why an Enum?
    Without it, status could be any string: "pending", "Pending", "PENDING",
    "in_progress", "running"... chaos. An Enum restricts to EXACT values.

    Why (str, Enum)?
    Inheriting from both 'str' and 'Enum' means:
    - JobStatus.PENDING == "pending"  → True (can compare with strings)
    - JSON serialization works automatically (serialized as "pending")
    """
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DetectionModel(str, Enum):
    """
    Face detection model choices.

    HOG: Faster, CPU-based, good for frontal faces
    CNN: Slower, GPU-accelerated, better for angled faces
    """
    HOG = "hog"
    CNN = "cnn"


# ============================================
# Section 2: Response Models
# ============================================

class HealthResponse(BaseModel):
    """
    Response for the health check endpoint.

    Every production API has a /health endpoint that monitoring tools
    (like AWS, Kubernetes, Docker) call to check if the server is alive.

    Example response:
    {
        "status": "healthy",
        "app_name": "FaceVaultAI",
        "version": "1.0.0"
    }
    """
    status: str = Field(
        default="healthy",
        description="Current health status of the application"
    )
    app_name: str = Field(
        description="Name of the application"
    )
    version: str = Field(
        description="Current version of the application"
    )


class FaceEncodingResponse(BaseModel):
    """
    Response returned after successfully encoding a user's face.

    When the user captures their face via webcam and sends the photo,
    the backend processes it and returns this response.

    Example response:
    {
        "success": true,
        "message": "Face encoding generated successfully",
        "face_count": 1,
        "encoding_id": "abc123-def456"
    }
    """
    success: bool = Field(
        description="Whether face encoding was generated successfully"
    )
    message: str = Field(
        description="Human-readable status message"
    )
    face_count: int = Field(
        description="Number of faces detected in the image"
    )
    encoding_id: str = Field(
        description="Unique identifier for this face encoding, "
                    "used to reference it in subsequent API calls"
    )


class UploadResponse(BaseModel):
    """
    Response returned after uploading images for processing.

    Example response:
    {
        "success": true,
        "message": "5 images uploaded successfully",
        "total_files": 5,
        "accepted_files": 4,
        "rejected_files": 1,
        "rejected_reasons": [
            {"filename": "doc.pdf", "reason": "Invalid file extension"}
        ],
        "job_id": "xyz789"
    }
    """
    success: bool = Field(
        description="Whether the upload was processed successfully"
    )
    message: str = Field(
        description="Human-readable status message"
    )
    total_files: int = Field(
        description="Total number of files received"
    )
    accepted_files: int = Field(
        description="Number of files that passed validation"
    )
    rejected_files: int = Field(
        description="Number of files rejected due to validation"
    )
    rejected_reasons: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of rejected files with reasons. "
                    "Each item: {'filename': '...', 'reason': '...'}"
    )
    job_id: str = Field(
        description="Unique job ID to track processing status"
    )


class MatchResult(BaseModel):
    """
    Represents a single matched image with its confidence score.

    This is the CORE output of our face recognition pipeline.

    Example:
    {
        "filename": "vacation_photo_23.jpg",
        "confidence": 0.85,
        "distance": 0.35,
        "face_location": {"top": 100, "right": 300, "bottom": 400, "left": 150},
        "image_url": "/results/job123/vacation_photo_23.jpg"
    }
    """
    filename: str = Field(
        description="Original filename of the matched image"
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Match confidence as a percentage (0.0 to 1.0). "
                    "Higher = more confident the face matches. "
                    "Calculated as: 1.0 - (distance / threshold)"
    )
    distance: float = Field(
        ge=0.0,
        description="Euclidean distance between face encodings. "
                    "Lower = more similar. Typically < 0.6 for a match"
    )
    face_location: dict[str, int] = Field(
        description="Bounding box of the matched face in the image. "
                    "Keys: 'top', 'right', 'bottom', 'left' (pixel coordinates)"
    )
    image_url: str = Field(
        description="URL path to access the matched image from the frontend"
    )


class JobStatusResponse(BaseModel):
    """
    Response for checking the status of a processing job.

    The frontend polls this endpoint to show progress to the user.

    Example (in progress):
    {
        "job_id": "xyz789",
        "status": "processing",
        "total_images": 50,
        "processed_images": 23,
        "matched_images": 5,
        "progress_percent": 46.0,
        "matches": [],
        "created_at": "2025-01-15T10:30:00",
        "error_message": null
    }

    Example (completed):
    {
        "job_id": "xyz789",
        "status": "completed",
        "total_images": 50,
        "processed_images": 50,
        "matched_images": 8,
        "progress_percent": 100.0,
        "matches": [ ... array of MatchResult ... ],
        "created_at": "2025-01-15T10:30:00",
        "error_message": null
    }
    """
    job_id: str = Field(
        description="Unique identifier for this processing job"
    )
    status: JobStatus = Field(
        description="Current status of the job"
    )
    total_images: int = Field(
        default=0,
        ge=0,
        description="Total number of images to process"
    )
    processed_images: int = Field(
        default=0,
        ge=0,
        description="Number of images processed so far"
    )
    matched_images: int = Field(
        default=0,
        ge=0,
        description="Number of images that matched the reference face"
    )
    progress_percent: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Processing progress as a percentage (0.0 to 100.0)"
    )
    matches: list[MatchResult] = Field(
        default_factory=list,
        description="List of matched images with confidence scores. "
                    "Empty until job is completed"
    )
    created_at: str = Field(
        description="ISO format timestamp when the job was created"
    )
    error_message: str | None = Field(
        default=None,
        description="Error details if the job failed. Null if no error"
    )


class ErrorResponse(BaseModel):
    """
    Standard error response returned when something goes wrong.

    Every API should have a CONSISTENT error format. The frontend
    should always know: "If success is False, check 'detail' for info."

    Example:
    {
        "success": false,
        "detail": "No face detected in the uploaded image",
        "error_code": "NO_FACE_DETECTED"
    }
    """
    success: bool = Field(
        default=False,
        description="Always False for error responses"
    )
    detail: str = Field(
        description="Human-readable error description"
    )
    error_code: str = Field(
        description="Machine-readable error code for frontend logic. "
                    "E.g., 'NO_FACE_DETECTED', 'INVALID_FILE', 'JOB_NOT_FOUND'"
    )


# ============================================
# Section 3: Internal Models (Not API-facing)
# ============================================

class FaceData(BaseModel):
    """
    Internal model representing a detected face and its encoding.

    This is NOT sent to the frontend. It's used internally by the
    processing pipeline to pass face data between components.

    The encoding is a list of 128 floats — the "fingerprint" of a face.
    """
    encoding: list[float] = Field(
        description="128-dimensional face encoding vector"
    )
    location: dict[str, int] = Field(
        description="Face bounding box: {top, right, bottom, left}"
    )
    source_file: str = Field(
        description="Path to the image file this face was found in"
    )


class JobData(BaseModel):
    """
    Internal model representing a complete processing job.

    Stored in memory (dictionary) while the job is running.
    Contains all state needed to track and report progress.
    """
    job_id: str = Field(
        description="Unique job identifier"
    )
    status: JobStatus = Field(
        default=JobStatus.PENDING,
        description="Current job status"
    )
    encoding_id: str = Field(
        description="Reference to the user's face encoding"
    )
    image_paths: list[str] = Field(
        default_factory=list,
        description="List of file paths to process"
    )
    total_images: int = Field(
        default=0,
        description="Total number of images in the job"
    )
    processed_images: int = Field(
        default=0,
        description="Count of images processed so far"
    )
    matches: list[MatchResult] = Field(
        default_factory=list,
        description="Accumulated match results"
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="ISO timestamp of job creation"
    )
    error_message: str | None = Field(
        default=None,
        description="Error message if job failed"
    )