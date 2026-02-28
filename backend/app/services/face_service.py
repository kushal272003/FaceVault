"""
FaceVaultAI — Face Service Layer

This service orchestrates the face capture and encoding workflow.
It connects the API routes to the processing pipeline.

Responsibilities:
1. Receive uploaded face image (from webcam capture)
2. Save it to the reference directory
3. Run preprocessing pipeline
4. Detect and encode the face
5. Save the encoding to disk
6. Return encoding metadata to the API route

This service does NOT know about HTTP, requests, or responses.
It receives Python objects and returns Python objects.
The API route handles the HTTP translation.

Usage:
    from app.services.face_service import FaceService

    face_service = FaceService()
    result = await face_service.process_reference_face(file_bytes, filename)
"""

import uuid
import shutil
import numpy as np
from pathlib import Path
from datetime import datetime

from app.config import settings
from app.models.schemas import FaceEncodingResponse
from app.processing.preprocessor import (
    preprocess_reference_image,
    get_image_dimensions,
    is_image_too_dark,
    is_image_too_bright
)
from app.processing.detector import detect_single_face, get_detection_summary
from app.processing.encoder import (
    encode_single_face,
    save_encoding,
    load_encoding,
    encoding_to_list,
    is_valid_encoding,
    get_encoding_id
)
from app.utils.file_utils import (
    generate_unique_filename,
    validate_extension,
    cleanup_directory
)


class FaceService:
    """
    Service class for face capture and encoding operations.

    Why a class instead of standalone functions?

    1. State management: The class can hold references to encodings
       in memory, avoiding repeated disk reads.

    2. Testability: You can create a FaceService instance in tests
       with different configurations.

    3. Encapsulation: All face-related business logic is grouped
       together in one place.

    4. Future extensibility: Easy to add caching, logging, or
       database integration later.

    Attributes:
        _encodings_cache: In-memory cache of encoding_id → numpy array.
                          Avoids reading .npy files from disk repeatedly.
    """

    def __init__(self) -> None:
        """
        Initialize the FaceService.

        Creates an empty encoding cache. The cache stores encoding arrays
        in memory so we don't have to read from disk every time we need
        to compare faces.

        Cache structure:
        {
            "enc_20250115_103045_a1b2c3d4": np.array([...128 floats...]),
            "enc_20250115_103050_e5f6a7b8": np.array([...128 floats...])
        }
        """
        self._encodings_cache: dict[str, np.ndarray] = {}

    async def process_reference_face(
        self,
        file_bytes: bytes,
        original_filename: str
    ) -> dict:
        """
        Processes a face image captured from the webcam.

        This is the MAIN method of this service. It runs the complete
        pipeline from raw image bytes to a saved face encoding.

        Complete flow:
        1. Validate the file (extension, size)
        2. Save the image to the reference directory
        3. Preprocess the image (resize, orient, denoise, RGB convert)
        4. Check image quality (brightness)
        5. Detect exactly one face
        6. Generate 128-d encoding
        7. Validate the encoding
        8. Save encoding to .npy file
        9. Cache the encoding in memory
        10. Return success response with encoding_id

        Why is this method async?
        Even though the AI processing is synchronous (CPU-bound),
        the file I/O operations (reading/writing files) benefit
        from being in an async context. In a production system,
        we'd run the CPU-bound work in a thread pool.
        For our project, async ensures the method signature is
        compatible with FastAPI's async route handlers.

        Args:
            file_bytes: Raw bytes of the uploaded image file.
                        This comes from the webcam capture on the frontend.
            original_filename: Original name of the file (e.g., "capture.jpg").
                               Used for extension validation and unique naming.

        Returns:
            Dictionary with processing results:
            {
                "success": True/False,
                "message": "Human-readable status",
                "face_count": 1,
                "encoding_id": "enc_20250115_103045_a1b2c3d4"
            }

        Raises:
            ValueError: If no face is detected or encoding fails
        """

        # ─── Step 1: Validate the file ───────────────────────────
        # Check file extension
        if not validate_extension(original_filename):
            return {
                "success": False,
                "message": f"Invalid file format. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}",
                "face_count": 0,
                "encoding_id": ""
            }

        # Check file size
        file_size = len(file_bytes)
        if file_size > settings.MAX_FILE_SIZE_BYTES:
            size_mb = round(file_size / (1024 * 1024), 2)
            return {
                "success": False,
                "message": f"File too large: {size_mb}MB. Maximum: {settings.MAX_FILE_SIZE_MB}MB",
                "face_count": 0,
                "encoding_id": ""
            }

        # Check if file is not empty
        if file_size == 0:
            return {
                "success": False,
                "message": "Uploaded file is empty",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 2: Save the image to reference directory ──────
        # Clean up any previous reference images
        # We only keep ONE reference face at a time
        cleanup_directory(settings.REFERENCE_DIR)

        # Generate a unique filename to avoid conflicts
        unique_filename = generate_unique_filename(original_filename)
        save_path = settings.REFERENCE_DIR / unique_filename

        # Write the raw bytes to disk
        # We use standard file I/O here (not aiofiles) because
        # the bytes are already in memory — no async benefit
        with open(save_path, "wb") as f:
            f.write(file_bytes)

        # ─── Step 3: Preprocess the image ───────────────────────
        try:
            rgb_image = preprocess_reference_image(save_path)
        except FileNotFoundError:
            return {
                "success": False,
                "message": "Failed to read the saved image file",
                "face_count": 0,
                "encoding_id": ""
            }
        except ValueError as e:
            return {
                "success": False,
                "message": f"Image processing error: {str(e)}",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 4: Check image quality ────────────────────────
        # These checks provide helpful feedback to the user
        if is_image_too_dark(rgb_image):
            return {
                "success": False,
                "message": "Image is too dark. Please ensure good lighting and retake the photo.",
                "face_count": 0,
                "encoding_id": ""
            }

        if is_image_too_bright(rgb_image):
            return {
                "success": False,
                "message": "Image is too bright/overexposed. Please avoid direct light and retake.",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 5: Detect face ───────────────────────────────
        face_location = detect_single_face(rgb_image)

        if face_location is None:
            return {
                "success": False,
                "message": "No face detected in the image. Please face the camera directly and retake.",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 6: Generate encoding ─────────────────────────
        try:
            encoding = encode_single_face(rgb_image, face_location)
        except ValueError as e:
            return {
                "success": False,
                "message": f"Failed to generate face encoding: {str(e)}",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 7: Validate the encoding ─────────────────────
        if not is_valid_encoding(encoding):
            return {
                "success": False,
                "message": "Face encoding quality is too low. Please retake with better lighting.",
                "face_count": 0,
                "encoding_id": ""
            }

        # ─── Step 8: Save encoding to disk ─────────────────────
        encoding_id = get_encoding_id()
        encoding_path = settings.REFERENCE_DIR / f"{encoding_id}.npy"
        save_encoding(encoding, encoding_path)

        # ─── Step 9: Cache the encoding in memory ──────────────
        self._encodings_cache[encoding_id] = encoding

        # ─── Step 10: Return success ───────────────────────────
        dims = get_image_dimensions(rgb_image)

        return {
            "success": True,
            "message": (
                f"Face encoding generated successfully. "
                f"Image: {dims['width']}x{dims['height']}px. "
                f"Encoding ID: {encoding_id}"
            ),
            "face_count": 1,
            "encoding_id": encoding_id
        }

    def get_encoding(self, encoding_id: str) -> np.ndarray | None:
        """
        Retrieves a face encoding by its ID.

        First checks the in-memory cache (fast).
        If not in cache, tries to load from disk (slower).
        If not on disk either, returns None.

        Cache strategy: "Cache-aside" pattern
        1. Check cache → if found, return immediately (cache HIT)
        2. If not in cache → load from disk
        3. Store in cache for next time
        4. Return the encoding

        Why cache?
        During batch processing, the reference encoding is compared
        against potentially thousands of faces. Without caching,
        we'd read the .npy file from disk for EACH comparison.
        With caching, we read once and compare from memory.

        Disk read: ~1ms per read × 1000 images = 1 second wasted
        Memory read: ~0.001ms × 1000 = 0.001 seconds (1000x faster!)

        Args:
            encoding_id: The unique ID returned by process_reference_face()

        Returns:
            NumPy array of shape (128,) or None if not found
        """

        # Check cache first (fast path)
        if encoding_id in self._encodings_cache:
            return self._encodings_cache[encoding_id]

        # Not in cache — try to load from disk
        encoding_path = settings.REFERENCE_DIR / f"{encoding_id}.npy"

        if not encoding_path.exists():
            return None

        try:
            encoding = load_encoding(encoding_path)
        except (ValueError, FileNotFoundError):
            return None

        # Store in cache for future access
        self._encodings_cache[encoding_id] = encoding

        return encoding

    def get_encoding_as_list(self, encoding_id: str) -> list[float] | None:
        """
        Retrieves a face encoding as a plain Python list.

        Convenience method for when you need JSON-serializable data
        (e.g., for API responses or debugging).

        Args:
            encoding_id: The unique encoding ID

        Returns:
            List of 128 floats, or None if encoding not found
        """

        encoding = self.get_encoding(encoding_id)

        if encoding is None:
            return None

        return encoding_to_list(encoding)

    def has_encoding(self, encoding_id: str) -> bool:
        """
        Checks if an encoding exists (in cache or on disk).

        Used by other services to validate encoding_id before
        starting a processing job.

        Args:
            encoding_id: The unique encoding ID

        Returns:
            True if the encoding exists, False otherwise
        """

        # Check cache
        if encoding_id in self._encodings_cache:
            return True

        # Check disk
        encoding_path = settings.REFERENCE_DIR / f"{encoding_id}.npy"
        return encoding_path.exists()

    def delete_encoding(self, encoding_id: str) -> bool:
        """
        Deletes a face encoding from both cache and disk.

        Used when the user wants to start over with a new face capture.

        Args:
            encoding_id: The unique encoding ID

        Returns:
            True if deletion was successful, False if encoding not found
        """

        deleted = False

        # Remove from cache
        if encoding_id in self._encodings_cache:
            del self._encodings_cache[encoding_id]
            deleted = True

        # Remove from disk
        encoding_path = settings.REFERENCE_DIR / f"{encoding_id}.npy"
        if encoding_path.exists():
            encoding_path.unlink()
            deleted = True

        return deleted

    def clear_all(self) -> dict:
        """
        Removes ALL reference data — all face images and encodings.

        Used for cleanup or when starting a completely fresh session.

        Returns:
            Dictionary with cleanup statistics
        """

        # Clear the in-memory cache
        cache_count = len(self._encodings_cache)
        self._encodings_cache.clear()

        # Clear the reference directory on disk
        files_deleted = cleanup_directory(settings.REFERENCE_DIR)

        return {
            "cache_cleared": cache_count,
            "files_deleted": files_deleted,
            "message": f"Cleared {cache_count} cached encodings and {files_deleted} files"
        }

    def get_status(self) -> dict:
        """
        Returns the current status of the face service.

        Useful for health checks and debugging.

        Returns:
            Dictionary with service status information
        """

        # Count .npy files on disk
        npy_files = list(settings.REFERENCE_DIR.glob("*.npy"))

        # Count image files on disk
        image_files = [
            f for f in settings.REFERENCE_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in settings.ALLOWED_EXTENSIONS
        ] if settings.REFERENCE_DIR.exists() else []

        return {
            "cached_encodings": len(self._encodings_cache),
            "stored_encodings": len(npy_files),
            "reference_images": len(image_files),
            "reference_dir": str(settings.REFERENCE_DIR),
            "cache_ids": list(self._encodings_cache.keys())
        }


# ============================================
# Singleton Instance
# ============================================
# Create a single instance that the entire application shares.
# All API routes will import and use this same instance.
#
# Why singleton?
# The _encodings_cache dictionary must be shared across all
# API calls. If each route created its own FaceService,
# each would have its own empty cache — defeating the purpose.

face_service = FaceService()