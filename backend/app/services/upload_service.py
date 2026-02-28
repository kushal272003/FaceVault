"""
FaceVaultAI — Upload Service Layer

This service handles batch image upload operations:
1. Receives multiple image files
2. Validates each file (extension, size, readability)
3. Saves valid files to the uploads directory
4. Tracks rejected files with reasons
5. Returns upload summary with file paths

The service does NOT process images for face recognition.
That responsibility belongs to the Job Service.

Design pattern: Each method returns a result dict, not exceptions.
This gives the API route clean data to return to the frontend.

Usage:
    from app.services.upload_service import upload_service

    result = await upload_service.process_uploads(files_data)
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from app.config import settings
from app.utils.file_utils import (
    generate_unique_filename,
    validate_extension,
    validate_file_size,
    get_file_size_mb,
    cleanup_directory,
    list_image_files
)


class UploadService:
    """
    Service class for managing image uploads.

    Handles the complete upload lifecycle:
    - Receiving raw file bytes
    - Validating files against rules
    - Saving to disk with unique names
    - Tracking upload history
    - Cleaning up old uploads

    Why a class?
    The service maintains state:
    - _upload_history: Tracks all upload sessions
    - _current_files: Maps original names to saved paths

    This state is needed by the job service to know which files
    to process.

    Attributes:
        _upload_history: List of upload session summaries
        _current_files: Dict mapping original filenames to saved paths
    """

    def __init__(self) -> None:
        """
        Initialize the UploadService.

        _upload_history stores a record of each upload batch:
        [
            {
                "timestamp": "2025-01-15T10:30:00",
                "total": 50,
                "accepted": 47,
                "rejected": 3
            },
            ...
        ]

        _current_files maps original names to saved paths:
        {
            "vacation_photo.jpg": Path("storage/uploads/20250115_a1b2_vacation_photo.jpg"),
            "group_pic.png": Path("storage/uploads/20250115_c3d4_group_pic.png")
        }
        This mapping helps us report results using original filenames
        (which the user recognizes) rather than our renamed files.
        """
        self._upload_history: list[dict] = []
        self._current_files: dict[str, Path] = {}

    async def process_uploads(
        self,
        files_data: list[tuple[str, bytes]]
    ) -> dict:
        """
        Processes a batch of uploaded files.

        This is the MAIN method of the upload service. It:
        1. Cleans up previous uploads (fresh start each time)
        2. Validates each file
        3. Saves valid files to disk
        4. Returns a detailed summary

        Why clean up previous uploads?
        Each "session" is independent. When a user uploads new images,
        we remove the old ones to:
        - Prevent disk space exhaustion
        - Avoid processing old images in the new job
        - Keep the system stateless between sessions

        Args:
            files_data: List of (filename, file_bytes) tuples.
                        Each tuple represents one uploaded file.
                        
                        Example:
                        [
                            ("photo1.jpg", b"\\xff\\xd8\\xff..."),
                            ("photo2.png", b"\\x89PNG..."),
                            ("doc.pdf", b"%PDF...")
                        ]

        Returns:
            Dictionary with upload results:
            {
                "success": True,
                "message": "5 images uploaded successfully",
                "total_files": 7,
                "accepted_files": 5,
                "rejected_files": 2,
                "rejected_reasons": [
                    {"filename": "doc.pdf", "reason": "Invalid file extension"},
                    {"filename": "huge.jpg", "reason": "File too large (15.2MB)"}
                ],
                "saved_paths": ["path1.jpg", "path2.png", ...]
            }
        """

        # ─── Step 1: Validate input ─────────────────────────────
        if not files_data:
            return {
                "success": False,
                "message": "No files received",
                "total_files": 0,
                "accepted_files": 0,
                "rejected_files": 0,
                "rejected_reasons": [],
                "saved_paths": []
            }

        # ─── Step 2: Clean up previous uploads ──────────────────
        # Each upload batch starts fresh
        cleanup_directory(settings.UPLOAD_DIR)
        self._current_files.clear()

        # ─── Step 3: Process each file ──────────────────────────
        accepted_paths = []
        rejected_reasons = []

        for original_filename, file_bytes in files_data:

            # Validate this individual file
            rejection_reason = self._validate_file(
                original_filename,
                file_bytes
            )

            if rejection_reason is not None:
                # File was rejected — record the reason
                rejected_reasons.append({
                    "filename": original_filename,
                    "reason": rejection_reason
                })
                continue

            # File is valid — save it to disk
            saved_path = self._save_file(original_filename, file_bytes)

            if saved_path is not None:
                accepted_paths.append(str(saved_path))
                self._current_files[original_filename] = saved_path
            else:
                # Save failed (disk error, etc.)
                rejected_reasons.append({
                    "filename": original_filename,
                    "reason": "Failed to save file to disk"
                })

        # ─── Step 4: Build response ─────────────────────────────
        total = len(files_data)
        accepted = len(accepted_paths)
        rejected = len(rejected_reasons)

        # Record this upload session in history
        self._upload_history.append({
            "timestamp": datetime.now().isoformat(),
            "total": total,
            "accepted": accepted,
            "rejected": rejected
        })

        # Build human-readable message
        if accepted == 0:
            message = "No valid images found in the upload"
            success = False
        elif rejected == 0:
            message = f"All {accepted} images uploaded successfully"
            success = True
        else:
            message = (
                f"{accepted} images uploaded successfully. "
                f"{rejected} files were rejected."
            )
            success = True

        return {
            "success": success,
            "message": message,
            "total_files": total,
            "accepted_files": accepted,
            "rejected_files": rejected,
            "rejected_reasons": rejected_reasons,
            "saved_paths": accepted_paths
        }

    def _validate_file(
        self,
        filename: str,
        file_bytes: bytes
    ) -> str | None:
        """
        Validates a single file against all rules.

        Returns None if the file is valid, or a rejection reason string
        if the file should be rejected.

        Why return None for success?
        This pattern is called "error-as-value." None means "no error."
        It's more Pythonic than returning (True, "") or raising exceptions
        for expected validation failures.

        Validation checks (in order):
        1. Filename must not be empty
        2. File extension must be in the allowed list
        3. File must not be empty (0 bytes)
        4. File must not exceed max size
        5. File must be a valid image (decodable by OpenCV)

        Args:
            filename: Original filename from the upload
            file_bytes: Raw file content as bytes

        Returns:
            None if file is valid, or a string describing why it was rejected
        """

        # Check 1: Filename exists
        if not filename or filename.strip() == "":
            return "Filename is empty"

        # Check 2: Extension is allowed
        if not validate_extension(filename):
            allowed = ", ".join(settings.ALLOWED_EXTENSIONS)
            return f"Invalid file extension. Allowed: {allowed}"

        # Check 3: File is not empty
        if not file_bytes or len(file_bytes) == 0:
            return "File is empty (0 bytes)"

        # Check 4: File size within limit
        file_size = len(file_bytes)
        if not validate_file_size(file_size):
            size_mb = get_file_size_mb(file_size)
            return (
                f"File too large: {size_mb}MB. "
                f"Maximum allowed: {settings.MAX_FILE_SIZE_MB}MB"
            )

        # Check 5: File is a valid, decodable image
        if not self._is_valid_image(file_bytes):
            return "File is not a valid image or is corrupted"

        # All checks passed — file is valid
        return None

    def _is_valid_image(self, file_bytes: bytes) -> bool:
        """
        Checks if raw bytes represent a valid, decodable image.

        Why do we need this check?
        A file could have a .jpg extension but contain:
        - Random binary data
        - A text file renamed to .jpg
        - A corrupted image (truncated download)
        - A valid file in an unsupported format

        Extension checking alone is NOT sufficient for security
        or correctness. We must actually TRY to decode the image.

        How it works:
        1. Convert bytes to a NumPy array of uint8
        2. Ask OpenCV to decode it
        3. If OpenCV returns None → invalid image
        4. If decoded image has 0 dimensions → invalid
        5. If decoded successfully → valid image

        This is fast (~1ms per image) because OpenCV only reads
        the image header and first few bytes to validate.

        Args:
            file_bytes: Raw file content

        Returns:
            True if the bytes can be decoded as an image
        """

        try:
            # Convert bytes to a NumPy array of unsigned 8-bit integers
            # This doesn't decode the image — just wraps bytes in array form
            #
            # file_bytes = b"\\xff\\xd8\\xff\\xe0..."  (JPEG bytes)
            # np_array = [255, 216, 255, 224, ...]      (same data as uint8)
            np_array = np.frombuffer(file_bytes, dtype=np.uint8)

            # Ask OpenCV to decode the byte array into a pixel array
            # cv2.IMREAD_COLOR = decode as 3-channel BGR
            #
            # Internally, OpenCV:
            # 1. Reads the first few bytes to detect format (JPEG magic: FF D8)
            # 2. Parses the file header for dimensions and encoding
            # 3. Decompresses the pixel data
            # 4. Returns a NumPy array of shape (height, width, 3)
            #
            # If ANY step fails → returns None
            image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

            # Check if decoding succeeded
            if image is None:
                return False

            # Check if the image has valid dimensions
            # A "valid" decode might return a 0×0 image for some edge cases
            height, width = image.shape[:2]
            if height < 10 or width < 10:
                return False

            return True

        except Exception:
            # Any unexpected error during decoding = invalid image
            return False

    def _save_file(
        self,
        original_filename: str,
        file_bytes: bytes
    ) -> Path | None:
        """
        Saves a validated file to the uploads directory.

        The file is saved with a unique name (timestamp + UUID + original)
        to prevent collisions when multiple users upload files with the
        same name.

        Args:
            original_filename: Original name from the upload
            file_bytes: Validated file content

        Returns:
            Path to the saved file, or None if saving failed
        """

        try:
            # Generate a unique, safe filename
            unique_name = generate_unique_filename(original_filename)

            # Construct full save path
            save_path = settings.UPLOAD_DIR / unique_name

            # Write bytes to disk
            with open(save_path, "wb") as f:
                f.write(file_bytes)

            # Verify the file was actually written
            if not save_path.exists():
                return None

            # Verify the file size matches
            # This catches rare disk errors where write appears to succeed
            # but file is truncated
            if save_path.stat().st_size != len(file_bytes):
                # File is corrupted — delete and report failure
                save_path.unlink()
                return None

            return save_path

        except (OSError, IOError) as e:
            # Disk full, permission denied, path too long, etc.
            print(f"Warning: Failed to save {original_filename}: {e}")
            return None

    # ============================================
    # Public Query Methods
    # ============================================

    def get_saved_file_paths(self) -> list[Path]:
        """
        Returns list of all currently saved upload file paths.

        This is used by the Job Service to know which files to process.
        It reads from the ACTUAL directory (not from memory) to ensure
        accuracy even if files were modified outside our service.

        Returns:
            Sorted list of Path objects for valid image files
            in the uploads directory
        """

        return list_image_files(settings.UPLOAD_DIR)

    def get_upload_count(self) -> int:
        """
        Returns the number of currently saved uploaded files.

        Quick check without scanning all file metadata.

        Returns:
            Number of valid image files in the uploads directory
        """

        return len(self.get_saved_file_paths())

    def get_file_mapping(self) -> dict[str, str]:
        """
        Returns mapping of original filenames to saved filenames.

        Used by the job service to report results using original
        filenames (that the user recognizes) instead of our
        internal unique filenames.

        Returns:
            Dict mapping original name → saved path string
            Example: {"vacation.jpg": "20250115_a1b2_vacation.jpg"}
        """

        return {
            original: str(saved_path.name)
            for original, saved_path in self._current_files.items()
        }

    def get_upload_history(self) -> list[dict]:
        """
        Returns history of all upload sessions in this server lifetime.

        Useful for debugging and monitoring:
        "How many upload batches have been processed?"
        "What was the acceptance rate?"

        Returns:
            List of upload session summaries
        """

        return self._upload_history.copy()

    # ============================================
    # Cleanup Methods
    # ============================================

    def clear_uploads(self) -> dict:
        """
        Removes all uploaded files and resets state.

        Called when:
        - User starts a new session
        - Processing is complete and files are no longer needed
        - Admin wants to free disk space

        Returns:
            Dictionary with cleanup statistics
        """

        files_deleted = cleanup_directory(settings.UPLOAD_DIR)
        files_tracked = len(self._current_files)

        self._current_files.clear()

        return {
            "files_deleted": files_deleted,
            "files_tracked_cleared": files_tracked,
            "message": f"Cleared {files_deleted} uploaded files"
        }

    def get_status(self) -> dict:
        """
        Returns current status of the upload service.

        Used for health checks and the admin dashboard.

        Returns:
            Dictionary with service status
        """

        saved_files = self.get_saved_file_paths()

        # Calculate total size of uploaded files
        total_size_bytes = sum(
            f.stat().st_size for f in saved_files
            if f.exists()
        )

        return {
            "files_on_disk": len(saved_files),
            "files_tracked": len(self._current_files),
            "total_size_mb": round(total_size_bytes / (1024 * 1024), 2),
            "upload_sessions": len(self._upload_history),
            "upload_dir": str(settings.UPLOAD_DIR)
        }


# ============================================
# Singleton Instance
# ============================================
# Single shared instance across all API routes.
# Maintains upload state throughout the server lifetime.

upload_service = UploadService()