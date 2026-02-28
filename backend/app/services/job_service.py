"""
FaceVaultAI — Job Service Layer

This service orchestrates the COMPLETE face matching pipeline.
It is the most important service — the "conductor" that coordinates
all other services and processing modules.

Responsibilities:
1. Create processing jobs (with unique IDs)
2. Run the AI pipeline on each uploaded image
3. Track progress in real-time
4. Store match results
5. Handle errors gracefully (one bad image shouldn't crash the whole job)
6. Provide job status for frontend polling

Job Lifecycle:
    PENDING → PROCESSING → COMPLETED
                        → FAILED

Usage:
    from app.services.job_service import job_service

    # Create and start a job:
    job_id = await job_service.create_and_run_job(encoding_id)

    # Check status:
    status = job_service.get_job_status(job_id)

    # Get results:
    results = job_service.get_job_results(job_id)
"""

import uuid
import shutil
import traceback
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Any

from app.config import settings
from app.models.schemas import (
    JobStatus,
    JobData,
    JobStatusResponse,
    MatchResult,
    FaceData
)
from app.services.face_service import face_service
from app.services.upload_service import upload_service
from app.processing.preprocessor import (
    preprocess_image,
    get_image_dimensions,
    is_image_too_dark,
    is_image_too_bright
)
from app.processing.detector import detect_faces, face_location_to_dict
from app.processing.encoder import (
    encode_faces,
    is_valid_encoding,
    encoding_to_list
)
from app.processing.matcher import compare_single_face
from app.utils.file_utils import get_job_directory


class JobService:
    """
    Service class for managing face recognition processing jobs.

    This is the central coordinator of the application. It:
    - Creates jobs with unique IDs
    - Stores job state in memory
    - Runs the AI pipeline on each image
    - Tracks and reports progress
    - Handles per-image errors without crashing

    Why in-memory storage (not database)?
    For this project, we store jobs in a Python dictionary.
    In production, you'd use Redis or a database. But for learning:
    - Simpler to understand
    - No external dependencies
    - Fast enough for single-user usage
    - Jobs are ephemeral (we don't need persistence across restarts)

    Attributes:
        _jobs: Dictionary mapping job_id → JobData
               This is our "database" for job tracking.
    """

    def __init__(self) -> None:
        """
        Initialize the JobService with an empty jobs dictionary.

        _jobs structure:
        {
            "job_abc123": JobData(
                job_id="job_abc123",
                status=JobStatus.PROCESSING,
                encoding_id="enc_xyz789",
                total_images=50,
                processed_images=23,
                matches=[MatchResult(...), ...],
                ...
            ),
            "job_def456": JobData(...)
        }
        """
        self._jobs: dict[str, JobData] = {}

    # ============================================
    # Section 1: Job Creation
    # ============================================

    def _generate_job_id(self) -> str:
        """
        Generates a unique job identifier.

        Format: "job_{timestamp}_{uuid}"
        Example: "job_20250115_103045_a1b2c3d4"

        The timestamp prefix makes job IDs:
        1. Human-readable (you can see WHEN it was created)
        2. Sortable (newer jobs have "larger" IDs)
        3. Unique (UUID ensures no collisions even at same timestamp)

        Returns:
            Unique job ID string
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uuid = uuid.uuid4().hex[:8]
        return f"job_{timestamp}_{short_uuid}"

    async def create_and_run_job(
        self,
        encoding_id: str
    ) -> dict:
        """
        Creates a new processing job and runs it.

        This is the MAIN entry point for starting face matching.
        It does everything:
        1. Validates the encoding exists
        2. Gets the list of uploaded files
        3. Creates a job record
        4. Runs the AI pipeline on each image
        5. Returns the job ID for status polling

        Why is this one big method instead of separate create/run?
        For our project, creating and running happen immediately.
        In a production system with a message queue (like Celery),
        you'd separate them:
        - create_job() → saves to database, publishes to queue
        - run_job() → worker picks up from queue, processes

        For our learning project, running inline is simpler and
        lets us understand the complete flow.

        Args:
            encoding_id: The reference face encoding ID (from face capture).
                         This is the face we're searching for.

        Returns:
            Dictionary with job creation result:
            {
                "success": True/False,
                "job_id": "job_xxx",
                "message": "Processing started..."
            }
        """

        # ─── Validate encoding exists ────────────────────────────
        if not face_service.has_encoding(encoding_id):
            return {
                "success": False,
                "job_id": "",
                "message": (
                    f"Face encoding '{encoding_id}' not found. "
                    f"Please capture your face first."
                )
            }

        # ─── Get the reference encoding ──────────────────────────
        reference_encoding = face_service.get_encoding(encoding_id)
        if reference_encoding is None:
            return {
                "success": False,
                "job_id": "",
                "message": "Failed to load face encoding from storage."
            }

        # ─── Get uploaded file paths ─────────────────────────────
        image_paths = upload_service.get_saved_file_paths()

        if not image_paths:
            return {
                "success": False,
                "job_id": "",
                "message": "No uploaded images found. Please upload images first."
            }

        # ─── Create job record ───────────────────────────────────
        job_id = self._generate_job_id()

        job_data = JobData(
            job_id=job_id,
            status=JobStatus.PENDING,
            encoding_id=encoding_id,
            image_paths=[str(p) for p in image_paths],
            total_images=len(image_paths),
            processed_images=0,
            matches=[],
            created_at=datetime.now().isoformat(),
            error_message=None
        )

        # Store in our jobs dictionary
        self._jobs[job_id] = job_data

        # ─── Run the processing pipeline ─────────────────────────
        # In production, this would be sent to a background worker.
        # For our project, we run it directly (synchronously within async).
        await self._process_job(job_id, reference_encoding, image_paths)

        # ─── Return result ───────────────────────────────────────
        final_status = self._jobs[job_id].status

        if final_status == JobStatus.COMPLETED:
            match_count = len(self._jobs[job_id].matches)
            return {
                "success": True,
                "job_id": job_id,
                "message": (
                    f"Processing complete. Found {match_count} matching "
                    f"images out of {len(image_paths)} total."
                )
            }
        else:
            return {
                "success": False,
                "job_id": job_id,
                "message": (
                    f"Processing failed: "
                    f"{self._jobs[job_id].error_message}"
                )
            }

    # ============================================
    # Section 2: Core Processing Pipeline
    # ============================================

    async def _process_job(
        self,
        job_id: str,
        reference_encoding: np.ndarray,
        image_paths: list[Path]
    ) -> None:
        """
        Runs the face recognition pipeline on all images in a job.

        This is where ALL the AI processing happens. For each image:
        1. Preprocess (resize, orient, denoise, BGR→RGB)
        2. Detect faces
        3. Encode each detected face
        4. Compare each encoding against the reference
        5. If match → save to results

        CRITICAL DESIGN DECISION: Error Isolation
        If ONE image fails (corrupted, unreadable), we:
        - Log the error
        - Skip that image
        - Continue processing the rest

        We do NOT stop the entire job because of one bad image.
        If a user uploads 100 images and #47 is corrupted,
        they still get results for the other 99.

        Args:
            job_id: The job's unique identifier
            reference_encoding: The user's 128-d face encoding
            image_paths: List of image file paths to process
        """

        job = self._jobs[job_id]

        # Update status to PROCESSING
        job.status = JobStatus.PROCESSING

        # Create a results directory for this job
        job_results_dir = get_job_directory(job_id)

        # Track statistics
        total_faces_found = 0
        total_faces_matched = 0
        errors = []

        try:
            # Process each image one by one
            for index, image_path in enumerate(image_paths):

                # Process this single image (with error isolation)
                image_matches = self._process_single_image(
                    image_path=image_path,
                    reference_encoding=reference_encoding,
                    job_results_dir=job_results_dir
                )

                # image_matches is a dict with results for this image
                if image_matches["success"]:
                    total_faces_found += image_matches["faces_found"]
                    total_faces_matched += len(image_matches["matches"])

                    # Add matches to job results
                    for match in image_matches["matches"]:
                        job.matches.append(match)
                else:
                    # Image processing failed — record but continue
                    errors.append({
                        "file": Path(image_path).name,
                        "error": image_matches["error"]
                    })

                # Update progress
                job.processed_images = index + 1

            # ─── All images processed ────────────────────────────
            # Sort matches by confidence (highest first)
            job.matches.sort(
                key=lambda m: m.confidence,
                reverse=True
            )

            # Mark job as completed
            job.status = JobStatus.COMPLETED

            # If there were any errors, note them but still mark complete
            if errors:
                job.error_message = (
                    f"Completed with {len(errors)} image errors. "
                    f"Processed {job.processed_images - len(errors)} "
                    f"images successfully."
                )

        except Exception as e:
            # Catastrophic failure — entire job failed
            # This should rarely happen since individual image errors
            # are caught in _process_single_image
            job.status = JobStatus.FAILED
            job.error_message = f"Job failed: {str(e)}"

            # Log the full traceback for debugging
            print(f"JOB FAILED [{job_id}]: {traceback.format_exc()}")

    def _process_single_image(
        self,
        image_path: Path,
        reference_encoding: np.ndarray,
        job_results_dir: Path
    ) -> dict:
        """
        Processes a SINGLE image through the complete AI pipeline.

        This is the core function where all four processing stages
        (preprocess → detect → encode → match) come together.

        Error isolation: This method catches ALL exceptions internally.
        It NEVER raises — it returns a result dict with success=False
        if anything goes wrong.

        Args:
            image_path: Path to the image file
            reference_encoding: The user's 128-d face encoding
            job_results_dir: Directory to copy matched images to

        Returns:
            Dictionary with processing results:
            {
                "success": True/False,
                "faces_found": 2,
                "matches": [MatchResult, ...],
                "error": None or "error message"
            }
        """

        try:
            image_path = Path(image_path)
            filename = image_path.name

            # ─── Stage 1: Preprocess ─────────────────────────────
            # Resize, orient, denoise, convert to RGB
            # We skip denoising for batch processing (speed optimization)
            rgb_image = preprocess_image(
                file_path=image_path,
                apply_denoise=False
            )

            # Skip very dark or very bright images (unreliable detection)
            if is_image_too_dark(rgb_image):
                return {
                    "success": True,
                    "faces_found": 0,
                    "matches": [],
                    "error": None
                }

            if is_image_too_bright(rgb_image):
                return {
                    "success": True,
                    "faces_found": 0,
                    "matches": [],
                    "error": None
                }

            # ─── Stage 2: Detect Faces ───────────────────────────
            face_locations = detect_faces(rgb_image)

            # No faces in this image — not an error, just no match
            if not face_locations:
                return {
                    "success": True,
                    "faces_found": 0,
                    "matches": [],
                    "error": None
                }

            # ─── Stage 3: Encode Faces ───────────────────────────
            encodings = encode_faces(
                rgb_image=rgb_image,
                face_locations=face_locations
            )

            if not encodings:
                return {
                    "success": True,
                    "faces_found": len(face_locations),
                    "matches": [],
                    "error": None
                }

            # ─── Stage 4: Match Each Face ────────────────────────
            matches = []

            # Track the best match in this image
            # (an image might have multiple faces, but we report
            # the image once with the best matching face)
            best_match = None
            best_confidence = -1.0

            for face_loc, encoding in zip(face_locations, encodings):

                # Skip invalid encodings
                if not is_valid_encoding(encoding):
                    continue

                # Compare this face against the reference
                is_match, confidence, distance = compare_single_face(
                    reference_encoding=reference_encoding,
                    candidate_encoding=encoding
                )

                if is_match and confidence > best_confidence:
                    best_confidence = confidence
                    best_match = MatchResult(
                        filename=filename,
                        confidence=confidence,
                        distance=distance,
                        face_location=face_location_to_dict(face_loc),
                        image_url=self._generate_result_url(
                            job_results_dir, filename
                        )
                    )

            # If we found a match, copy the image to results and record it
            if best_match is not None:
                self._copy_to_results(image_path, job_results_dir)
                matches.append(best_match)

            return {
                "success": True,
                "faces_found": len(face_locations),
                "matches": matches,
                "error": None
            }

        except FileNotFoundError as e:
            return {
                "success": False,
                "faces_found": 0,
                "matches": [],
                "error": f"File not found: {str(e)}"
            }

        except ValueError as e:
            return {
                "success": False,
                "faces_found": 0,
                "matches": [],
                "error": f"Image processing error: {str(e)}"
            }

        except Exception as e:
            # Catch ANY unexpected error — never let one image crash the job
            return {
                "success": False,
                "faces_found": 0,
                "matches": [],
                "error": f"Unexpected error: {str(e)}"
            }

    # ============================================
    # Section 3: Job Status & Results
    # ============================================

    def get_job_status(self, job_id: str) -> dict | None:
        """
        Returns the current status of a processing job.

        This is called by the frontend polling loop:
        Every 1-2 seconds, the frontend asks "how's my job doing?"

        The response includes progress information that the frontend
        uses to show a progress bar.

        Args:
            job_id: The unique job identifier

        Returns:
            Dictionary with job status, or None if job not found.
            {
                "job_id": "job_xxx",
                "status": "processing",
                "total_images": 50,
                "processed_images": 23,
                "matched_images": 5,
                "progress_percent": 46.0,
                "matches": [...],
                "created_at": "2025-01-15T10:30:00",
                "error_message": null
            }
        """

        if job_id not in self._jobs:
            return None

        job = self._jobs[job_id]

        # Calculate progress percentage
        if job.total_images > 0:
            progress = round(
                (job.processed_images / job.total_images) * 100,
                1
            )
        else:
            progress = 0.0

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "total_images": job.total_images,
            "processed_images": job.processed_images,
            "matched_images": len(job.matches),
            "progress_percent": progress,
            "matches": [
                match.model_dump() for match in job.matches
            ],
            "created_at": job.created_at,
            "error_message": job.error_message
        }

    def get_job_results(self, job_id: str) -> list[dict] | None:
        """
        Returns only the match results for a completed job.

        Convenience method when you just want the matches,
        not the full status.

        Args:
            job_id: The unique job identifier

        Returns:
            List of match result dictionaries, or None if job not found.
            Returns empty list if job exists but has no matches.
        """

        if job_id not in self._jobs:
            return None

        job = self._jobs[job_id]

        return [match.model_dump() for match in job.matches]

    def is_job_complete(self, job_id: str) -> bool:
        """
        Checks if a job has finished processing.

        A job is "complete" if its status is COMPLETED or FAILED.
        Both mean "no more processing will happen."

        Args:
            job_id: The unique job identifier

        Returns:
            True if the job is done (success or failure), False if still running.
            Also returns False if job doesn't exist.
        """

        if job_id not in self._jobs:
            return False

        return self._jobs[job_id].status in (
            JobStatus.COMPLETED,
            JobStatus.FAILED
        )

    # ============================================
    # Section 4: Job Management
    # ============================================

    def list_jobs(self) -> list[dict]:
        """
        Returns a summary of all jobs.

        Used for admin/debugging — see all jobs at a glance.

        Returns:
            List of job summary dictionaries, sorted by creation time
            (newest first).
        """

        jobs_list = []

        for job_id, job in self._jobs.items():
            jobs_list.append({
                "job_id": job.job_id,
                "status": job.status.value,
                "total_images": job.total_images,
                "matched_images": len(job.matches),
                "created_at": job.created_at
            })

        # Sort by creation time (newest first)
        jobs_list.sort(
            key=lambda j: j["created_at"],
            reverse=True
        )

        return jobs_list

    def delete_job(self, job_id: str) -> bool:
        """
        Deletes a job and its results from memory and disk.

        Used when the user is done viewing results and wants to
        free up resources.

        Args:
            job_id: The unique job identifier

        Returns:
            True if the job was deleted, False if not found
        """

        if job_id not in self._jobs:
            return False

        # Remove job results directory from disk
        job_results_dir = settings.RESULTS_DIR / f"job_{job_id}"
        if job_results_dir.exists():
            try:
                shutil.rmtree(job_results_dir)
            except OSError as e:
                print(f"Warning: Could not delete job results: {e}")

        # Remove from memory
        del self._jobs[job_id]

        return True

    def clear_all_jobs(self) -> dict:
        """
        Removes ALL jobs and their results.

        Nuclear cleanup — used for reset/restart scenarios.

        Returns:
            Dictionary with cleanup statistics
        """

        job_count = len(self._jobs)

        # Delete each job's results directory
        for job_id in list(self._jobs.keys()):
            self.delete_job(job_id)

        return {
            "jobs_cleared": job_count,
            "message": f"Cleared {job_count} jobs and their results"
        }

    def get_status(self) -> dict:
        """
        Returns overall status of the job service.

        Used for health checks and monitoring.

        Returns:
            Dictionary with service-level statistics
        """

        total_jobs = len(self._jobs)
        status_counts = {
            "pending": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0
        }

        total_matches = 0

        for job in self._jobs.values():
            status_counts[job.status.value] += 1
            total_matches += len(job.matches)

        return {
            "total_jobs": total_jobs,
            "status_counts": status_counts,
            "total_matches_found": total_matches,
            "results_dir": str(settings.RESULTS_DIR)
        }

    # ============================================
    # Section 5: Helper Methods
    # ============================================

    def _copy_to_results(
        self,
        source_path: Path,
        job_results_dir: Path
    ) -> Path | None:
        """
        Copies a matched image to the job's results directory.

        Why COPY instead of MOVE?
        The original file is in the uploads directory. If we moved it,
        other processes (or a re-run) couldn't access it.
        Copying preserves the original and creates a copy in results.

        Why copy at all?
        1. Results directory is served as static files by FastAPI
        2. Uploaded files may be cleaned up before user views results
        3. Results are organized per-job for easy management

        Args:
            source_path: Path to the original image in uploads
            job_results_dir: Path to this job's results directory

        Returns:
            Path to the copied file, or None if copy failed
        """

        try:
            source_path = Path(source_path)

            if not source_path.exists():
                return None

            # Destination: results/job_xxx/filename.jpg
            dest_path = job_results_dir / source_path.name

            # shutil.copy2 preserves metadata (timestamps, permissions)
            # shutil.copy only copies the file data
            shutil.copy2(str(source_path), str(dest_path))

            return dest_path

        except (OSError, IOError) as e:
            print(f"Warning: Could not copy {source_path} to results: {e}")
            return None

    def _generate_result_url(
        self,
        job_results_dir: Path,
        filename: str
    ) -> str:
        """
        Generates a URL path for a result image.

        The frontend uses this URL to display matched images.
        FastAPI serves the results directory as static files.

        Server path: storage/results/job_xxx/photo.jpg
        URL path:    /results/job_xxx/photo.jpg

        Args:
            job_results_dir: Path to the job's results directory
            filename: The image filename

        Returns:
            URL path string
        """

        # Get the job directory name (e.g., "job_20250115_103045_a1b2c3d4")
        job_dir_name = job_results_dir.name

        return f"/results/{job_dir_name}/{filename}"


# ============================================
# Singleton Instance
# ============================================
# Shared across all API routes.
# Maintains job state throughout the server lifetime.

job_service = JobService()