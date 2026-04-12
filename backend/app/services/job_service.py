"""
FaceVaultAI — Stable Job Service
Uses background threading for non-blocking processing.
"""

import uuid
import shutil
import threading
import traceback
import zipfile
import numpy as np
from pathlib import Path
from datetime import datetime

from app.config import settings
from app.models.schemas import JobStatus, JobData, MatchResult
from app.services.face_service import face_service
from app.services.upload_service import upload_service
from app.processing.preprocessor import preprocess_image
from app.processing.detector import detect_faces, face_location_to_dict
from app.processing.encoder import encode_faces, is_valid_encoding
from app.processing.matcher import compare_single_face
from app.utils.file_utils import get_job_directory
from fastapi.responses import FileResponse


class JobService:

    def __init__(self):
        self._jobs: dict[str, JobData] = {}

    def _generate_job_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_uuid = uuid.uuid4().hex[:8]
        return f"job_{timestamp}_{short_uuid}"

    async def create_and_run_job(self, encoding_id: str):

        if not face_service.has_encoding(encoding_id):
            return {
                "success": False,
                "job_id": "",
                "message": "Encoding not found. Capture face first."
            }

        reference_encoding = face_service.get_encoding(encoding_id)
        image_paths = upload_service.get_saved_file_paths()

        if not image_paths:
            return {
                "success": False,
                "job_id": "",
                "message": "No uploaded images found."
            }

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
        self._jobs[job_id] = job_data

        # ✅ START BACKGROUND THREAD
        # This ensures API returns immediately while processing runs
        thread = threading.Thread(
            target=self._process_job_thread,
            args=(job_id, reference_encoding, image_paths),
            daemon=True
        )
        thread.start()

        return {
            "success": True,
            "job_id": job_id,
            "message": "Processing started in background."
        }

    # ====================================================
    # BACKGROUND THREAD LOGIC
    # ====================================================

    def _process_job_thread(self, job_id, reference_encoding, image_paths):
        """
        Runs in a separate thread. Doesn't block API.
        """
        job = self._jobs[job_id]
        job.status = JobStatus.PROCESSING
        job_results_dir = get_job_directory(job_id)

        try:
            for index, image_path in enumerate(image_paths):
                try:
                    result = self._process_single_image(
                        image_path,
                        reference_encoding,
                        job_results_dir
                    )

                    if result["success"]:
                        for match in result["matches"]:
                            job.matches.append(match)

                except Exception as img_err:
                    print(f"Error processing {image_path}: {img_err}")

                # Update progress
                job.processed_images = index + 1

            # Processing finished
            job.matches.sort(key=lambda m: m.confidence, reverse=True)
            job.status = JobStatus.COMPLETED

        except Exception as e:
            # Job crashed
            job.status = JobStatus.FAILED
            job.error_message = str(e)
            print(f"JOB FAILED [{job_id}]: {traceback.format_exc()}")

    # ====================================================
    # SINGLE IMAGE LOGIC
    # ====================================================

    def _process_single_image(self, image_path, reference_encoding, job_results_dir):
        try:
            path_obj = Path(image_path)
            filename = path_obj.name

            # Preprocess (skip denoise for speed)
            rgb_image = preprocess_image(path_obj, apply_denoise=False)

            face_locations = detect_faces(rgb_image)
            if not face_locations:
                return {"success": True, "matches": []}

            encodings = encode_faces(rgb_image, face_locations)

            best_match = None
            best_confidence = -1

            for face_loc, encoding in zip(face_locations, encodings):
                if not is_valid_encoding(encoding):
                    continue

                is_match, confidence, distance = compare_single_face(
                    reference_encoding, encoding
                )

                if is_match and confidence > best_confidence:
                    best_confidence = confidence
                    best_match = MatchResult(
                        filename=filename,
                        confidence=confidence,
                        distance=distance,
                        face_location=face_location_to_dict(face_loc),
                        image_url=self._generate_result_url(job_results_dir, filename)
                    )

            if best_match:
                self._copy_to_results(path_obj, job_results_dir)
                return {"success": True, "matches": [best_match]}

            return {"success": True, "matches": []}

        except Exception as e:
            # Log error but don't stop job
            print(f"Image error: {e}")
            return {"success": False, "matches": []}

    # ====================================================
    # HELPERS
    # ====================================================

    def _copy_to_results(self, source_path: Path, job_results_dir: Path):
        try:
            dest_path = job_results_dir / source_path.name
            shutil.copy2(str(source_path), str(dest_path))
        except Exception:
            pass

    def _generate_result_url(self, job_results_dir: Path, filename: str):
        job_dir_name = job_results_dir.name
        return f"/results/{job_dir_name}/{filename}"
    

    def create_zip_of_matches(self, job_id: str) -> str | None:
        """
        Creates a ZIP file containing all matched images for a job.
        Returns the path to the ZIP file.
        """
        if job_id not in self._jobs:
            return None

        job = self._jobs[job_id]
        if not job.matches:
            return None

        # Define zip path: storage/results/job_xxx/matches.zip
        job_dir = get_job_directory(job_id)
        zip_path = job_dir / "matches.zip"

        # Create ZIP
        import zipfile
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for match in job.matches:
                # match.image_url looks like: /results/job_xxx/photo.jpg
                # We need the actual filename: photo.jpg
                filename = Path(match.image_url).name
                file_path = job_dir / filename
                
                if file_path.exists():
                    zipf.write(file_path, arcname=filename)

        return str(zip_path)

    # ====================================================
    # STATUS APIS
    # ====================================================

    def get_job_status(self, job_id: str):
        if job_id not in self._jobs:
            return None

        job = self._jobs[job_id]

        progress = 0.0
        if job.total_images > 0:
            progress = round((job.processed_images / job.total_images) * 100, 1)

        return {
            "job_id": job.job_id,
            "status": job.status.value,
            "total_images": job.total_images,
            "processed_images": job.processed_images,
            "matched_images": len(job.matches),
            "progress_percent": progress,
            "matches": [m.model_dump() for m in job.matches],
            "created_at": job.created_at,
            "error_message": job.error_message
        }

    def get_job_results(self, job_id: str):
        if job_id not in self._jobs:
            return None
        return [m.model_dump() for m in self._jobs[job_id].matches]

    def is_job_complete(self, job_id: str):
        if job_id not in self._jobs:
            return False
        return self._jobs[job_id].status in (JobStatus.COMPLETED, JobStatus.FAILED)

    def delete_job(self, job_id: str):
        if job_id not in self._jobs:
            return False
        try:
            job_results_dir = settings.RESULTS_DIR / f"job_{job_id}"
            if job_results_dir.exists():
                shutil.rmtree(job_results_dir)
        except:
            pass
        del self._jobs[job_id]
        return True

    def clear_all_jobs(self):
        count = len(self._jobs)
        for job_id in list(self._jobs.keys()):
            self.delete_job(job_id)
        return {"jobs_cleared": count}

    def list_jobs(self):
        return []  # Simplified for now

    def get_status(self):
        return {
            "total_jobs": len(self._jobs),
            "total_matches_found": sum(len(j.matches) for j in self._jobs.values())
        }


job_service = JobService()