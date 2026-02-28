"""
Test script for job_service module.
Run: python test_job_service.py

Tests job creation, status tracking, error handling,
and the complete pipeline with synthetic data.
"""

import asyncio
import cv2
import numpy as np
from pathlib import Path
from app.services.job_service import job_service, JobService
from app.services.face_service import face_service, FaceService
from app.services.upload_service import upload_service, UploadService
from app.config import settings
from app.models.schemas import JobStatus

print("=" * 50)
print("Testing job_service.py")
print("=" * 50)


def create_test_image_bytes(width=200, height=200, color=(100, 150, 200)):
    """Helper: creates a valid JPEG image as bytes."""
    image = np.full((height, width, 3), color, dtype=np.uint8)
    _, buffer = cv2.imencode(".jpg", image)
    return buffer.tobytes()


async def run_tests():

    # Create fresh service instances for testing
    js = JobService()
    fs = FaceService()

    # Test 1: Job with missing encoding
    print("\n--- Test 1: Missing encoding ---")
    result = await js.create_and_run_job("nonexistent_encoding")
    print(f"Result: {result['message']}")
    assert result["success"] == False
    assert "not found" in result["message"].lower()
    print("PASSED: Missing encoding handled")

    # Test 2: Job with no uploaded files
    print("\n--- Test 2: No uploaded files ---")
    # First, create a fake encoding in the face service
    fake_encoding = np.random.randn(128).astype(np.float64)
    fake_encoding_id = "enc_test_job_001"
    fs._encodings_cache[fake_encoding_id] = fake_encoding

    # Temporarily replace the module-level face_service
    import app.services.job_service as js_module
    original_fs = js_module.face_service
    js_module.face_service = fs

    # Clear uploads to ensure no files exist
    upload_service.clear_uploads()

    result = await js.create_and_run_job(fake_encoding_id)
    print(f"Result: {result['message']}")
    assert result["success"] == False
    assert "no uploaded images" in result["message"].lower()
    print("PASSED: No uploads handled")

    # Test 3: Full pipeline with images (no real faces)
    print("\n--- Test 3: Full pipeline (no real faces in images) ---")

    # Upload some test images (they won't have real faces)
    test_files = [
        ("test1.jpg", create_test_image_bytes(300, 300, (200, 100, 100))),
        ("test2.jpg", create_test_image_bytes(400, 400, (100, 200, 100))),
        ("test3.jpg", create_test_image_bytes(250, 250, (100, 100, 200))),
    ]
    upload_result = await upload_service.process_uploads(test_files)
    print(f"Uploaded: {upload_result['accepted_files']} files")
    assert upload_result["accepted_files"] == 3

    # Run the job
    result = await js.create_and_run_job(fake_encoding_id)
    print(f"Result: {result['message']}")
    print(f"Job ID: {result['job_id']}")

    # The job should complete but with 0 matches
    # (our test images have no faces)
    assert result["success"] == True
    assert result["job_id"] != ""
    print("PASSED: Pipeline completed (0 matches expected — no faces in test images)")

    # Test 4: Job status
    print("\n--- Test 4: Job status ---")
    job_id = result["job_id"]
    status = js.get_job_status(job_id)
    print(f"Status: {status['status']}")
    print(f"Progress: {status['progress_percent']}%")
    print(f"Total images: {status['total_images']}")
    print(f"Processed: {status['processed_images']}")
    print(f"Matches: {status['matched_images']}")
    assert status["status"] == "completed"
    assert status["progress_percent"] == 100.0
    assert status["processed_images"] == 3
    assert status["total_images"] == 3
    print("PASSED: Job status correct")

    # Test 5: Job results
    print("\n--- Test 5: Job results ---")
    results = js.get_job_results(job_id)
    print(f"Results count: {len(results)}")
    assert isinstance(results, list)
    print("PASSED: Job results retrievable")

    # Test 6: Job completion check
    print("\n--- Test 6: Job completion ---")
    assert js.is_job_complete(job_id) == True
    assert js.is_job_complete("nonexistent") == False
    print("PASSED: Completion check works")

    # Test 7: List all jobs
    print("\n--- Test 7: List jobs ---")
    all_jobs = js.list_jobs()
    print(f"Total jobs: {len(all_jobs)}")
    assert len(all_jobs) >= 1
    assert all_jobs[0]["job_id"] == job_id
    print("PASSED: Job listing works")

    # Test 8: Unknown job status
    print("\n--- Test 8: Unknown job status ---")
    unknown = js.get_job_status("nonexistent_job")
    assert unknown is None
    print("PASSED: Unknown job returns None")

    # Test 9: Unknown job results
    print("\n--- Test 9: Unknown job results ---")
    unknown_results = js.get_job_results("nonexistent_job")
    assert unknown_results is None
    print("PASSED: Unknown results returns None")

    # Test 10: Service status
    print("\n--- Test 10: Service status ---")
    service_status = js.get_status()
    print(f"Service status: {service_status}")
    assert service_status["total_jobs"] >= 1
    assert "completed" in service_status["status_counts"]
    print("PASSED: Service status works")

    # Test 11: Delete job
    print("\n--- Test 11: Delete job ---")
    deleted = js.delete_job(job_id)
    assert deleted == True
    assert js.get_job_status(job_id) is None
    print("PASSED: Job deleted successfully")

    deleted_again = js.delete_job(job_id)
    assert deleted_again == False
    print("PASSED: Double delete returns False")

    # Test 12: Clear all jobs
    print("\n--- Test 12: Clear all jobs ---")
    # Create a couple more jobs first
    await upload_service.process_uploads([
        ("img.jpg", create_test_image_bytes())
    ])
    await js.create_and_run_job(fake_encoding_id)
    await upload_service.process_uploads([
        ("img2.jpg", create_test_image_bytes())
    ])
    await js.create_and_run_job(fake_encoding_id)

    clear_result = js.clear_all_jobs()
    print(f"Clear result: {clear_result}")
    assert clear_result["jobs_cleared"] >= 2
    assert len(js._jobs) == 0
    print("PASSED: All jobs cleared")

    # Restore original face service
    js_module.face_service = original_fs

    # Cleanup
    upload_service.clear_uploads()

    print()
    print("=" * 50)
    print("All job_service tests passed!")
    print("=" * 50)


# Run the async tests
asyncio.run(run_tests())