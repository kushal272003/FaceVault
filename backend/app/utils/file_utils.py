"""
FaceVaultAI — File Utility Functions

Centralized helper functions for all file operations:
- Unique filename generation
- Extension validation
- File size checking
- Directory cleanup
- Safe path resolution
- Image file listing

These utilities are used across routes, services, and processing modules.

Usage:
    from app.utils.file_utils import generate_unique_filename, validate_extension
"""

import os
import uuid
import shutil
from pathlib import Path
from datetime import datetime

from app.config import settings


# ============================================
# Section 1: Filename Generation
# ============================================

def generate_unique_filename(original_filename: str) -> str:
    """
    Generates a unique filename while preserving the original extension.

    Why unique names?
    Imagine two users upload "photo.jpg" at the same time. Without unique
    names, the second upload overwrites the first. Unique names prevent
    collisions entirely.

    Format: {timestamp}_{uuid}_{sanitized_original}.{ext}
    Example: "20250115_103045_a1b2c3d4_my_photo.jpg"

    Args:
        original_filename: The name of the uploaded file (e.g., "my photo.jpg")

    Returns:
        A unique filename string that is filesystem-safe

    Example:
        >>> generate_unique_filename("My Vacation Photo!.jpg")
        "20250115_103045_a1b2c3d4_my_vacation_photo.jpg"
    """

    # Step 1: Extract the file extension
    # "photo.jpg" → ("photo", ".jpg")
    # "my.file.name.png" → ("my.file.name", ".png")
    # rsplit splits from the RIGHT side, maxsplit=1 means only one split
    # This handles filenames with multiple dots correctly
    if "." in original_filename:
        name_part, extension = original_filename.rsplit(".", 1)
        extension = f".{extension.lower()}"
    else:
        name_part = original_filename
        extension = ""

    # Step 2: Sanitize the original name
    # Remove characters that could break file systems or cause security issues
    # Only keep: letters, numbers, underscores, hyphens
    sanitized = sanitize_filename(name_part)

    # Step 3: Truncate if too long
    # Some file systems have 255 character limits for filenames
    # We keep it short to leave room for our prefix
    if len(sanitized) > 50:
        sanitized = sanitized[:50]

    # Step 4: Generate timestamp prefix
    # This makes files sortable by creation time
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Step 5: Generate short UUID for uniqueness
    # uuid4() generates a random UUID
    # .hex gives just the hex characters (no dashes)
    # [:8] takes first 8 characters — enough for uniqueness in our context
    short_uuid = uuid.uuid4().hex[:8]

    # Step 6: Combine all parts
    unique_name = f"{timestamp}_{short_uuid}_{sanitized}{extension}"

    return unique_name


def sanitize_filename(filename: str) -> str:
    """
    Removes dangerous characters from a filename.

    Why sanitize?
    A user could upload a file named:
    - "../../etc/passwd"   → Directory traversal attack
    - "file<script>.jpg"   → XSS injection via filename
    - "photo; rm -rf /"    → Command injection attempt
    - "file\x00.jpg"       → Null byte injection

    We strip EVERYTHING except safe characters.

    Args:
        filename: Raw filename from the user

    Returns:
        Sanitized filename with only safe characters

    Example:
        >>> sanitize_filename("My Photo (2024)!.jpg")
        "my_photo_2024_jpg"
    """

    # Step 1: Convert to lowercase for consistency
    cleaned = filename.lower()

    # Step 2: Replace common separators with underscores
    # Spaces, hyphens, dots become underscores for uniformity
    for char in [" ", "-", ".", "(", ")", "[", "]"]:
        cleaned = cleaned.replace(char, "_")

    # Step 3: Remove ALL characters that aren't alphanumeric or underscore
    # This is the nuclear option — only a-z, 0-9, and _ survive
    cleaned = "".join(
        char for char in cleaned
        if char.isalnum() or char == "_"
    )

    # Step 4: Collapse multiple consecutive underscores into one
    # "my___photo" → "my_photo"
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")

    # Step 5: Strip leading/trailing underscores
    # "_photo_" → "photo"
    cleaned = cleaned.strip("_")

    # Step 6: If nothing remains after sanitization, use a fallback
    if not cleaned:
        cleaned = "unnamed_file"

    return cleaned


# ============================================
# Section 2: Validation Functions
# ============================================

def validate_extension(filename: str) -> bool:
    """
    Checks if a file has an allowed image extension.

    Why validate extensions?
    Without this, a user could upload:
    - malware.exe renamed to malware.exe (if no check)
    - script.php (could execute on some servers)
    - bomb.zip (zip bomb that expands to terabytes)

    We WHITELIST allowed extensions rather than blacklisting bad ones.
    Whitelisting is always safer — you only allow what you explicitly trust.

    Args:
        filename: The filename to check (e.g., "photo.jpg")

    Returns:
        True if extension is allowed, False otherwise

    Example:
        >>> validate_extension("photo.jpg")
        True
        >>> validate_extension("malware.exe")
        False
    """

    # Handle case where filename has no extension
    if "." not in filename:
        return False

    # Extract extension (case-insensitive)
    # "photo.JPG" → ".jpg"
    extension = "." + filename.rsplit(".", 1)[1].lower()

    # Check against our whitelist from config
    return extension in settings.ALLOWED_EXTENSIONS


def validate_file_size(file_size_bytes: int) -> bool:
    """
    Checks if a file's size is within the allowed limit.

    Why check file size?
    - A 500MB image could exhaust server RAM during processing
    - A malicious user could send huge files to perform a DoS attack
    - OpenCV/face_recognition will be extremely slow on massive images

    Args:
        file_size_bytes: Size of the file in bytes

    Returns:
        True if within limit, False if too large

    Example:
        >>> validate_file_size(5_000_000)    # 5 MB
        True
        >>> validate_file_size(50_000_000)   # 50 MB
        False  (if MAX_FILE_SIZE_MB is 10)
    """

    return 0 < file_size_bytes <= settings.MAX_FILE_SIZE_BYTES


def get_file_size_mb(file_size_bytes: int) -> float:
    """
    Converts bytes to megabytes, rounded to 2 decimal places.

    Used for human-readable error messages like:
    "File size 15.24 MB exceeds limit of 10 MB"

    Args:
        file_size_bytes: Size in bytes

    Returns:
        Size in megabytes (float, 2 decimal places)

    Example:
        >>> get_file_size_mb(5_242_880)
        5.0
    """

    return round(file_size_bytes / (1024 * 1024), 2)


# ============================================
# Section 3: Path Operations
# ============================================

def get_safe_path(base_dir: Path, filename: str) -> Path:
    """
    Constructs a safe file path, preventing directory traversal attacks.

    What is a directory traversal attack?
    A user uploads a file named "../../etc/passwd". If we naively join:
    Path("/uploads") / "../../etc/passwd" → Path("/etc/passwd")
    The attacker just read your system's password file!

    Our defense:
    1. Sanitize the filename (removes ../ and other tricks)
    2. Resolve both paths to absolute
    3. Verify the final path is STILL inside the base directory

    Args:
        base_dir: The directory where the file should end up
        filename: The (potentially malicious) filename

    Returns:
        A safe, absolute Path object

    Raises:
        ValueError: If the resolved path escapes the base directory
    """

    # Step 1: Sanitize the filename first
    # This removes "../" and other path traversal characters
    safe_name = sanitize_filename(
        filename.rsplit(".", 1)[0] if "." in filename else filename
    )

    # Preserve original extension (already validated separately)
    if "." in filename:
        extension = "." + filename.rsplit(".", 1)[1].lower()
    else:
        extension = ""

    safe_filename = safe_name + extension

    # Step 2: Construct the full path
    full_path = (base_dir / safe_filename).resolve()

    # Step 3: Security check — is the path still under base_dir?
    # .resolve() converts to absolute path, resolving any symlinks or ".."
    base_resolved = base_dir.resolve()

    # Check that the full path STARTS WITH the base directory
    # This catches any traversal that escaped sanitization
    if not str(full_path).startswith(str(base_resolved)):
        raise ValueError(
            f"Security violation: Path '{full_path}' escapes "
            f"base directory '{base_resolved}'"
        )

    return full_path


def get_job_directory(job_id: str) -> Path:
    """
    Creates and returns a directory for a specific job's results.

    Each job gets its own folder inside the results directory.
    This keeps results organized and makes cleanup easy.

    Structure:
    storage/results/
    ├── job_abc123/      ← Job 1's matches
    │   ├── photo1.jpg
    │   └── photo5.jpg
    ├── job_xyz789/      ← Job 2's matches
    │   └── photo3.jpg

    Args:
        job_id: The unique job identifier

    Returns:
        Path to the job's results directory (created if not exists)
    """

    # Sanitize the job_id too — never trust input
    safe_job_id = sanitize_filename(job_id)

    job_dir = settings.RESULTS_DIR / f"job_{safe_job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)

    return job_dir


# ============================================
# Section 4: File Listing
# ============================================

def list_image_files(directory: Path) -> list[Path]:
    """
    Returns a sorted list of all valid image files in a directory.

    Only includes files with allowed extensions (from config).
    Ignores subdirectories, hidden files, and non-image files.

    Args:
        directory: Path to the directory to scan

    Returns:
        Sorted list of Path objects for valid image files

    Example:
        >>> list_image_files(Path("storage/uploads"))
        [Path("a.jpg"), Path("b.png"), Path("c.jpeg")]
    """

    # Check that the directory exists
    if not directory.exists():
        return []

    if not directory.is_dir():
        return []

    image_files = []

    # Iterate over all items in the directory
    # .iterdir() yields Path objects for each item
    for file_path in directory.iterdir():

        # Skip directories (we only want files)
        if not file_path.is_file():
            continue

        # Skip hidden files (start with a dot, like .DS_Store on Mac)
        if file_path.name.startswith("."):
            continue

        # Check if the extension is in our allowed list
        if validate_extension(file_path.name):
            image_files.append(file_path)

    # Sort alphabetically for consistent ordering
    image_files.sort(key=lambda p: p.name.lower())

    return image_files


# ============================================
# Section 5: Cleanup Functions
# ============================================

def cleanup_directory(directory: Path) -> int:
    """
    Removes ALL files inside a directory (but keeps the directory itself).

    Used to clean up after processing is complete or when the user
    starts a new session. We don't delete the directory because
    other code expects it to exist.

    Args:
        directory: Path to the directory to clean

    Returns:
        Number of files deleted

    Example:
        >>> cleanup_directory(Path("storage/uploads"))
        23  # deleted 23 files
    """

    if not directory.exists():
        return 0

    deleted_count = 0

    for item in directory.iterdir():
        try:
            if item.is_file():
                # .unlink() deletes a file
                item.unlink()
                deleted_count += 1
            elif item.is_dir():
                # shutil.rmtree() deletes a directory and ALL its contents
                # This handles job result subdirectories
                shutil.rmtree(item)
                deleted_count += 1
        except OSError as e:
            # Log the error but continue cleaning other files
            # Don't let one stuck file prevent cleanup of others
            print(f"Warning: Could not delete {item}: {e}")

    return deleted_count


def cleanup_file(file_path: Path) -> bool:
    """
    Safely deletes a single file.

    Returns True if deleted, False if file doesn't exist or deletion failed.
    Never raises an exception — cleanup should not crash the application.

    Args:
        file_path: Path to the file to delete

    Returns:
        True if file was successfully deleted, False otherwise
    """

    try:
        if file_path.exists() and file_path.is_file():
            file_path.unlink()
            return True
        return False
    except OSError as e:
        print(f"Warning: Could not delete {file_path}: {e}")
        return False


def cleanup_old_jobs(max_age_hours: int = 24) -> int:
    """
    Removes job result directories older than the specified age.

    In a real production system, you'd want to periodically clean
    up old results to prevent disk space exhaustion.

    How it works:
    1. Scans all directories in the results folder
    2. Checks the modification time of each directory
    3. Deletes directories older than max_age_hours

    Args:
        max_age_hours: Maximum age in hours before cleanup

    Returns:
        Number of job directories cleaned up
    """

    results_dir = settings.RESULTS_DIR

    if not results_dir.exists():
        return 0

    cleaned = 0
    now = datetime.now().timestamp()
    max_age_seconds = max_age_hours * 3600  # Convert hours to seconds

    for item in results_dir.iterdir():
        if item.is_dir():
            # Get the last modification time of the directory
            # .stat().st_mtime returns Unix timestamp (seconds since 1970)
            mod_time = item.stat().st_mtime

            # Calculate age in seconds
            age_seconds = now - mod_time

            if age_seconds > max_age_seconds:
                try:
                    shutil.rmtree(item)
                    cleaned += 1
                except OSError as e:
                    print(f"Warning: Could not cleanup {item}: {e}")

    return cleaned


# ============================================
# Section 6: File Information
# ============================================

def get_file_info(file_path: Path) -> dict:
    """
    Returns a dictionary with useful information about a file.

    Used for logging and debugging — quickly see file properties
    without opening the file.

    Args:
        file_path: Path to the file

    Returns:
        Dictionary with file metadata

    Example:
        >>> get_file_info(Path("photo.jpg"))
        {
            "name": "photo.jpg",
            "extension": ".jpg",
            "size_bytes": 1048576,
            "size_mb": 1.0,
            "exists": True,
            "is_valid_image": True
        }
    """

    exists = file_path.exists()

    return {
        "name": file_path.name,
        "extension": file_path.suffix.lower(),
        "size_bytes": file_path.stat().st_size if exists else 0,
        "size_mb": get_file_size_mb(
            file_path.stat().st_size
        ) if exists else 0.0,
        "exists": exists,
        "is_valid_image": validate_extension(file_path.name)
    }