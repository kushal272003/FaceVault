"""
FaceVaultAI — Application Configuration Module

This module reads environment variables from the .env file,
validates them, converts types, resolves paths, and exposes
a single 'settings' object for the entire application.

Usage:
    from app.config import settings
    print(settings.FACE_MATCH_THRESHOLD)  # 0.6
"""

import os
from pathlib import Path
from dotenv import load_dotenv


# ============================================
# Step 1: Determine the base directory
# ============================================

# Path(__file__) gives us the path to THIS file: .../backend/app/config.py
# .resolve() converts it to an absolute path (no relative parts)
# .parent gives us the parent folder: .../backend/app/
# .parent again gives us: .../backend/
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# ============================================
# Step 2: Load the .env file
# ============================================

# Construct the full path to the .env file
# BASE_DIR / ".env" → .../backend/.env
ENV_PATH: Path = BASE_DIR / ".env"

# load_dotenv reads the .env file and injects all KEY=VALUE pairs
# into the process's environment variables (os.environ)
# override=True means: if a variable already exists in the system
# environment, the .env value will OVERWRITE it
load_dotenv(dotenv_path=ENV_PATH, override=True)


# ============================================
# Step 3: Helper function to read env vars
# ============================================

def get_env(
    key: str,
    default: str = None,
    required: bool = False
) -> str:
    """
    Reads an environment variable by key.

    Args:
        key: The name of the environment variable (e.g., "APP_NAME")
        default: Value to return if the variable is not found
        required: If True and the variable is missing, raise an error

    Returns:
        The value of the environment variable as a string

    Raises:
        ValueError: If required=True and the variable is not set
    """
    value = os.getenv(key, default)

    if required and value is None:
        raise ValueError(
            f"Environment variable '{key}' is required but not set. "
            f"Please add it to your .env file at: {ENV_PATH}"
        )

    return value


def get_env_bool(key: str, default: bool = False) -> bool:
    """
    Reads an environment variable and converts it to a boolean.

    The .env file stores everything as strings. "True" is a string,
    not a Python boolean. This function handles the conversion.

    Truthy values: "true", "True", "TRUE", "1", "yes", "Yes"
    Falsy values: everything else

    Args:
        key: The name of the environment variable
        default: Default boolean value if not found

    Returns:
        Boolean value
    """
    value = os.getenv(key)

    if value is None:
        return default

    return value.strip().lower() in ("true", "1", "yes")


def get_env_int(key: str, default: int = 0) -> int:
    """
    Reads an environment variable and converts it to an integer.

    Args:
        key: The name of the environment variable
        default: Default integer value if not found

    Returns:
        Integer value

    Raises:
        ValueError: If the value cannot be converted to int
    """
    value = os.getenv(key)

    if value is None:
        return default

    try:
        return int(value.strip())
    except ValueError:
        raise ValueError(
            f"Environment variable '{key}' must be an integer, "
            f"but got: '{value}'"
        )


def get_env_float(key: str, default: float = 0.0) -> float:
    """
    Reads an environment variable and converts it to a float.

    Args:
        key: The name of the environment variable
        default: Default float value if not found

    Returns:
        Float value

    Raises:
        ValueError: If the value cannot be converted to float
    """
    value = os.getenv(key)

    if value is None:
        return default

    try:
        return float(value.strip())
    except ValueError:
        raise ValueError(
            f"Environment variable '{key}' must be a float, "
            f"but got: '{value}'"
        )


def get_env_list(key: str, default: str = "") -> list[str]:
    """
    Reads an environment variable and converts it to a list of strings.

    In .env, lists are stored as comma-separated values:
    ALLOWED_EXTENSIONS=.jpg,.jpeg,.png

    This function splits by comma and strips whitespace from each item.

    Args:
        key: The name of the environment variable
        default: Default comma-separated string if not found

    Returns:
        List of stripped strings
    """
    value = os.getenv(key, default)

    if not value:
        return []

    return [item.strip() for item in value.split(",")]


# ============================================
# Step 4: The Settings class
# ============================================

class Settings:
    """
    Central configuration class for the entire FaceVaultAI application.

    All configuration values are read from environment variables,
    validated, type-converted, and stored as instance attributes.

    This class is instantiated ONCE at module load time, and the
    single instance 'settings' is imported throughout the application.

    Usage:
        from app.config import settings
        print(settings.APP_NAME)              # "FaceVaultAI"
        print(settings.FACE_MATCH_THRESHOLD)  # 0.6
        print(settings.UPLOAD_DIR)            # Path object (absolute)
    """

    def __init__(self) -> None:
        """
        Initialize all configuration values.

        This runs ONCE when the module is first imported.
        Every value is read, validated, and converted here.
        """

        # --- Server Settings ---
        self.APP_NAME: str = get_env("APP_NAME", "FaceVaultAI")
        self.APP_VERSION: str = get_env("APP_VERSION", "1.0.0")
        self.DEBUG: bool = get_env_bool("DEBUG", default=False)
        self.HOST: str = get_env("HOST", "0.0.0.0")
        self.PORT: int = get_env_int("PORT", default=8000)

        # --- Storage Paths (converted to absolute Path objects) ---
        self.UPLOAD_DIR: Path = BASE_DIR / get_env("UPLOAD_DIR", "storage/uploads")
        self.REFERENCE_DIR: Path = BASE_DIR / get_env("REFERENCE_DIR", "storage/reference")
        self.RESULTS_DIR: Path = BASE_DIR / get_env("RESULTS_DIR", "storage/results")

        # --- Face Recognition Settings ---
        self.FACE_MATCH_THRESHOLD: float = get_env_float(
            "FACE_MATCH_THRESHOLD", default=0.6
        )
        self.FACE_DETECTION_MODEL: str = get_env(
            "FACE_DETECTION_MODEL", "hog"
        )
        self.ENCODING_NUM_JITTERS: int = get_env_int(
            "ENCODING_NUM_JITTERS", default=1
        )

        # --- Image Processing Settings ---
        self.MAX_IMAGE_WIDTH: int = get_env_int("MAX_IMAGE_WIDTH", default=1920)
        self.MAX_IMAGE_HEIGHT: int = get_env_int("MAX_IMAGE_HEIGHT", default=1080)
        self.JPEG_QUALITY: int = get_env_int("JPEG_QUALITY", default=85)

        # --- Upload Constraints ---
        self.MAX_FILE_SIZE_MB: int = get_env_int("MAX_FILE_SIZE_MB", default=10)
        self.MAX_FILE_SIZE_BYTES: int = self.MAX_FILE_SIZE_MB * 1024 * 1024
        self.ALLOWED_EXTENSIONS: list[str] = get_env_list(
            "ALLOWED_EXTENSIONS", ".jpg,.jpeg,.png,.bmp,.webp"
        )

        # --- CORS ---
        self.CORS_ORIGINS: list[str] = get_env_list(
            "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
        )

        # --- Create storage directories if they don't exist ---
        self._create_directories()

        # --- Validate settings ---
        self._validate()

    def _create_directories(self) -> None:
        """
        Ensures all storage directories exist.

        If they don't exist, create them. This prevents FileNotFoundError
        when the app tries to save files later.

        parents=True: Create parent directories too if needed
        exist_ok=True: Don't throw error if directory already exists
        """
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        self.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def _validate(self) -> None:
        """
        Validates that all settings have sensible values.

        This catches configuration errors at STARTUP, not at runtime.
        It's much better to fail immediately with a clear error message
        than to crash 30 minutes later when a user uploads an image.
        """

        # Threshold must be between 0 and 1
        if not (0.0 < self.FACE_MATCH_THRESHOLD < 1.5):
            raise ValueError(
                f"FACE_MATCH_THRESHOLD must be between 0.0 and 1.5, "
                f"got: {self.FACE_MATCH_THRESHOLD}"
            )

        # Detection model must be 'hog' or 'cnn'
        if self.FACE_DETECTION_MODEL not in ("hog", "cnn"):
            raise ValueError(
                f"FACE_DETECTION_MODEL must be 'hog' or 'cnn', "
                f"got: '{self.FACE_DETECTION_MODEL}'"
            )

        # Jitters must be positive
        if self.ENCODING_NUM_JITTERS < 1:
            raise ValueError(
                f"ENCODING_NUM_JITTERS must be >= 1, "
                f"got: {self.ENCODING_NUM_JITTERS}"
            )

        # Image dimensions must be positive
        if self.MAX_IMAGE_WIDTH < 100 or self.MAX_IMAGE_HEIGHT < 100:
            raise ValueError(
                f"Image dimensions must be >= 100, "
                f"got: {self.MAX_IMAGE_WIDTH}x{self.MAX_IMAGE_HEIGHT}"
            )

        # JPEG quality must be 1-100
        if not (1 <= self.JPEG_QUALITY <= 100):
            raise ValueError(
                f"JPEG_QUALITY must be between 1 and 100, "
                f"got: {self.JPEG_QUALITY}"
            )

        # File size must be positive
        if self.MAX_FILE_SIZE_MB < 1:
            raise ValueError(
                f"MAX_FILE_SIZE_MB must be >= 1, "
                f"got: {self.MAX_FILE_SIZE_MB}"
            )

        # Must have at least one allowed extension
        if not self.ALLOWED_EXTENSIONS:
            raise ValueError(
                "ALLOWED_EXTENSIONS cannot be empty. "
                "Provide at least one file extension."
            )

    def __repr__(self) -> str:
        """
        Returns a readable string representation of settings.
        Useful for debugging: print(settings) shows all values.
        """
        return (
            f"Settings(\n"
            f"  APP_NAME={self.APP_NAME}\n"
            f"  DEBUG={self.DEBUG}\n"
            f"  UPLOAD_DIR={self.UPLOAD_DIR}\n"
            f"  FACE_MATCH_THRESHOLD={self.FACE_MATCH_THRESHOLD}\n"
            f"  FACE_DETECTION_MODEL={self.FACE_DETECTION_MODEL}\n"
            f"  MAX_IMAGE_WIDTH={self.MAX_IMAGE_WIDTH}x{self.MAX_IMAGE_HEIGHT}\n"
            f"  MAX_FILE_SIZE_MB={self.MAX_FILE_SIZE_MB}\n"
            f"  ALLOWED_EXTENSIONS={self.ALLOWED_EXTENSIONS}\n"
            f")"
        )


# ============================================
# Step 5: Create the singleton instance
# ============================================

# This line runs when ANY file does: from app.config import settings
# The Settings() constructor is called ONCE, reads .env, validates,
# and creates directories. After that, 'settings' is a ready-to-use object.
settings = Settings()