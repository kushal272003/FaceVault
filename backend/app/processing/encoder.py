"""
FaceVaultAI — Face Encoding Module

This module is the THIRD stage of the face recognition pipeline.
It takes face locations from the detector and generates 128-dimensional
encoding vectors — the unique "fingerprint" of each face.

How it works:
1. Receives an RGB image and face locations
2. Extracts each face region
3. Passes each face through a pre-trained ResNet model (via dlib)
4. Returns 128-d encoding vectors for each face

The encoding is what makes RECOGNITION possible:
- Detection says WHERE faces are
- Encoding says WHAT each face looks like (numerically)
- Matching (next module) compares encodings to find the same person

Usage:
    from app.processing.encoder import encode_faces, encode_single_face

    # Encode all faces in an image:
    encodings = encode_faces(rgb_image, face_locations)

    # Encode the user's reference face:
    encoding = encode_single_face(rgb_image, face_location)
"""

import face_recognition
import numpy as np
from pathlib import Path

from app.config import settings
from app.models.schemas import FaceData
from app.processing.detector import (
    detect_faces,
    detect_single_face,
    face_location_to_dict
)


# ============================================
# Section 1: Core Encoding Functions
# ============================================

def encode_faces(
    rgb_image: np.ndarray,
    face_locations: list[tuple[int, int, int, int]],
    num_jitters: int = None
) -> list[np.ndarray]:
    """
    Generates 128-dimensional encodings for all faces at given locations.

    This is the core function that calls the dlib ResNet model to
    produce face encodings.

    How face_recognition.face_encodings() works internally:
    1. For each face location (bounding box):
       a. Crop the face region from the image
       b. Apply affine transformation to align the face
          (centers eyes horizontally, scales to 150×150)
       c. Feed the aligned face through the 29-layer ResNet
       d. Take the 128-d output vector
       e. L2-normalize the vector (scale to unit length)

    What is "face alignment"?
    Before encoding, the library aligns each face so that:
    - Eyes are at the same horizontal level
    - Face is centered in the crop
    - Face is scaled to a standard size

    This is CRITICAL because the model was trained on aligned faces.
    Without alignment, a tilted face would produce a different encoding
    than the same face photographed straight-on.

    ┌──────────┐     Alignment     ┌──────────┐
    │   /😀    │    ─────────►     │   😀     │
    │  /       │    (de-rotate,    │          │
    │ /        │     center,       │          │
    └──────────┘     scale)        └──────────┘
    Tilted input                   Aligned output

    Args:
        rgb_image: Preprocessed image in RGB color space (NumPy array).
                   MUST be RGB, not BGR.
        face_locations: List of face bounding boxes from detector.
                        Each is (top, right, bottom, left).
        num_jitters: Number of times to re-sample each face.
                     Higher = more accurate but slower.
                     If None, uses config default.

    Returns:
        List of NumPy arrays, each of shape (128,).
        One encoding per face location.
        Returns empty list if face_locations is empty.

    Example:
        >>> locations = [(120, 380, 320, 200)]
        >>> encodings = encode_faces(rgb_image, locations)
        >>> len(encodings)
        1
        >>> encodings[0].shape
        (128,)
        >>> encodings[0][:5]
        array([-0.0963, 0.1209, -0.0043, -0.0764, 0.0080])
    """

    # Use config default if not specified
    if num_jitters is None:
        num_jitters = settings.ENCODING_NUM_JITTERS

    # If no face locations provided, return empty list
    # This is not an error — it just means no faces to encode
    if not face_locations:
        return []

    # Validate input image
    if rgb_image is None:
        raise ValueError("Input image is None — cannot generate encodings")

    if not isinstance(rgb_image, np.ndarray):
        raise TypeError(
            f"Expected NumPy array, got: {type(rgb_image).__name__}"
        )

    if len(rgb_image.shape) != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel RGB image, got shape: {rgb_image.shape}"
        )

    # Generate encodings using face_recognition library
    #
    # face_recognition.face_encodings() parameters:
    # - face_image: The full image (RGB NumPy array)
    # - known_face_locations: Where to look for faces
    #   If provided, skips detection (faster!)
    #   If None, runs detection internally (redundant for us)
    # - num_jitters: Re-sampling count
    #   How num_jitters works internally:
    #   1. Take the face region
    #   2. Apply num_jitters random perturbations:
    #      - Slight rotation (±2°)
    #      - Slight translation (±1 pixel)
    #      - Slight scaling (±2%)
    #   3. Generate an encoding for each perturbation
    #   4. AVERAGE all encodings
    #   Result: A more stable encoding that's less sensitive
    #           to exact face position
    # - model: "small" (5 landmarks) or "large" (68 landmarks)
    #   "large" is default and more accurate

    encodings = face_recognition.face_encodings(
        face_image=rgb_image,
        known_face_locations=face_locations,
        num_jitters=num_jitters,
        model="large"
    )

    return encodings


def encode_single_face(
    rgb_image: np.ndarray,
    face_location: tuple[int, int, int, int],
    num_jitters: int = None
) -> np.ndarray:
    """
    Generates a 128-d encoding for a SINGLE face.

    This is a convenience wrapper around encode_faces() for the common
    case of encoding exactly one face (like the user's reference face).

    Args:
        rgb_image: Preprocessed image in RGB color space
        face_location: Single face bounding box (top, right, bottom, left)
        num_jitters: Re-sampling count (None = use config default)

    Returns:
        NumPy array of shape (128,) — the face encoding

    Raises:
        ValueError: If encoding generation fails

    Example:
        >>> location = (120, 380, 320, 200)
        >>> encoding = encode_single_face(rgb_image, location)
        >>> encoding.shape
        (128,)
    """

    # Wrap the single location in a list (encode_faces expects a list)
    encodings = encode_faces(
        rgb_image=rgb_image,
        face_locations=[face_location],
        num_jitters=num_jitters
    )

    # encode_faces should return exactly one encoding
    if len(encodings) == 0:
        raise ValueError(
            "Failed to generate encoding for the face at location: "
            f"{face_location}. The face region may be too small or "
            "corrupted."
        )

    # Return the single encoding (not a list)
    return encodings[0]


# ============================================
# Section 2: High-Level Pipeline Functions
# ============================================

def detect_and_encode(
    rgb_image: np.ndarray,
    model: str = None,
    num_jitters: int = None
) -> list[FaceData]:
    """
    Detects faces AND generates encodings in one call.

    This is a convenience function that combines Stage 2 (detection)
    and Stage 3 (encoding) into a single call. It's the most commonly
    used function for processing uploaded images.

    Pipeline:
    rgb_image → detect_faces() → face locations
                                      │
                                      ▼
              encode_faces() ← face locations
                   │
                   ▼
              List of FaceData objects (encoding + location + source)

    Args:
        rgb_image: Preprocessed image in RGB color space
        model: Face detection model ("hog" or "cnn")
        num_jitters: Encoding re-sampling count

    Returns:
        List of FaceData objects, each containing:
        - encoding: 128-d vector as list of floats
        - location: Face bounding box as dict
        - source_file: Empty string (caller sets this)

    Example:
        >>> faces = detect_and_encode(rgb_image)
        >>> for face in faces:
        ...     print(f"Face at {face.location}, encoding length: {len(face.encoding)}")
    """

    # Stage 2: Detect face locations
    face_locations = detect_faces(rgb_image, model=model)

    # If no faces found, return empty list
    if not face_locations:
        return []

    # Stage 3: Generate encodings for all detected faces
    encodings = encode_faces(
        rgb_image=rgb_image,
        face_locations=face_locations,
        num_jitters=num_jitters
    )

    # Combine locations and encodings into FaceData objects
    face_data_list = []

    for i, (location, encoding) in enumerate(zip(face_locations, encodings)):
        face_data = FaceData(
            encoding=encoding.tolist(),
            location=face_location_to_dict(location),
            source_file=""
        )
        face_data_list.append(face_data)

    return face_data_list


def detect_and_encode_reference(
    rgb_image: np.ndarray,
    num_jitters: int = None
) -> tuple[np.ndarray, dict[str, int]] | None:
    """
    Detects and encodes the user's reference face (from webcam).

    Expects exactly ONE face. If multiple faces are found, uses
    the largest one (closest to camera).

    This function is used when the user captures their face via webcam.
    The returned encoding becomes the "reference" that all uploaded
    images are compared against.

    Args:
        rgb_image: Preprocessed webcam capture image in RGB
        num_jitters: Re-sampling count (None = config default)

    Returns:
        Tuple of (encoding, location_dict) if a face is found.
        None if no face is detected.

        encoding: NumPy array of shape (128,)
        location_dict: {"top": int, "right": int, "bottom": int, "left": int}

    Example:
        >>> result = detect_and_encode_reference(webcam_rgb)
        >>> if result is None:
        ...     print("No face found! Retake photo.")
        >>> else:
        ...     encoding, location = result
        ...     print(f"Encoding generated: {encoding.shape}")
    """

    # Use higher jitters for reference face (quality matters most)
    if num_jitters is None:
        num_jitters = max(settings.ENCODING_NUM_JITTERS, 1)

    # Detect single face (handles 0, 1, or multiple faces)
    face_location = detect_single_face(rgb_image)

    # No face detected
    if face_location is None:
        return None

    # Generate encoding for the detected face
    encoding = encode_single_face(
        rgb_image=rgb_image,
        face_location=face_location,
        num_jitters=num_jitters
    )

    # Convert location tuple to dictionary for API response
    location_dict = face_location_to_dict(face_location)

    return (encoding, location_dict)


# ============================================
# Section 3: Encoding Storage & Retrieval
# ============================================

def encoding_to_list(encoding: np.ndarray) -> list[float]:
    """
    Converts a NumPy encoding array to a plain Python list.

    Why do we need this?
    NumPy arrays can't be directly serialized to JSON.
    Pydantic models and JSON responses need plain Python types.

    Technical detail:
    - np.float64 is NOT the same as Python float
    - json.dumps(np.float64(0.5)) → TypeError!
    - json.dumps(float(0.5)) → "0.5" ✅

    encoding.tolist() converts:
    np.array([np.float64(0.1), np.float64(0.2)])
    → [0.1, 0.2]  (plain Python floats)

    Args:
        encoding: NumPy array of shape (128,)

    Returns:
        List of 128 Python float values
    """

    if isinstance(encoding, np.ndarray):
        return encoding.tolist()

    # If it's already a list, return as-is
    if isinstance(encoding, list):
        return encoding

    raise TypeError(
        f"Expected NumPy array or list, got: {type(encoding).__name__}"
    )


def list_to_encoding(encoding_list: list[float]) -> np.ndarray:
    """
    Converts a plain Python list back to a NumPy array.

    This is the reverse of encoding_to_list(). Used when loading
    a stored encoding for comparison.

    Why convert back to NumPy?
    Euclidean distance calculation is 100x faster with NumPy
    than with plain Python lists.

    Args:
        encoding_list: List of 128 float values

    Returns:
        NumPy array of shape (128,) with dtype float64

    Raises:
        ValueError: If the list doesn't have exactly 128 elements
    """

    if not isinstance(encoding_list, list):
        raise TypeError(
            f"Expected list, got: {type(encoding_list).__name__}"
        )

    if len(encoding_list) != 128:
        raise ValueError(
            f"Face encoding must have exactly 128 values, "
            f"got: {len(encoding_list)}"
        )

    return np.array(encoding_list, dtype=np.float64)


def save_encoding(encoding: np.ndarray, file_path: str | Path) -> None:
    """
    Saves a face encoding to a .npy file on disk.

    .npy is NumPy's native binary format. It stores:
    - Array shape
    - Data type
    - Raw binary data

    This is the most efficient way to store/load NumPy arrays:
    - Saves: ~1KB per encoding (128 × 8 bytes = 1,024 bytes)
    - Load time: < 1ms
    - No precision loss (binary, not text)

    Alternative formats and why we don't use them:
    - JSON: Human-readable but 3-4x larger, slower, precision loss
    - CSV: Even larger, requires parsing, precision loss
    - Pickle: Security risk (can execute arbitrary code)
    - .npy: Perfect for NumPy arrays ✅

    Args:
        encoding: NumPy array of shape (128,)
        file_path: Where to save the .npy file

    Example:
        >>> save_encoding(encoding, "storage/reference/face_abc123.npy")
    """

    file_path = Path(file_path)

    # Ensure the parent directory exists
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # np.save writes the array in binary .npy format
    # File will be exactly 1,152 bytes:
    # - 128 bytes header (shape, dtype info)
    # - 1,024 bytes data (128 × 8 bytes per float64)
    np.save(str(file_path), encoding)


def load_encoding(file_path: str | Path) -> np.ndarray:
    """
    Loads a face encoding from a .npy file.

    Args:
        file_path: Path to the .npy file

    Returns:
        NumPy array of shape (128,)

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the loaded array doesn't have 128 elements
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Encoding file not found: {file_path}"
        )

    # np.load reads the binary .npy format back into an array
    # allow_pickle=False is a SECURITY measure:
    # Pickle files can contain executable code. A malicious .npy file
    # with pickle data could execute arbitrary code on your server.
    # Setting allow_pickle=False prevents this attack vector.
    encoding = np.load(str(file_path), allow_pickle=False)

    # Validate the loaded encoding
    if encoding.shape != (128,):
        raise ValueError(
            f"Invalid encoding shape: expected (128,), "
            f"got {encoding.shape}"
        )

    return encoding


# ============================================
# Section 4: Encoding Analysis Utilities
# ============================================

def get_encoding_summary(encoding: np.ndarray) -> dict:
    """
    Returns statistical summary of a face encoding.

    Used for debugging — helps understand the encoding's properties.
    In normal operation, you don't need to inspect individual values.

    Args:
        encoding: NumPy array of shape (128,)

    Returns:
        Dictionary with statistical properties

    Example:
        >>> get_encoding_summary(encoding)
        {
            "length": 128,
            "min": -0.2211,
            "max": 0.2395,
            "mean": -0.0012,
            "std": 0.0673,
            "norm": 1.0
        }
    """

    return {
        "length": len(encoding),
        "min": round(float(np.min(encoding)), 4),
        "max": round(float(np.max(encoding)), 4),
        "mean": round(float(np.mean(encoding)), 4),
        "std": round(float(np.std(encoding)), 4),
        "norm": round(float(np.linalg.norm(encoding)), 4)
    }


def is_valid_encoding(encoding) -> bool:
    """
    Checks if an encoding is valid and usable.

    An encoding is valid if:
    1. It's a NumPy array or list
    2. It has exactly 128 elements
    3. All elements are finite (no NaN or Inf)
    4. It's not all zeros (which indicates a failed encoding)

    Why check for NaN/Inf?
    Sometimes the neural network produces NaN (Not a Number) or
    Inf (Infinity) values due to:
    - Extremely dark/bright face regions
    - Corrupted pixel data
    - Numerical overflow in the network

    These bad values would make distance calculations meaningless.

    Why check for all zeros?
    An all-zero encoding means the network failed to extract any
    features. This happens with:
    - Extremely blurry faces
    - Very small face regions (< 20px)
    - Non-face regions mistakenly detected as faces

    Args:
        encoding: The encoding to validate

    Returns:
        True if valid, False otherwise
    """

    # Convert to NumPy array if it's a list
    if isinstance(encoding, list):
        try:
            encoding = np.array(encoding)
        except (ValueError, TypeError):
            return False

    # Must be a NumPy array
    if not isinstance(encoding, np.ndarray):
        return False

    # Must have exactly 128 elements
    if encoding.shape != (128,):
        return False

    # Must contain finite values (no NaN or Inf)
    if not np.all(np.isfinite(encoding)):
        return False

    # Must not be all zeros
    if np.all(encoding == 0):
        return False

    return True


def get_encoding_id() -> str:
    """
    Generates a unique identifier for a face encoding.

    Used to track encodings across API calls:
    1. User captures face → encoding generated → ID returned
    2. User uploads images → sends encoding ID → backend retrieves encoding

    The ID is used as the filename for the saved .npy file.

    Returns:
        Unique string ID like "enc_20250115_103045_a1b2c3d4"
    """

    import uuid
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]

    return f"enc_{timestamp}_{short_uuid}"