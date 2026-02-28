"""
FaceVaultAI — Face Detection Module

This module is the SECOND stage of the face recognition pipeline.
It takes a preprocessed image and finds the LOCATIONS of all faces.

What it does:
- Detects face bounding boxes using HOG or CNN models
- Validates detected faces (minimum size, aspect ratio)
- Returns structured face location data

What it does NOT do:
- It does NOT identify who the faces belong to (that's encoder.py)
- It does NOT preprocess images (that's preprocessor.py)
- It does NOT compare faces (that's matcher.py)

Face location format:
    (top, right, bottom, left) — pixel coordinates
    This is the format used by the face_recognition library.

    ┌─────────────────────────┐
    │         top              │
    │    ┌──────────┐         │
    │left│   FACE   │right    │
    │    │          │         │
    │    └──────────┘         │
    │        bottom           │
    └─────────────────────────┘

Usage:
    from app.processing.detector import detect_faces

    locations = detect_faces(rgb_image)
    # Returns: [(top, right, bottom, left), ...]
"""

import face_recognition
import numpy as np

from app.config import settings


# ============================================
# Section 1: Core Detection Function
# ============================================

def detect_faces(
    rgb_image: np.ndarray,
    model: str = None
) -> list[tuple[int, int, int, int]]:
    """
    Detects all face locations in an RGB image.

    This is the primary function of this module. It wraps the
    face_recognition library's detection with additional validation
    and error handling.

    How face_recognition.face_locations() works internally:
    1. If model="hog":
       - Converts image to grayscale
       - Computes HOG features across the image
       - Slides a detection window at multiple scales
       - Uses a pre-trained SVM classifier to score each window
       - Applies Non-Maximum Suppression to remove duplicate detections
       - Returns bounding boxes for windows with high scores

    2. If model="cnn":
       - Feeds the RGB image into a CNN (MMOD detector from dlib)
       - The network outputs detection confidence for each region
       - Applies NMS to remove overlapping detections
       - Returns bounding boxes with confidence > threshold

    Non-Maximum Suppression (NMS):
    When the detector slides across the image, it may detect the same
    face multiple times at slightly different positions. NMS keeps only
    the detection with the highest confidence and removes overlapping ones.

    Args:
        rgb_image: Preprocessed image as NumPy array in RGB color space.
                   MUST be RGB (not BGR). Our preprocessor handles this.
        model: Detection model to use — "hog" or "cnn".
               If None, uses the value from config.

    Returns:
        List of face locations as (top, right, bottom, left) tuples.
        Empty list if no faces found.

    Example:
        >>> locations = detect_faces(rgb_image)
        >>> print(locations)
        [(120, 380, 320, 200), (100, 650, 290, 480)]
        # Two faces found at those pixel coordinates
    """

    # Use config default if model not specified
    if model is None:
        model = settings.FACE_DETECTION_MODEL

    # Validate model parameter
    # This prevents typos like "HOG" or "Hog" from causing silent failures
    model = model.lower()
    if model not in ("hog", "cnn"):
        raise ValueError(
            f"Detection model must be 'hog' or 'cnn', got: '{model}'"
        )

    # Validate input image
    # face_recognition expects a 3D NumPy array (height, width, 3)
    if rgb_image is None:
        raise ValueError("Input image is None")

    if not isinstance(rgb_image, np.ndarray):
        raise TypeError(
            f"Expected NumPy array, got: {type(rgb_image).__name__}"
        )

    if len(rgb_image.shape) != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel RGB image, got shape: {rgb_image.shape}"
        )

    # Perform face detection
    # face_recognition.face_locations() returns a list of tuples
    # Each tuple: (top, right, bottom, left) in pixel coordinates
    #
    # number_of_times_to_upsample:
    #   Controls how many times the image is upscaled before detection.
    #   Higher = finds smaller faces but takes longer.
    #   1 = default, good for faces that are a reasonable size
    #   2 = finds faces as small as ~40px wide (slower)
    #   0 = only finds large faces (fastest)
    #
    #   Since we already resized to max 1920x1080, faces should be
    #   large enough with upsample=1.
    face_locations = face_recognition.face_locations(
        rgb_image,
        number_of_times_to_upsample=1,
        model=model
    )

    # Validate detected faces — remove faces that are too small
    # to produce reliable encodings
    validated_locations = validate_face_locations(
        face_locations,
        image_shape=rgb_image.shape
    )

    return validated_locations


# ============================================
# Section 2: Detection for Reference Image
# ============================================

def detect_single_face(
    rgb_image: np.ndarray,
    model: str = None
) -> tuple[int, int, int, int] | None:
    """
    Detects exactly ONE face in an image (for reference/webcam capture).

    When the user captures their face via webcam, we expect EXACTLY
    one face. This function enforces that constraint.

    Scenarios:
    - 0 faces found → Returns None (user should retake photo)
    - 1 face found  → Returns the face location ✅
    - 2+ faces found → Returns the LARGEST face
      (assumes the user is the closest/biggest face in frame)

    Why return the largest face?
    In a webcam capture, other people might be visible in the
    background. The user (who is closest to the camera) will have
    the largest face in the frame.

    Args:
        rgb_image: Preprocessed RGB image from webcam capture
        model: Detection model ("hog" or "cnn")

    Returns:
        Single face location as (top, right, bottom, left) tuple,
        or None if no face was detected.

    Example:
        >>> location = detect_single_face(webcam_image)
        >>> if location is None:
        ...     print("No face found! Please retake photo.")
        >>> else:
        ...     top, right, bottom, left = location
        ...     print(f"Face found at ({top}, {left}) to ({bottom}, {right})")
    """

    # Detect all faces in the image
    all_faces = detect_faces(rgb_image, model=model)

    # No faces detected
    if len(all_faces) == 0:
        return None

    # Exactly one face — perfect
    if len(all_faces) == 1:
        return all_faces[0]

    # Multiple faces — return the largest one
    # The "largest" face has the biggest bounding box area
    largest_face = get_largest_face(all_faces)
    return largest_face


# ============================================
# Section 3: Validation Functions
# ============================================

def validate_face_locations(
    face_locations: list[tuple[int, int, int, int]],
    image_shape: tuple,
    min_face_size: int = 30
) -> list[tuple[int, int, int, int]]:
    """
    Filters out invalid or unreliable face detections.

    Why validate?
    The face detector sometimes produces false positives:
    - A pattern on a shirt that looks like a face
    - A face in a painting or poster in the background
    - A very tiny face (< 30px) that can't produce a good encoding

    We filter out faces that are too small to be useful.

    What is "too small"?
    The face_recognition encoding model needs enough pixels to
    analyze facial features. Below ~30x30 pixels, features like
    eyes, nose, and mouth are just a few pixels each — not enough
    information for a reliable 128-d encoding.

    Args:
        face_locations: Raw face locations from face_recognition
        image_shape: Shape of the source image (height, width, channels)
        min_face_size: Minimum face width/height in pixels

    Returns:
        Filtered list of valid face locations
    """

    if not face_locations:
        return []

    image_height, image_width = image_shape[:2]
    valid_faces = []

    for face_loc in face_locations:
        top, right, bottom, left = face_loc

        # Calculate face dimensions
        face_width = right - left
        face_height = bottom - top

        # Check 1: Face must be larger than minimum size
        # Very small detections are usually false positives
        if face_width < min_face_size or face_height < min_face_size:
            continue

        # Check 2: Face must be within image boundaries
        # Sometimes detection boxes extend slightly outside the image
        if top < 0 or left < 0:
            continue
        if bottom > image_height or right > image_width:
            continue

        # Check 3: Face aspect ratio must be reasonable
        # A real face is roughly square (ratio between 0.5 and 2.0)
        # Extreme ratios indicate false detections
        aspect_ratio = face_width / face_height if face_height > 0 else 0

        if aspect_ratio < 0.4 or aspect_ratio > 2.5:
            continue

        # This face passed all checks
        valid_faces.append(face_loc)

    return valid_faces


def get_largest_face(
    face_locations: list[tuple[int, int, int, int]]
) -> tuple[int, int, int, int]:
    """
    Returns the largest face from a list of face locations.

    "Largest" is determined by the AREA of the bounding box
    (width × height). The largest face is typically the one
    closest to the camera.

    Args:
        face_locations: List of face locations (must not be empty)

    Returns:
        The face location with the largest area

    Raises:
        ValueError: If the list is empty
    """

    if not face_locations:
        raise ValueError("Cannot find largest face in empty list")

    largest = None
    largest_area = 0

    for face_loc in face_locations:
        top, right, bottom, left = face_loc

        # Calculate area = width × height
        area = (right - left) * (bottom - top)

        if area > largest_area:
            largest_area = area
            largest = face_loc

    return largest


# ============================================
# Section 4: Face Location Utilities
# ============================================

def face_location_to_dict(
    face_location: tuple[int, int, int, int]
) -> dict[str, int]:
    """
    Converts a face location tuple to a dictionary.

    The face_recognition library returns tuples:
        (top, right, bottom, left)

    Our API schemas use dictionaries:
        {"top": 120, "right": 380, "bottom": 320, "left": 200}

    This conversion makes the data more readable and self-documenting.
    With a tuple, you need to remember the order. With a dict, the
    keys tell you what each value means.

    Args:
        face_location: Tuple of (top, right, bottom, left)

    Returns:
        Dictionary with named keys
    """

    top, right, bottom, left = face_location

    return {
        "top": top,
        "right": right,
        "bottom": bottom,
        "left": left
    }


def get_face_center(
    face_location: tuple[int, int, int, int]
) -> tuple[int, int]:
    """
    Calculates the center point of a face bounding box.

    Useful for:
    - Drawing markers on the detected face
    - Calculating distance between multiple faces
    - Determining if a face is centered in the frame

    Args:
        face_location: Tuple of (top, right, bottom, left)

    Returns:
        Tuple of (center_x, center_y)

    Example:
        >>> get_face_center((100, 400, 300, 200))
        (300, 200)
        # Center X = (200+400)/2 = 300
        # Center Y = (100+300)/2 = 200
    """

    top, right, bottom, left = face_location

    center_x = (left + right) // 2
    center_y = (top + bottom) // 2

    return (center_x, center_y)


def get_face_area(
    face_location: tuple[int, int, int, int]
) -> int:
    """
    Calculates the pixel area of a face bounding box.

    Used for:
    - Sorting faces by size
    - Filtering out tiny false positive detections
    - Estimating face distance from camera

    Args:
        face_location: Tuple of (top, right, bottom, left)

    Returns:
        Area in square pixels

    Example:
        >>> get_face_area((100, 400, 300, 200))
        40000
        # Width = 400-200 = 200, Height = 300-100 = 200
        # Area = 200 × 200 = 40,000 pixels
    """

    top, right, bottom, left = face_location

    width = right - left
    height = bottom - top

    return width * height


def get_detection_summary(
    face_locations: list[tuple[int, int, int, int]],
    image_shape: tuple
) -> dict:
    """
    Creates a human-readable summary of face detection results.

    Used for logging and debugging — quickly understand what was
    found in an image without looking at raw numbers.

    Args:
        face_locations: List of detected face locations
        image_shape: Shape of the source image

    Returns:
        Dictionary with detection summary

    Example:
        >>> get_detection_summary(locations, (1080, 1920, 3))
        {
            "faces_found": 2,
            "image_size": "1920x1080",
            "faces": [
                {"index": 0, "size": "200x200", "center": (300, 200), "area": 40000},
                {"index": 1, "size": "150x180", "center": (600, 190), "area": 27000}
            ]
        }
    """

    image_height, image_width = image_shape[:2]

    faces_info = []
    for i, face_loc in enumerate(face_locations):
        top, right, bottom, left = face_loc
        width = right - left
        height = bottom - top

        faces_info.append({
            "index": i,
            "size": f"{width}x{height}",
            "center": get_face_center(face_loc),
            "area": get_face_area(face_loc)
        })

    return {
        "faces_found": len(face_locations),
        "image_size": f"{image_width}x{image_height}",
        "faces": faces_info
    }