"""
FaceVaultAI — Face Matching Module

This module is the FOURTH and FINAL stage of the face recognition pipeline.
It compares face encodings to determine if two faces belong to the same person.

How it works:
1. Takes a reference encoding (user's face) and candidate encodings (from photos)
2. Computes Euclidean distance between each candidate and the reference
3. If distance < threshold → MATCH (same person)
4. Converts distance to confidence score (0.0 to 1.0)
5. Returns sorted match results

The complete pipeline:
    preprocessor → detector → encoder → matcher
    (prepare)      (find)     (encode)   (compare) ← WE ARE HERE

Usage:
    from app.processing.matcher import compare_faces, compare_single_face

    # Compare one face:
    is_match, confidence, distance = compare_single_face(ref_encoding, candidate_encoding)

    # Compare against many faces:
    matches = compare_faces(ref_encoding, candidate_faces)
"""

import numpy as np

from app.config import settings
from app.models.schemas import MatchResult, FaceData


# ============================================
# Section 1: Core Distance Calculation
# ============================================

def euclidean_distance(
    encoding_a: np.ndarray,
    encoding_b: np.ndarray
) -> float:
    """
    Computes the Euclidean distance between two face encodings.

    This is THE fundamental operation of face recognition matching.
    Everything else in this module builds on top of this function.

    Mathematical formula:
        distance = √(Σᵢ₌₁¹²⁸ (aᵢ - bᵢ)²)

    Step-by-step with NumPy:
        1. diff = encoding_a - encoding_b
           Subtracts element-wise: [a₁-b₁, a₂-b₂, ..., a₁₂₈-b₁₂₈]

        2. squared = diff ** 2
           Squares each difference: [(a₁-b₁)², (a₂-b₂)², ...]

        3. sum_squared = np.sum(squared)
           Adds all 128 squared differences

        4. distance = np.sqrt(sum_squared)
           Takes the square root

    OR equivalently (what we use):
        distance = np.linalg.norm(encoding_a - encoding_b)
        This does all 4 steps in one optimized C call.

    Why np.linalg.norm is FAST:
        Pure Python loop for 128 elements: ~50 microseconds
        NumPy vectorized operation:        ~1 microsecond
        That's 50x faster! For 10,000 comparisons: 10ms vs 500ms

    Args:
        encoding_a: First face encoding, NumPy array of shape (128,)
        encoding_b: Second face encoding, NumPy array of shape (128,)

    Returns:
        Euclidean distance as a float (0.0 = identical, higher = more different)

    Example:
        >>> dist = euclidean_distance(face_a, face_b)
        >>> print(f"Distance: {dist:.4f}")
        Distance: 0.3521
    """

    # Validate inputs
    if not isinstance(encoding_a, np.ndarray) or not isinstance(encoding_b, np.ndarray):
        raise TypeError(
            "Both encodings must be NumPy arrays. "
            f"Got: {type(encoding_a).__name__} and {type(encoding_b).__name__}"
        )

    if encoding_a.shape != (128,) or encoding_b.shape != (128,):
        raise ValueError(
            f"Encodings must have shape (128,). "
            f"Got: {encoding_a.shape} and {encoding_b.shape}"
        )

    # np.linalg.norm computes the L2 norm (Euclidean length) of a vector
    #
    # encoding_a - encoding_b:
    #   Creates a DIFFERENCE vector: [a₁-b₁, a₂-b₂, ..., a₁₂₈-b₁₂₈]
    #   This is done in C, not Python — very fast
    #
    # np.linalg.norm(diff):
    #   Computes √(diff₁² + diff₂² + ... + diff₁₂₈²)
    #   Also done in optimized C code
    #
    # The result is a single float representing how "far apart"
    # the two faces are in 128-dimensional space.

    distance = np.linalg.norm(encoding_a - encoding_b)

    return float(distance)


# ============================================
# Section 2: Single Face Comparison
# ============================================

def compare_single_face(
    reference_encoding: np.ndarray,
    candidate_encoding: np.ndarray,
    threshold: float = None
) -> tuple[bool, float, float]:
    """
    Compares two face encodings and determines if they match.

    This is the decision-making function. It takes the raw distance
    and converts it into actionable information:
    - is_match: Boolean — same person or not?
    - confidence: Float — how confident are we? (0.0 to 1.0)
    - distance: Float — the raw Euclidean distance

    Decision logic:
        distance < threshold → MATCH (is_match = True)
        distance >= threshold → NO MATCH (is_match = False)

    Confidence formula:
        confidence = max(0.0, 1.0 - (distance / threshold))

        This creates a linear scale:
        - distance = 0.0:        confidence = 1.0 (100% sure it's the same person)
        - distance = threshold/2: confidence = 0.5 (50% confidence)
        - distance = threshold:   confidence = 0.0 (at the boundary)
        - distance > threshold:   confidence = 0.0 (not a match)

    Args:
        reference_encoding: The user's face encoding (128-d NumPy array)
        candidate_encoding: A face from an uploaded image (128-d NumPy array)
        threshold: Maximum distance to consider a match.
                   If None, uses config value (0.6)

    Returns:
        Tuple of (is_match, confidence, distance):
        - is_match: True if the faces match
        - confidence: Float from 0.0 to 1.0
        - distance: Raw Euclidean distance

    Example:
        >>> is_match, confidence, distance = compare_single_face(ref, candidate)
        >>> if is_match:
        ...     print(f"MATCH! Confidence: {confidence:.1%}")
        ... else:
        ...     print(f"No match. Distance: {distance:.4f}")
        MATCH! Confidence: 72.3%
    """

    # Use config threshold if not specified
    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    # Validate threshold
    if threshold <= 0:
        raise ValueError(f"Threshold must be positive, got: {threshold}")

    # Calculate Euclidean distance
    distance = euclidean_distance(reference_encoding, candidate_encoding)

    # Make the match decision
    is_match = distance < threshold

    # Calculate confidence score
    # max(0.0, ...) ensures confidence never goes negative
    # even when distance is much larger than threshold
    confidence = max(0.0, 1.0 - (distance / threshold))

    # Round to avoid floating point noise
    # Without rounding: 0.7499999999999999
    # With rounding:    0.75
    confidence = round(confidence, 4)
    distance = round(distance, 4)

    return (is_match, confidence, distance)


# ============================================
# Section 3: Batch Face Comparison
# ============================================

def compare_faces(
    reference_encoding: np.ndarray,
    candidate_faces: list[FaceData],
    threshold: float = None
) -> list[MatchResult]:
    """
    Compares a reference face against MULTIPLE candidate faces.

    This is the main function used during batch processing.
    It processes all faces found in all uploaded images and
    returns only the matches.

    Flow:
    1. For each candidate face:
       a. Extract its encoding
       b. Compute distance to reference
       c. If match → create MatchResult
    2. Sort matches by confidence (highest first)
    3. Return the sorted list

    Args:
        reference_encoding: The user's face encoding (128-d NumPy array)
        candidate_faces: List of FaceData objects from detect_and_encode()
                         Each has: encoding (list[float]), location (dict),
                         source_file (str)
        threshold: Match threshold (None = config default)

    Returns:
        List of MatchResult objects, sorted by confidence (highest first).
        Only includes faces that MATCH (distance < threshold).
        Empty list if no matches found.

    Example:
        >>> matches = compare_faces(ref_encoding, all_faces)
        >>> for match in matches:
        ...     print(f"{match.filename}: {match.confidence:.1%}")
        photo_23.jpg: 85.3%
        vacation_07.jpg: 72.1%
        group_15.jpg: 61.8%
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    # Validate reference encoding
    if not isinstance(reference_encoding, np.ndarray):
        raise TypeError(
            f"Reference encoding must be NumPy array, "
            f"got: {type(reference_encoding).__name__}"
        )

    if reference_encoding.shape != (128,):
        raise ValueError(
            f"Reference encoding must have shape (128,), "
            f"got: {reference_encoding.shape}"
        )

    matches = []

    for face_data in candidate_faces:
        # Convert encoding from list to NumPy array
        # (FaceData stores encoding as list[float] for JSON compatibility)
        candidate_encoding = np.array(face_data.encoding, dtype=np.float64)

        # Skip invalid encodings
        if candidate_encoding.shape != (128,):
            continue

        # Compare the two faces
        is_match, confidence, distance = compare_single_face(
            reference_encoding=reference_encoding,
            candidate_encoding=candidate_encoding,
            threshold=threshold
        )

        # Only include matches
        if is_match:
            # Extract just the filename from the full path
            filename = _extract_filename(face_data.source_file)

            match_result = MatchResult(
                filename=filename,
                confidence=confidence,
                distance=distance,
                face_location=face_data.location,
                image_url=_generate_image_url(face_data.source_file)
            )

            matches.append(match_result)

    # Sort by confidence (highest first)
    # Users want to see the BEST matches at the top
    matches.sort(key=lambda m: m.confidence, reverse=True)

    return matches


def compare_faces_batch(
    reference_encoding: np.ndarray,
    candidate_encodings: list[np.ndarray],
    threshold: float = None
) -> list[tuple[int, float, float]]:
    """
    Fast batch comparison using NumPy vectorized operations.

    When comparing against MANY encodings, doing them one-by-one
    is slow. This function uses matrix operations to compare ALL
    encodings at once.

    Speed comparison for 1000 faces:
        One-by-one loop:    ~50ms
        Vectorized (this):  ~2ms  (25x faster!)

    How vectorized comparison works:
    Instead of a Python loop over 1000 encodings, we:
    1. Stack all 1000 encodings into a matrix (1000 × 128)
    2. Subtract the reference from ALL rows at once (broadcasting)
    3. Square ALL differences at once
    4. Sum each row at once
    5. Square root ALL results at once

    This works because NumPy operations are executed in C, and
    modern CPUs can process multiple numbers simultaneously (SIMD).

    Args:
        reference_encoding: User's face encoding (128,)
        candidate_encodings: List of NumPy arrays, each (128,)
        threshold: Match threshold (None = config default)

    Returns:
        List of tuples (index, confidence, distance) for MATCHES only.
        Sorted by confidence (highest first).
        index = position in the candidate_encodings list.
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    if not candidate_encodings:
        return []

    # Stack all candidate encodings into a 2D matrix
    # Shape: (num_candidates, 128)
    # Example: 1000 faces → matrix of shape (1000, 128)
    candidates_matrix = np.array(candidate_encodings)

    # Compute ALL distances at once using broadcasting
    #
    # reference_encoding has shape (128,)
    # candidates_matrix has shape (1000, 128)
    #
    # NumPy broadcasting:
    # reference_encoding is automatically "broadcast" to (1000, 128)
    # by repeating it for each row. Then subtraction is element-wise.
    #
    # diff = candidates_matrix - reference_encoding
    # Shape: (1000, 128) — difference for each candidate
    #
    # diff ** 2
    # Shape: (1000, 128) — squared differences
    #
    # np.sum(..., axis=1)
    # Shape: (1000,) — sum of squares per candidate
    #
    # np.sqrt(...)
    # Shape: (1000,) — Euclidean distance per candidate

    distances = np.sqrt(
        np.sum(
            (candidates_matrix - reference_encoding) ** 2,
            axis=1
        )
    )

    # Find indices where distance < threshold (matches)
    # np.where returns indices where the condition is True
    match_indices = np.where(distances < threshold)[0]

    # Build result tuples
    results = []
    for idx in match_indices:
        distance = float(distances[idx])
        confidence = round(max(0.0, 1.0 - (distance / threshold)), 4)
        distance = round(distance, 4)

        results.append((int(idx), confidence, distance))

    # Sort by confidence (highest first)
    results.sort(key=lambda x: x[1], reverse=True)

    return results


# ============================================
# Section 4: Multi-Face Image Matching
# ============================================

def find_matching_images(
    reference_encoding: np.ndarray,
    images_face_data: dict[str, list[FaceData]],
    threshold: float = None
) -> list[MatchResult]:
    """
    Finds all images containing a face that matches the reference.

    This is the HIGHEST-LEVEL matching function. It takes:
    - The user's reference encoding
    - A dictionary mapping image paths to their detected faces

    And returns a list of images where the user's face was found.

    Key behavior:
    If an image has MULTIPLE faces, and one of them matches,
    the image is included in results. The BEST matching face
    (lowest distance) is used for the confidence score.

    Example:
    A group photo has 5 faces. Face #3 matches the reference.
    → The image is included with face #3's confidence score.

    Args:
        reference_encoding: User's face encoding (128-d NumPy array)
        images_face_data: Dictionary mapping file paths to face data.
                          Key: image file path (str)
                          Value: list of FaceData from that image
        threshold: Match threshold (None = config default)

    Returns:
        List of MatchResult objects for images containing the user's face.
        Sorted by confidence (highest first).
        Each image appears at most ONCE (using best matching face).
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    all_matches = []

    # Process each image
    for image_path, face_data_list in images_face_data.items():

        # Track the best match in THIS image
        best_match = None
        best_confidence = -1.0

        # Compare reference against each face in this image
        for face_data in face_data_list:

            # Convert encoding list to NumPy array
            candidate_encoding = np.array(
                face_data.encoding,
                dtype=np.float64
            )

            # Skip invalid encodings
            if candidate_encoding.shape != (128,):
                continue

            # Compare
            is_match, confidence, distance = compare_single_face(
                reference_encoding=reference_encoding,
                candidate_encoding=candidate_encoding,
                threshold=threshold
            )

            # Track the best match in this image
            if is_match and confidence > best_confidence:
                best_confidence = confidence
                best_match = MatchResult(
                    filename=_extract_filename(image_path),
                    confidence=confidence,
                    distance=distance,
                    face_location=face_data.location,
                    image_url=_generate_image_url(image_path)
                )

        # If any face in this image matched, add the best match
        if best_match is not None:
            all_matches.append(best_match)

    # Sort all matches by confidence (highest first)
    all_matches.sort(key=lambda m: m.confidence, reverse=True)

    return all_matches


# ============================================
# Section 5: Matching Statistics
# ============================================

def get_match_statistics(
    reference_encoding: np.ndarray,
    candidate_encodings: list[np.ndarray],
    threshold: float = None
) -> dict:
    """
    Computes detailed statistics about matching results.

    Useful for:
    - Debugging: "Why aren't any faces matching?"
    - Tuning: "Should I adjust the threshold?"
    - Analytics: "How similar are the matched faces?"

    Args:
        reference_encoding: User's face encoding
        candidate_encodings: List of candidate encodings
        threshold: Match threshold (None = config default)

    Returns:
        Dictionary with comprehensive statistics

    Example:
        >>> stats = get_match_statistics(ref, candidates)
        >>> print(stats)
        {
            "total_candidates": 50,
            "total_matches": 8,
            "total_non_matches": 42,
            "match_rate": 0.16,
            "distances": {
                "min": 0.2134,
                "max": 1.0532,
                "mean": 0.6821,
                "median": 0.7012
            },
            "match_distances": {
                "min": 0.2134,
                "max": 0.5678,
                "mean": 0.3901
            },
            "match_confidences": {
                "min": 0.0537,
                "max": 0.6443,
                "mean": 0.3498
            },
            "threshold_used": 0.6
        }
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    if not candidate_encodings:
        return {
            "total_candidates": 0,
            "total_matches": 0,
            "total_non_matches": 0,
            "match_rate": 0.0,
            "distances": {},
            "match_distances": {},
            "match_confidences": {},
            "threshold_used": threshold
        }

    # Calculate all distances
    all_distances = []
    match_distances = []
    match_confidences = []

    for candidate in candidate_encodings:
        if candidate.shape != (128,):
            continue

        distance = euclidean_distance(reference_encoding, candidate)
        all_distances.append(distance)

        if distance < threshold:
            match_distances.append(distance)
            confidence = max(0.0, 1.0 - (distance / threshold))
            match_confidences.append(confidence)

    total = len(all_distances)
    num_matches = len(match_distances)

    # Build statistics dictionary
    stats = {
        "total_candidates": total,
        "total_matches": num_matches,
        "total_non_matches": total - num_matches,
        "match_rate": round(num_matches / total, 4) if total > 0 else 0.0,
        "threshold_used": threshold
    }

    # Distance statistics (all candidates)
    if all_distances:
        stats["distances"] = {
            "min": round(min(all_distances), 4),
            "max": round(max(all_distances), 4),
            "mean": round(sum(all_distances) / len(all_distances), 4),
            "median": round(
                float(np.median(all_distances)), 4
            )
        }
    else:
        stats["distances"] = {}

    # Match distance statistics
    if match_distances:
        stats["match_distances"] = {
            "min": round(min(match_distances), 4),
            "max": round(max(match_distances), 4),
            "mean": round(
                sum(match_distances) / len(match_distances), 4
            )
        }
    else:
        stats["match_distances"] = {}

    # Match confidence statistics
    if match_confidences:
        stats["match_confidences"] = {
            "min": round(min(match_confidences), 4),
            "max": round(max(match_confidences), 4),
            "mean": round(
                sum(match_confidences) / len(match_confidences), 4
            )
        }
    else:
        stats["match_confidences"] = {}

    return stats


# ============================================
# Section 6: Helper Functions
# ============================================

def _extract_filename(file_path: str) -> str:
    """
    Extracts just the filename from a full file path.

    We don't want to expose full server paths in API responses.
    "C:\\Users\\Kushal\\...\\photo.jpg" → "photo.jpg"

    The underscore prefix _ means this is a PRIVATE function —
    intended for use within this module only, not imported externally.

    Args:
        file_path: Full path or relative path to a file

    Returns:
        Just the filename with extension
    """

    if not file_path:
        return "unknown"

    # Path handling works for both "/" and "\\" separators
    # We import Path locally to avoid circular imports
    from pathlib import Path
    return Path(file_path).name


def _generate_image_url(file_path: str) -> str:
    """
    Generates a URL path for accessing a matched image from the frontend.

    The frontend needs a URL to display the image, not a server file path.
    We convert the server path to a relative URL that the frontend can use.

    Server path: "C:\\...\\storage\\results\\job_abc\\photo.jpg"
    URL path:    "/results/job_abc/photo.jpg"

    The actual serving of these files is handled by FastAPI's
    StaticFiles middleware (configured in main.py).

    Args:
        file_path: Server file path

    Returns:
        URL path string for frontend access
    """

    if not file_path:
        return ""

    from pathlib import Path

    path = Path(file_path)

    # Try to make the path relative to the storage directory
    try:
        relative = path.relative_to(settings.RESULTS_DIR)
        return f"/results/{relative.as_posix()}"
    except ValueError:
        # If the path is not under RESULTS_DIR,
        # just return the filename
        return f"/results/{path.name}"


def calculate_confidence(
    distance: float,
    threshold: float = None
) -> float:
    """
    Calculates confidence score from a distance value.

    Exposed as a public utility for cases where you have a pre-computed
    distance and just need the confidence score.

    Formula: confidence = max(0.0, 1.0 - (distance / threshold))

    Why this formula?
    - Linear relationship: easy to understand and explain
    - Bounded: always between 0.0 and 1.0
    - Intuitive: 0 distance → 100% confidence
    - Threshold-aware: adapts if you change the threshold

    Args:
        distance: Euclidean distance between two encodings
        threshold: Match threshold (None = config default)

    Returns:
        Confidence score between 0.0 and 1.0
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    if threshold <= 0:
        return 0.0

    confidence = max(0.0, 1.0 - (distance / threshold))
    return round(confidence, 4)


def is_match(
    distance: float,
    threshold: float = None
) -> bool:
    """
    Simple boolean match check from a distance value.

    Args:
        distance: Euclidean distance between two encodings
        threshold: Match threshold (None = config default)

    Returns:
        True if faces match, False otherwise
    """

    if threshold is None:
        threshold = settings.FACE_MATCH_THRESHOLD

    return distance < threshold