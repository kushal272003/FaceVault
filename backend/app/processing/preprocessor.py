
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ExifTags

from app.config import settings


# ============================================
# Section 1: Image Loading
# ============================================

def load_image(file_path: str | Path) -> np.ndarray:
   
    # Convert Path object to string (cv2.imread needs a string)
    file_path = str(file_path)

    # Check if file exists BEFORE trying to read
    # This gives a clear error instead of cv2.imread silently returning None
    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Image file not found: {file_path}"
        )

    # cv2.imread() does the heavy lifting:
    # 1. Opens the file
    # 2. Reads raw bytes
    # 3. Detects format (JPEG, PNG, etc.) from file headers
    # 4. Decodes compressed bytes into raw pixel data
    # 5. Returns a NumPy array
    #
    # cv2.IMREAD_COLOR flag means:
    # - Always return a 3-channel (BGR) image
    # - Convert grayscale images to BGR (duplicate channel 3 times)
    # - Ignore alpha channel (transparency) in PNG files
    image = cv2.imread(file_path, cv2.IMREAD_COLOR)

    # cv2.imread returns None if it can't decode the file
    # This happens with corrupted files or unsupported formats
    if image is None:
        raise ValueError(
            f"Cannot decode image file: {file_path}. "
            f"File may be corrupted or in an unsupported format."
        )

    return image


# ============================================
# Section 2: Orientation Correction (EXIF)
# ============================================

def fix_orientation(file_path: str | Path, image: np.ndarray) -> np.ndarray:
    """
    Corrects image orientation using EXIF metadata.

    THE PROBLEM:
    When you take a photo with your phone held vertically, the camera
    sensor actually captures it HORIZONTALLY (landscape). The phone
    then writes a small tag in the image file's metadata (EXIF data)
    saying "rotate this 90° when displaying."

    Photo viewer apps read this tag and display correctly.
    But OpenCV IGNORES this tag. It reads raw pixels only.

    Result: Phone photos appear rotated 90° or upside down.

    THE SOLUTION:
    We use Pillow to read the EXIF orientation tag, then physically
    rotate the pixels in the NumPy array so the image is correct
    regardless of any metadata.

    EXIF Orientation values:
    ┌─────┬──────────────────────────────┐
    │ Tag │ Meaning                      │
    ├─────┼──────────────────────────────┤
    │  1  │ Normal (no rotation needed)  │
    │  2  │ Mirrored horizontally        │
    │  3  │ Rotated 180°                 │
    │  4  │ Mirrored vertically          │
    │  5  │ Mirrored + rotated 270°      │
    │  6  │ Rotated 270° (phone upright) │
    │  7  │ Mirrored + rotated 90°       │
    │  8  │ Rotated 90°                  │
    └─────┴──────────────────────────────┘

    The most common case is 6 (phone held vertically, portrait mode).

    Args:
        file_path: Path to the original image file (to read EXIF)
        image: The loaded image as NumPy array (to rotate)

    Returns:
        Correctly oriented image as NumPy array
    """

    try:
        # Open the image with Pillow (PIL) to read metadata
        # We DON'T use Pillow for pixel processing — just for EXIF reading
        # OpenCV is much faster for actual image operations
        pil_image = Image.open(str(file_path))

        # Get the EXIF data dictionary
        # EXIF = Exchangeable Image File Format
        # It stores: camera model, date taken, GPS location, orientation, etc.
        exif_data = pil_image.getexif()

        # If no EXIF data exists (screenshots, web images), return as-is
        if not exif_data:
            return image

        # Find the orientation tag
        # EXIF tags are stored as numeric IDs, not names
        # We need to find which numeric ID corresponds to "Orientation"
        orientation_key = None
        for tag_id, tag_name in ExifTags.TAGS.items():
            if tag_name == "Orientation":
                orientation_key = tag_id
                break

        # If there's no orientation tag, return as-is
        if orientation_key is None or orientation_key not in exif_data:
            return image

        orientation = exif_data[orientation_key]

        # Apply the correct rotation based on the orientation value
        # cv2.rotate() physically moves pixels — this is NOT lossless
        # for JPEG (slight quality loss), but it's necessary for correctness

        if orientation == 2:
            # Mirrored horizontally (flip left-right)
            # 1 means "flip around y-axis" (horizontal flip)
            image = cv2.flip(image, 1)

        elif orientation == 3:
            # Rotated 180 degrees
            image = cv2.rotate(image, cv2.ROTATE_180)

        elif orientation == 4:
            # Mirrored vertically (flip top-bottom)
            # 0 means "flip around x-axis" (vertical flip)
            image = cv2.flip(image, 0)

        elif orientation == 5:
            # Mirrored horizontally + rotated 270° CCW
            image = cv2.flip(image, 1)
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        elif orientation == 6:
            # Rotated 270° CCW (equivalent to 90° clockwise)
            # This is the MOST COMMON case — phone held upright
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        elif orientation == 7:
            # Mirrored horizontally + rotated 90° CW
            image = cv2.flip(image, 1)
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

        elif orientation == 8:
            # Rotated 90° CCW
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # orientation == 1 means "normal" — no action needed

    except Exception:
        # If EXIF reading fails for ANY reason, return the original image
        # Common reasons:
        # - File format doesn't support EXIF (BMP, some PNGs)
        # - EXIF data is corrupted
        # - Pillow version incompatibility
        # We NEVER let EXIF reading crash the pipeline
        pass

    return image


# ============================================
# Section 3: Image Resizing
# ============================================

def resize_image(
    image: np.ndarray,
    max_width: int = None,
    max_height: int = None
) -> np.ndarray:
    """
    Resizes an image to fit within maximum dimensions while maintaining
    the aspect ratio.

    WHY RESIZE?
    A 12MP phone photo (4032×3024) as a NumPy array uses:
    4032 × 3024 × 3 bytes = 36,578,304 bytes ≈ 36 MB in RAM!

    Face recognition on this image takes ~2 seconds.
    After resizing to 1920×1440: ~0.3 seconds. (6x faster!)

    The face encoding quality barely changes because the face region
    is still hundreds of pixels wide — more than enough for the
    128-dimensional encoding.

    ASPECT RATIO PRESERVATION:
    We never stretch or squish the image. If the image is 4000×3000
    and max is 1920×1080:
    - Scale by width: 1920/4000 = 0.48
    - Scale by height: 1080/3000 = 0.36
    - Use the SMALLER scale (0.36) to ensure BOTH dimensions fit
    - Result: 1440×1080 (fits within 1920×1080, aspect ratio preserved)

    Args:
        image: Input image as NumPy array
        max_width: Maximum allowed width (uses config default if None)
        max_height: Maximum allowed height (uses config default if None)

    Returns:
        Resized image (or original if already small enough)
    """

    # Use config defaults if not specified
    if max_width is None:
        max_width = settings.MAX_IMAGE_WIDTH
    if max_height is None:
        max_height = settings.MAX_IMAGE_HEIGHT

    # Get current dimensions
    # image.shape returns (height, width, channels) for color images
    # Note: height comes FIRST in NumPy (row-major order)
    current_height, current_width = image.shape[:2]

    # If image is already within bounds, return as-is (no processing needed)
    if current_width <= max_width and current_height <= max_height:
        return image

    # Calculate the scaling factor
    # We need to find how much to shrink so BOTH width and height fit
    width_ratio = max_width / current_width
    height_ratio = max_height / current_height

    # Use the smaller ratio — this ensures both dimensions are within limits
    # Example: width_ratio=0.48, height_ratio=0.36
    # Using 0.36: width=4000*0.36=1440 (< 1920 ✓), height=3000*0.36=1080 (= 1080 ✓)
    # Using 0.48: width=4000*0.48=1920 (= 1920 ✓), height=3000*0.48=1440 (> 1080 ✗)
    scale = min(width_ratio, height_ratio)

    # Calculate new dimensions
    new_width = int(current_width * scale)
    new_height = int(current_height * scale)

    # Perform the resize
    # cv2.resize() uses interpolation to compute new pixel values
    #
    # cv2.INTER_AREA is the best interpolation for SHRINKING images:
    # - It averages pixels in the source area that maps to each output pixel
    # - Produces sharp results without aliasing (jagged edges)
    # - Other methods (INTER_LINEAR, INTER_CUBIC) can produce blurry results
    #   when shrinking
    #
    # For ENLARGING images, you'd use INTER_CUBIC or INTER_LANCZOS4
    resized = cv2.resize(
        image,
        (new_width, new_height),  # Note: cv2.resize takes (width, height)
        interpolation=cv2.INTER_AREA
    )

    return resized


# ============================================
# Section 4: Image Denoising
# ============================================

def denoise_image(image: np.ndarray) -> np.ndarray:
    """
    Reduces noise/grain in an image using Non-Local Means denoising.

    WHAT IS IMAGE NOISE?
    Noise is random variation in pixel brightness/color, typically caused by:
    - Low light conditions (camera cranks up ISO sensitivity)
    - Small camera sensors (phone cameras)
    - Digital zoom

    Noisy image pixels: [128, 203, 45, 189, 12, 255, 67, ...]
    Clean image pixels: [130, 130, 131, 129, 130, 131, 130, ...]
    (Notice the random jumps vs smooth gradients)

    WHY DENOISE?
    The face_recognition model generates encodings by analyzing pixel
    patterns. Noise adds random patterns that DON'T represent the actual
    face, leading to less accurate encodings.

    HOW NON-LOCAL MEANS WORKS:
    Traditional denoising blurs nearby pixels (local). This removes noise
    but also removes details (edges, texture).

    Non-Local Means is smarter:
    1. For each pixel, search the ENTIRE image for similar patches
    2. Average only the similar patches (not nearby different patches)
    3. Result: noise is removed but edges/details are PRESERVED

    It's like averaging 100 photos of the same scene — noise cancels out,
    but the actual content remains sharp.

    Parameters explained:
    - h: Filter strength (higher = more denoising, but more detail loss)
    - hForColorComponents: Same as h but for color channels
    - templateWindowSize: Size of the patch to compare (must be odd)
    - searchWindowSize: Size of the area to search for similar patches (must be odd)

    Args:
        image: Input image as NumPy array (BGR)

    Returns:
        Denoised image as NumPy array (BGR)
    """

    # cv2.fastNlMeansDenoisingColored() is optimized for color (3-channel) images
    # There's also cv2.fastNlMeansDenoising() for grayscale images
    #
    # Parameters:
    # - src: Input image
    # - h=6: Filter strength for luminance (brightness)
    #   Lower (3): Light denoising, preserves all detail
    #   Medium (6): Good balance — removes visible noise, keeps faces sharp
    #   Higher (12): Heavy denoising, starts losing fine facial features
    #
    # - hForColorComponents=6: Filter strength for color channels
    #   Usually same as h, but you could set it differently if color noise
    #   is worse than brightness noise
    #
    # - templateWindowSize=7: Size of the comparison patch (7×7 pixels)
    #   Must be odd. Larger = more context but slower
    #
    # - searchWindowSize=21: Area to search for similar patches (21×21 pixels)
    #   Must be odd. Larger = better denoising but much slower
    #   21 is the sweet spot — covers enough area without being too slow

    # cv2.fastNlMeansDenoisingColored() parameters (POSITIONAL order):
    #
    # Argument 1: src (input image)
    # Argument 2: dst (output image, None = create new)
    # Argument 3: h (filter strength for luminance) = 6
    #   Lower (3): Light denoising, preserves all detail
    #   Medium (6): Good balance — removes visible noise, keeps faces sharp
    #   Higher (12): Heavy denoising, starts losing fine facial features
    #
    # Argument 4: hForColorComponents (filter strength for color) = 6
    #   Usually same as h
    #
    # Argument 5: templateWindowSize (comparison patch size) = 7
    #   Must be odd. 7×7 pixel patches are compared
    #
    # Argument 6: searchWindowSize (search area size) = 21
    #   Must be odd. Searches 21×21 area for similar patches
    #
    # NOTE: We use POSITIONAL arguments because some OpenCV versions
    # do not accept keyword arguments for this function.
    # This is a known OpenCV Python bindings quirk.

    denoised = cv2.fastNlMeansDenoisingColored(image, None, 6, 6, 7, 21)

    return denoised


# ============================================
# Section 5: Color Space Conversion
# ============================================

def convert_bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """
    Converts an image from BGR color space to RGB color space.

    WHY IS THIS NECESSARY?

    OpenCV reads images in BGR order:
    pixel = [Blue=200, Green=100, Red=50]

    face_recognition expects RGB order:
    pixel = [Red=50, Green=100, Blue=200]

    If you pass BGR to face_recognition, it thinks:
    - Red channel = 200 (actually blue)
    - Blue channel = 50 (actually red)

    The face encoding would be WRONG because the model was trained on
    RGB images. Colors carry information about skin tone, lip color,
    eye color — all important for face recognition.

    HOW cv2.cvtColor WORKS:
    It doesn't do complex math. For BGR→RGB, it simply SWAPS channels:
    [B, G, R] → [R, G, B]

    For each pixel, it moves the first value to the third position
    and vice versa. The green channel stays in place.

    This is extremely fast — it's just memory reordering, no computation.

    Args:
        image: Input image in BGR format (from OpenCV)

    Returns:
        Image in RGB format (for face_recognition)
    """

    # cv2.COLOR_BGR2RGB is a constant that tells cvtColor which conversion to do
    # OpenCV supports hundreds of conversions:
    # BGR2GRAY, BGR2HSV, BGR2LAB, RGB2BGR, etc.
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return rgb_image


# ============================================
# Section 6: Complete Pipeline
# ============================================

def preprocess_image(
    file_path: str | Path,
    apply_denoise: bool = True
) -> np.ndarray:
    """
    Runs the COMPLETE preprocessing pipeline on a single image.

    This is the main function that other modules call. It chains
    all preprocessing steps in the correct order.

    Pipeline order matters:
    1. Load FIRST (can't process what you haven't loaded)
    2. Fix orientation SECOND (rotation changes dimensions)
    3. Resize THIRD (after orientation so dimensions are correct)
    4. Denoise FOURTH (after resize — denoising a smaller image is faster)
    5. Color convert LAST (final step before passing to face_recognition)

    Args:
        file_path: Path to the image file
        apply_denoise: Whether to apply denoising (can skip for speed)

    Returns:
        Preprocessed image as NumPy array in RGB color space,
        ready for face detection and encoding

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file can't be decoded as an image

    Usage:
        from app.processing.preprocessor import preprocess_image

        rgb_image = preprocess_image("storage/uploads/photo.jpg")
        # rgb_image is now ready for face_recognition.face_locations()
        # and face_recognition.face_encodings()
    """

    # Step 1: Load the image from disk
    # Returns: NumPy array in BGR, original resolution
    image = load_image(file_path)

    # Step 2: Fix orientation using EXIF data
    # Returns: Correctly rotated image (may change dimensions)
    image = fix_orientation(file_path, image)

    # Step 3: Resize to manageable dimensions
    # Returns: Smaller image (if original was too large)
    image = resize_image(image)

    # Step 4: Denoise (optional — can skip for faster processing)
    # Returns: Cleaner image with reduced noise
    # We make this optional because:
    # - Denoising is the SLOWEST step (~100ms per image)
    # - High-quality photos don't need it
    # - For batch processing of 1000+ images, skipping saves minutes
    if apply_denoise:
        image = denoise_image(image)

    # Step 5: Convert BGR to RGB for face_recognition library
    # Returns: Same image but with channels reordered
    rgb_image = convert_bgr_to_rgb(image)

    return rgb_image


def preprocess_reference_image(file_path: str | Path) -> np.ndarray:
    """
    Preprocesses the user's reference face image (captured from webcam).

    This is a STRICTER version of preprocessing because the reference
    image is the "ground truth" — every other image is compared against
    this, so it must be as clean as possible.

    Differences from regular preprocessing:
    - Always applies denoising (quality matters most for reference)
    - Uses the same pipeline but with explicit denoise=True

    Args:
        file_path: Path to the user's captured face image

    Returns:
        Preprocessed reference image in RGB format

    Usage:
        rgb_ref = preprocess_reference_image("storage/reference/face.jpg")
        encoding = face_recognition.face_encodings(rgb_ref)[0]
    """

    # Always denoise the reference image for best encoding quality
    return preprocess_image(file_path, apply_denoise=True)


# ============================================
# Section 7: Utility Functions
# ============================================

def get_image_dimensions(image: np.ndarray) -> dict[str, int]:
    """
    Returns the dimensions of an image as a dictionary.

    Useful for logging and debugging — quickly check if resizing worked.

    Args:
        image: NumPy array representing the image

    Returns:
        Dictionary with height, width, and channels

    Example:
        >>> get_image_dimensions(image)
        {"height": 1080, "width": 1920, "channels": 3}
    """

    # image.shape returns a tuple:
    # For color images: (height, width, channels) → e.g., (1080, 1920, 3)
    # For grayscale: (height, width) → e.g., (1080, 1920)

    if len(image.shape) == 3:
        height, width, channels = image.shape
    else:
        height, width = image.shape
        channels = 1

    return {
        "height": height,
        "width": width,
        "channels": channels
    }


def is_image_too_dark(image: np.ndarray, threshold: float = 40.0) -> bool:
    """
    Checks if an image is too dark for reliable face detection.

    Very dark images often produce no face detections or inaccurate
    encodings. This function warns the user.

    How it works:
    1. Convert image to grayscale (single brightness channel)
    2. Calculate the MEAN brightness (0 = black, 255 = white)
    3. If mean < threshold, the image is too dark

    Args:
        image: Input image as NumPy array (BGR or RGB)
        threshold: Minimum acceptable mean brightness (0-255)

    Returns:
        True if the image is too dark, False if it's OK

    Example:
        >>> is_image_too_dark(dark_photo)
        True  # Average brightness is below 40
    """

    # Convert to grayscale to get a single brightness value per pixel
    # If already grayscale (2D array), skip conversion
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # np.mean() calculates the average of all pixel values
    # For a 1080×1920 grayscale image, this averages 2,073,600 numbers
    mean_brightness = np.mean(gray)

    return mean_brightness < threshold


def is_image_too_bright(image: np.ndarray, threshold: float = 240.0) -> bool:
    """
    Checks if an image is too bright (overexposed) for reliable face detection.

    Overexposed images wash out facial features, making face detection
    and encoding less reliable.

    Args:
        image: Input image as NumPy array (BGR or RGB)
        threshold: Maximum acceptable mean brightness (0-255)

    Returns:
        True if the image is too bright, False if it's OK
    """

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    mean_brightness = np.mean(gray)

    return mean_brightness > threshold