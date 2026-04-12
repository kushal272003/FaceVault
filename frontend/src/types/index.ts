/**
 * FaceVaultAI — TypeScript Type Definitions
 *
 * These types define the exact shape of all data structures
 * used in the frontend application. They mirror the backend's
 * Pydantic schemas to ensure type safety across the full stack.
 *
 * Why types matter:
 * - Catch data shape errors at COMPILE TIME (not runtime)
 * - IDE auto-complete for all properties
 * - Self-documenting code (types ARE the documentation)
 * - Safe refactoring (change a type → see all affected code)
 *
 * Organization:
 * 1. API Response types (what the backend sends us)
 * 2. Component prop types (what components expect)
 * 3. Application state types (what we track in state)
 * 4. Enum-like types (fixed sets of values)
 */

// ============================================
// Section 1: Enums and Constants
// ============================================

/**
 * Possible states of a processing job.
 *
 * TypeScript doesn't have true enums like Python,
 * but we can use string literal union types:
 *
 *   type JobStatus = "pending" | "processing" | "completed" | "failed"
 *
 * This means a variable of type JobStatus can ONLY be
 * one of these four strings. Any other string is a compile error.
 *
 * Why not use TypeScript's enum keyword?
 *   enum JobStatus { Pending = "pending" }
 *
 * String literal unions are preferred in modern TypeScript because:
 * - Simpler syntax
 * - Better tree-shaking (smaller bundle)
 * - Work better with JSON (no runtime overhead)
 * - Recommended by the TypeScript team
 */
export type JobStatus = "pending" | "processing" | "completed" | "failed";

/**
 * Steps in the user workflow.
 * Used to track which step the user is on and show the correct UI.
 *
 * Flow: capture → upload → processing → results
 */
export type AppStep = "capture" | "upload" | "processing" | "results";


// ============================================
// Section 2: API Response Types
// ============================================

/**
 * Response from POST /api/face/capture
 *
 * Received after the user captures their face via webcam.
 * Contains the encoding_id needed for starting a matching job.
 *
 * Example:
 * {
 *   success: true,
 *   message: "Face encoding generated successfully",
 *   face_count: 1,
 *   encoding_id: "enc_20250115_103045_a1b2c3d4"
 * }
 */
export interface FaceEncodingResponse {
    success: boolean;
    message: string;
    face_count: number;
    encoding_id: string;
}

/**
 * Response from GET /api/face/status
 *
 * Used to check if a face encoding already exists
 * (e.g., on page refresh).
 */
export interface FaceStatusResponse {
    has_encoding: boolean;
    cached_encodings: number;
    stored_encodings: number;
    reference_images: number;
    encoding_ids: string[];
}

/**
 * Information about a rejected file during upload.
 *
 * When a user uploads multiple files, some might be rejected
 * (wrong format, too large, corrupted). This type describes
 * each rejection.
 *
 * Example:
 * { filename: "document.pdf", reason: "Invalid file extension" }
 */
export interface RejectedFile {
    filename: string;
    reason: string;
}

/**
 * Response from POST /api/upload
 *
 * Summary of a batch image upload operation.
 * Tells the frontend how many files were accepted vs rejected.
 */
export interface UploadResponse {
    success: boolean;
    message: string;
    total_files: number;
    accepted_files: number;
    rejected_files: number;
    rejected_reasons: RejectedFile[];
    job_id: string;
}

/**
 * Response from GET /api/upload/status
 */
export interface UploadStatusResponse {
    has_uploads: boolean;
    files_count: number;
    total_size_mb: number;
    upload_sessions: number;
    upload_dir: string;
}

/**
 * Information about a single uploaded file.
 * Used in the file list display.
 */
export interface UploadedFileInfo {
    filename: string;
    size_bytes: number;
    size_mb: number;
    extension: string;
}

/**
 * Response from GET /api/upload/files
 */
export interface UploadFilesResponse {
    total_files: number;
    total_size_mb: number;
    files: UploadedFileInfo[];
}

/**
 * Bounding box of a detected face in an image.
 *
 * Coordinates are in pixels, relative to the image's top-left corner.
 *
 *      top (120)
 *       ┌──────────┐
 * left  │          │  right
 * (200) │   FACE   │  (380)
 *       │          │
 *       └──────────┘
 *     bottom (320)
 */
export interface FaceLocation {
    top: number;
    right: number;
    bottom: number;
    left: number;
}

/**
 * A single matched image with its confidence score.
 *
 * This is the CORE result type — each matched image produces
 * one of these objects.
 *
 * Example:
 * {
 *   filename: "vacation_photo_23.jpg",
 *   confidence: 0.85,
 *   distance: 0.35,
 *   face_location: { top: 100, right: 300, bottom: 400, left: 150 },
 *   image_url: "/results/job_xxx/vacation_photo_23.jpg"
 * }
 */
export interface MatchResult {
    filename: string;
    confidence: number;
    distance: number;
    face_location: FaceLocation;
    image_url: string;
}

/**
 * Response from GET /api/job/{id}/status
 *
 * Contains progress information for frontend polling.
 * The matches array is populated when the job completes.
 */
export interface JobStatusResponse {
    job_id: string;
    status: JobStatus;
    total_images: number;
    processed_images: number;
    matched_images: number;
    progress_percent: number;
    matches: MatchResult[];
    created_at: string;
    error_message: string | null;
}

/**
 * Summary statistics for job results.
 */
export interface ResultsSummary {
    match_rate: number;
    highest_confidence: number;
    lowest_confidence: number;
    average_confidence: number;
}

/**
 * Response from GET /api/job/{id}/results
 *
 * Full results including match details and summary statistics.
 */
export interface JobResultsResponse {
    success: boolean;
    job_id: string;
    status: string;
    total_images_processed: number;
    total_matches: number;
    matches: MatchResult[];
    summary: ResultsSummary;
}

/**
 * Response from POST /api/job/start
 */
export interface JobStartResponse {
    success: boolean;
    job_id: string;
    message: string;
    images_to_process: number;
}

/**
 * Job summary (from GET /api/job/list)
 */
export interface JobSummary {
    job_id: string;
    status: JobStatus;
    total_images: number;
    matched_images: number;
    created_at: string;
}

/**
 * Response from GET /api/job/list
 */
export interface JobListResponse {
    total_jobs: number;
    jobs: JobSummary[];
}


// ============================================
// Section 3: Component Prop Types
// ============================================

/**
 * Props for the CameraCapture component.
 *
 * In React + TypeScript, every component's props are defined
 * as an interface. This tells TypeScript EXACTLY what props
 * the component accepts.
 *
 * If a parent passes the wrong prop type:
 *   <CameraCapture onCapture={42} />
 *   // TypeScript error: number is not assignable to
 *   // (encodingId: string) => void
 */
export interface CameraCaptureProps {
    /** Called when face is successfully captured and encoded */
    onCapture: (encodingId: string) => void;

    /** Whether the component is in a loading state */
    isLoading?: boolean;

    /** Whether capture is disabled (e.g., during processing) */
    disabled?: boolean;
}

/**
 * Props for the ImageUploader component.
 */
export interface ImageUploaderProps {
    /** Called when images are successfully uploaded */
    onUpload: (response: UploadResponse) => void;

    /** Whether the component is in a loading state */
    isLoading?: boolean;

    /** Whether upload is disabled */
    disabled?: boolean;
}

/**
 * Props for the ResultGallery component.
 */
export interface ResultGalleryProps {
    /** List of matched images to display */
    matches: MatchResult[];

    /** Summary statistics */
    summary: ResultsSummary | null;

    /** Total images that were processed */
    totalProcessed: number;

    /** Base URL for loading result images */
    baseUrl: string;

    jobId: string;
}

/**
 * Props for the ConfidenceBadge component.
 *
 * Displays a colored badge showing the match confidence.
 * Green = high confidence, Yellow = medium, Red = low
 */
export interface ConfidenceBadgeProps {
    /** Confidence value between 0 and 1 */
    confidence: number;

    /** Display size variant */
    size?: "small" | "medium" | "large";
}


// ============================================
// Section 4: Application State Types
// ============================================

/**
 * Complete application state.
 *
 * This interface defines ALL state that the main App component
 * tracks. Having a single state interface makes it easy to
 * understand the entire application's data at a glance.
 *
 * Why define this?
 * Without a state type, React's useState would use 'any' for
 * complex objects, losing all type safety. With this interface,
 * every state update is type-checked.
 */
export interface AppState {
    /** Current step in the workflow */
    currentStep: AppStep;

    /** Face encoding ID (set after capture) */
    encodingId: string | null;

    /** Whether a face has been captured */
    hasFace: boolean;

    /** Number of images uploaded */
    uploadedCount: number;

    /** Current job ID (set after starting processing) */
    jobId: string | null;

    /** Current job status (updated by polling) */
    jobStatus: JobStatusResponse | null;

    /** Final match results (set when job completes) */
    results: JobResultsResponse | null;

    /** Whether any operation is in progress */
    isLoading: boolean;

    /** Error message to display (null if no error) */
    error: string | null;
}

/**
 * Initial state for the application.
 *
 * This is a VALUE, not a type. It provides the default state
 * when the app first loads.
 *
 * Why export this?
 * The App component uses it to initialize useState.
 * Having it in the types file keeps all state-related code together.
 *
 * Why 'as const'?
 * Without 'as const', TypeScript infers broad types:
 *   currentStep: string (too broad!)
 *
 * With 'as const':
 *   currentStep: "capture" (exact literal type)
 *
 * We then use satisfies to verify it matches AppState.
 */
export const initialAppState: AppState = {
    currentStep: "capture",
    encodingId: null,
    hasFace: false,
    uploadedCount: 0,
    jobId: null,
    jobStatus: null,
    results: null,
    isLoading: false,
    error: null,
};


// ============================================
// Section 5: Utility Types
// ============================================

/**
 * Generic API error response.
 *
 * When our backend returns an error, it might use either
 * FastAPI's format or our custom format. This type covers both.
 */
export interface ApiError {
    /** Our custom format */
    success?: boolean;
    message?: string;

    /** FastAPI's default format */
    detail?: string;
}

/**
 * Configuration for the API service.
 */
export interface ApiConfig {
    /** Base URL for the backend API */
    baseUrl: string;

    /** Timeout in milliseconds for API requests */
    timeout: number;
}