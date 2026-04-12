/**
 * FaceVaultAI — API Service Module
 *
 * Centralized module for ALL backend API communication.
 * Every component imports functions from this file to talk
 * to the backend. No direct axios/fetch calls in components.
 *
 * Architecture:
 *   Component → api.ts function → axios instance → Backend
 *   Component ← typed response ← api.ts function ← Backend
 *
 * Features:
 * - Single axios instance with shared configuration
 * - Typed request/response for every endpoint
 * - Centralized error handling
 * - Upload progress tracking
 * - Request timeout management
 *
 * Usage:
 *   import { captureFace, uploadImages, startJob } from '../services/api';
 *
 *   const result = await captureFace(imageBlob);
 *   const uploadResult = await uploadImages(fileList);
 *   const jobResult = await startJob(encodingId);
 */

import axios, { AxiosInstance, AxiosError, AxiosProgressEvent } from 'axios';
import {
    FaceEncodingResponse,
    FaceStatusResponse,
    UploadResponse,
    UploadStatusResponse,
    UploadFilesResponse,
    JobStartResponse,
    JobStatusResponse,
    JobResultsResponse,
    JobListResponse,
    ApiError,
} from '../types';


// ============================================
// Section 1: Axios Instance Configuration
// ============================================

/**
 * Base URL for the backend API.
 *
 * In development: http://localhost:8000
 * In production: This would come from environment variables
 *
 * import.meta.env.VITE_API_URL is Vite's way of reading
 * environment variables. Variables must start with VITE_
 * to be exposed to the frontend code.
 *
 * Fallback to localhost:8000 if not set.
 */
const API_BASE_URL: string =
    import.meta.env.VITE_API_URL || 'http://localhost:8000';

/**
 * Create a configured Axios instance.
 *
 * axios.create() creates a NEW axios instance with custom defaults.
 * All requests made through this instance inherit these settings.
 *
 * Why create an instance instead of using axios directly?
 *   axios.get(...)          → Uses global defaults (shared with ALL libraries)
 *   apiClient.get(...)      → Uses OUR custom defaults (isolated)
 *
 * If another library also uses axios with different settings,
 * the global defaults could conflict. Our instance is isolated.
 */
const apiClient: AxiosInstance = axios.create({
    baseURL: API_BASE_URL,
    timeout: 120000,
    headers: {
        'Accept': 'application/json',
    },
});


// ============================================
// Section 2: Error Handling
// ============================================

/**
 * Extracts a human-readable error message from an Axios error.
 *
 * Axios errors can come from different sources:
 * 1. Backend returned an error response (4xx, 5xx)
 * 2. Network error (server unreachable, DNS failure)
 * 3. Request timeout
 * 4. Request was cancelled
 *
 * Each source has a different error structure. This function
 * normalizes all of them into a single readable string.
 *
 * @param error - The caught error (could be AxiosError or anything)
 * @returns Human-readable error message
 */
function extractErrorMessage(error: unknown): string {
    // Case 1: Axios error (has response, request, etc.)
    if (axios.isAxiosError(error)) {
        const axiosError = error as AxiosError<ApiError>;

        // Sub-case 1a: Server responded with an error (4xx, 5xx)
        if (axiosError.response) {
            const data = axiosError.response.data;

            // Our custom error format: { message: "..." }
            if (data && typeof data === 'object') {
                if ('message' in data && data.message) {
                    return data.message;
                }
                // FastAPI default format: { detail: "..." }
                if ('detail' in data && data.detail) {
                    return typeof data.detail === 'string'
                        ? data.detail
                        : JSON.stringify(data.detail);
                }
            }

            // Fallback: use HTTP status text
            return `Server error: ${axiosError.response.status} ${axiosError.response.statusText}`;
        }

        // Sub-case 1b: Network error (no response received)
        if (axiosError.request) {
            return 'Cannot connect to server. Please check if the backend is running.';
        }

        // Sub-case 1c: Request setup error
        return `Request error: ${axiosError.message}`;
    }

    // Case 2: Regular JavaScript error
    if (error instanceof Error) {
        return error.message;
    }

    // Case 3: Unknown error type
    return 'An unexpected error occurred. Please try again.';
}


// ============================================
// Section 3: Face Capture API
// ============================================

/**
 * Captures a face image and generates a face encoding.
 *
 * Sends the image to POST /api/face/capture as multipart form data.
 *
 * How FormData works:
 *   FormData is the browser's way of constructing multipart/form-data
 *   request bodies. It's the same format used by HTML <form> elements
 *   with file inputs.
 *
 *   formData.append("file", blob, "filename.jpg")
 *   - "file": The form field name (must match backend parameter name)
 *   - blob: The actual file data (Blob or File object)
 *   - "filename.jpg": The filename to send with the upload
 *
 * Why Blob, not File?
 *   When capturing from webcam, we get a Blob (Binary Large Object).
 *   A Blob is raw binary data. A File extends Blob with a filename.
 *   FormData.append() accepts both.
 *
 * @param imageBlob - The captured face image as a Blob
 * @param filename - Optional filename (default: "capture.jpg")
 * @returns Promise resolving to FaceEncodingResponse
 * @throws Error with human-readable message if capture fails
 */
export async function captureFace(
    imageBlob: Blob,
    filename: string = 'capture.jpg'
): Promise<FaceEncodingResponse> {
    try {
        // Create FormData to send the image as multipart/form-data
        const formData = new FormData();

        // "file" MUST match the backend parameter name:
        // async def capture_face(file: UploadFile = File(...))
        //                        ^^^^
        formData.append('file', imageBlob, filename);

        // Send POST request
        // When sending FormData, axios automatically sets
        // Content-Type: multipart/form-data with the correct boundary
        // Do NOT set Content-Type manually — axios handles it!
        const response = await apiClient.post<FaceEncodingResponse>(
            '/api/face/capture',
            formData
        );

        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Checks the current status of the face service.
 *
 * Used on page load to check if a face has already been captured.
 *
 * @returns Promise resolving to FaceStatusResponse
 */
export async function getFaceStatus(): Promise<FaceStatusResponse> {
    try {
        const response = await apiClient.get<FaceStatusResponse>(
            '/api/face/status'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Clears all face data (encodings and reference images).
 *
 * Called when the user wants to recapture their face.
 *
 * @returns Promise resolving to success response
 */
export async function clearFaceData(): Promise<{ success: boolean; message: string }> {
    try {
        const response = await apiClient.delete<{ success: boolean; message: string }>(
            '/api/face/clear'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}


// ============================================
// Section 4: Image Upload API
// ============================================

/**
 * Uploads multiple images for face matching.
 *
 * Sends all files in a single POST request as multipart form data.
 * Each file is appended with the same field name "files" — this is
 * how HTTP multipart handles multiple files in one field.
 *
 * Progress tracking:
 *   The onProgress callback receives upload progress updates.
 *   This is used to show a progress bar during upload.
 *
 *   Axios internally uses XMLHttpRequest's upload.onprogress event
 *   to track how many bytes have been sent to the server.
 *
 * @param files - Array of File objects from file input or drag-and-drop
 * @param onProgress - Optional callback for upload progress (0-100)
 * @returns Promise resolving to UploadResponse
 * @throws Error with human-readable message if upload fails
 */
export async function uploadImages(
    files: File[],
    onProgress?: (percent: number) => void
): Promise<UploadResponse> {
    try {
        // Create FormData with all files
        const formData = new FormData();

        // Append each file with the SAME field name "files"
        // This creates multiple form parts all named "files":
        //
        // ------boundary
        // Content-Disposition: form-data; name="files"; filename="a.jpg"
        // [data]
        // ------boundary
        // Content-Disposition: form-data; name="files"; filename="b.jpg"
        // [data]
        //
        // Backend receives: files: list[UploadFile]
        for (const file of files) {
            formData.append('files', file);
        }

        // Send POST request with progress tracking
        const response = await apiClient.post<UploadResponse>(
            '/api/upload',
            formData,
            {
                // Track upload progress
                onUploadProgress: (progressEvent: AxiosProgressEvent) => {
                    if (onProgress && progressEvent.total) {
                        // Calculate percentage: (loaded / total) * 100
                        const percent = Math.round(
                            (progressEvent.loaded * 100) / progressEvent.total
                        );
                        onProgress(percent);
                    }
                },
                // Longer timeout for large uploads
                // 50 files × 5MB each = 250MB could take a while
                timeout: 300000, // 5 minutes
            }
        );

        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Gets the current upload service status.
 *
 * @returns Promise resolving to UploadStatusResponse
 */
export async function getUploadStatus(): Promise<UploadStatusResponse> {
    try {
        const response = await apiClient.get<UploadStatusResponse>(
            '/api/upload/status'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Lists all currently uploaded files.
 *
 * @returns Promise resolving to UploadFilesResponse
 */
export async function getUploadedFiles(): Promise<UploadFilesResponse> {
    try {
        const response = await apiClient.get<UploadFilesResponse>(
            '/api/upload/files'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Clears all uploaded files.
 *
 * @returns Promise resolving to success response
 */
export async function clearUploads(): Promise<{ success: boolean; message: string }> {
    try {
        const response = await apiClient.delete<{ success: boolean; message: string }>(
            '/api/upload/clear'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}


// ============================================
// Section 5: Job Processing API
// ============================================

/**
 * Starts a face matching job.
 *
 * Sends the encoding_id to the backend, which begins processing
 * all uploaded images through the AI pipeline.
 *
 * The backend processes synchronously (for our project), but in
 * production it would be async with a message queue.
 *
 * @param encodingId - The face encoding ID from the capture step
 * @returns Promise resolving to JobStartResponse
 * @throws Error with human-readable message if job start fails
 */
export async function startJob(
    encodingId: string
): Promise<JobStartResponse> {
    try {
        const response = await apiClient.post<JobStartResponse>(
            '/api/job/start',
            { encoding_id: encodingId }
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Gets the current status of a processing job.
 *
 * This function is called REPEATEDLY by the polling loop.
 * It must be lightweight and fast.
 *
 * Polling pattern in the component:
 *   const poll = async () => {
 *       const status = await getJobStatus(jobId);
 *       updateUI(status);
 *       if (status.status !== "completed" && status.status !== "failed") {
 *           setTimeout(poll, 2000);  // Poll again in 2 seconds
 *       }
 *   };
 *
 * @param jobId - The unique job identifier
 * @returns Promise resolving to JobStatusResponse
 * @throws Error with human-readable message if status check fails
 */
export async function getJobStatus(
    jobId: string
): Promise<JobStatusResponse> {
    try {
        const response = await apiClient.get<JobStatusResponse>(
            `/api/job/${jobId}/status`
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Gets the detailed results of a completed job.
 *
 * Called ONCE after the status endpoint reports "completed".
 * Returns all match results with confidence scores and image URLs.
 *
 * @param jobId - The unique job identifier
 * @returns Promise resolving to JobResultsResponse
 * @throws Error with human-readable message if results retrieval fails
 */
export async function getJobResults(
    jobId: string
): Promise<JobResultsResponse> {
    try {
        const response = await apiClient.get<JobResultsResponse>(
            `/api/job/${jobId}/results`
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Lists all processing jobs.
 *
 * @returns Promise resolving to JobListResponse
 */
export async function listJobs(): Promise<JobListResponse> {
    try {
        const response = await apiClient.get<JobListResponse>(
            '/api/job/list'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Deletes a specific job and its results.
 *
 * @param jobId - The unique job identifier
 * @returns Promise resolving to success response
 */
export async function deleteJob(
    jobId: string
): Promise<{ success: boolean; message: string }> {
    try {
        const response = await apiClient.delete<{ success: boolean; message: string }>(
            `/api/job/${jobId}`
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}

/**
 * Clears all jobs and their results.
 *
 * @returns Promise resolving to success response
 */
export async function clearAllJobs(): Promise<{ success: boolean; message: string }> {
    try {
        const response = await apiClient.delete<{ success: boolean; message: string }>(
            '/api/job/clear'
        );
        return response.data;
    } catch (error) {
        throw new Error(extractErrorMessage(error));
    }
}


// ============================================
// Section 6: Utility Functions
// ============================================

/**
 * Constructs the full URL for a result image.
 *
 * The backend returns relative URLs like "/results/job_xxx/photo.jpg".
 * The frontend needs the full URL to load the image in an <img> tag.
 *
 * @param relativePath - Relative URL path from the backend
 * @returns Full URL to the image
 *
 * @example
 *   getResultImageUrl("/results/job_abc/photo.jpg")
 *   // Returns: "http://localhost:8000/results/job_abc/photo.jpg"
 */
export function getResultImageUrl(relativePath: string): string {
    // Remove leading slash if present to avoid double slashes
    const cleanPath = relativePath.startsWith('/')
        ? relativePath.slice(1)
        : relativePath;

    return `${API_BASE_URL}/${cleanPath}`;
}

/**
 * Returns the base URL of the API.
 *
 * Used by components that need to construct URLs manually
 * (e.g., for image sources).
 *
 * @returns The API base URL string
 */
export function getApiBaseUrl(): string {
    return API_BASE_URL;
}

/**
 * Downloads the ZIP file of matched images.
 * This triggers a browser download directly.
 */
export function getDownloadUrl(jobId: string): string {
    return `${API_BASE_URL}/api/job/${jobId}/download`;
}