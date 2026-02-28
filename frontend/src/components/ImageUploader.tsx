/**
 * FaceVaultAI — Image Uploader Component
 *
 * Provides drag-and-drop and file picker functionality
 * for uploading multiple images.
 *
 * Features:
 * - Drag & drop zone with visual feedback
 * - File picker button (click to browse)
 * - Selected files preview list
 * - Upload progress bar
 * - Accepted/rejected file summary
 * - File size display
 */

import { useState, useRef, useCallback } from 'react';
import { ImageUploaderProps, UploadResponse } from '../types';
import { uploadImages } from '../services/api';


function ImageUploader({ onUpload, isLoading = false, disabled = false }: ImageUploaderProps) {

    // ============================================
    // State
    // ============================================

    /**
     * selectedFiles: Files chosen by the user but NOT yet uploaded.
     * These are File objects from the browser's file input or drag-drop.
     */
    const [selectedFiles, setSelectedFiles] = useState<File[]>([]);

    /**
     * isDragOver: Whether files are being dragged over the drop zone.
     * Used for visual feedback (highlight the drop zone).
     */
    const [isDragOver, setIsDragOver] = useState<boolean>(false);

    /**
     * isUploading: Whether files are currently being sent to the backend.
     */
    const [isUploading, setIsUploading] = useState<boolean>(false);

    /**
     * uploadProgress: Upload progress percentage (0-100).
     * Updated by axios onUploadProgress callback.
     */
    const [uploadProgress, setUploadProgress] = useState<number>(0);

    /**
     * uploadResult: The response from the backend after upload.
     * Shows accepted/rejected counts.
     */
    const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);

    /**
     * error: Error message to display.
     */
    const [error, setError] = useState<string | null>(null);

    /**
     * fileInputRef: Reference to the hidden <input type="file"> element.
     * We hide the ugly default file input and trigger it via our
     * custom button: fileInputRef.current.click()
     */
    const fileInputRef = useRef<HTMLInputElement>(null);

    // ============================================
    // File Selection Handlers
    // ============================================

    /**
     * handleFileSelect — Called when user selects files via file picker.
     *
     * The <input type="file" multiple> gives us a FileList.
     * We convert it to an array and merge with existing selection.
     */
    const handleFileSelect = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
        const files = event.target.files;
        if (!files || files.length === 0) return;

        // Convert FileList to Array
        // FileList is NOT a real array — it doesn't have .map(), .filter(), etc.
        // Array.from() converts it to a proper array
        const newFiles = Array.from(files);

        // Add to existing selection (don't replace)
        setSelectedFiles(prev => [...prev, ...newFiles]);

        // Reset the input value so the same file can be selected again
        // Without this, selecting the same file twice does nothing
        // (browser thinks nothing changed)
        event.target.value = '';

        // Clear previous results
        setUploadResult(null);
        setError(null);
    }, []);

    /**
     * handleDrop — Called when user drops files onto the drop zone.
     *
     * event.dataTransfer contains the dropped files.
     * We filter to only include image files.
     */
    const handleDrop = useCallback((event: React.DragEvent<HTMLDivElement>) => {
        // Prevent browser from opening the file
        event.preventDefault();
        event.stopPropagation();

        setIsDragOver(false);

        // Get dropped files
        const files = event.dataTransfer.files;
        if (!files || files.length === 0) return;

        // Convert to array and filter for image files only
        const imageFiles = Array.from(files).filter(file => {
            // Check MIME type (more reliable than extension for drag-drop)
            // file.type is like "image/jpeg", "image/png", etc.
            return file.type.startsWith('image/');
        });

        if (imageFiles.length === 0) {
            setError('No valid image files found. Please drop image files (JPG, PNG, etc.).');
            return;
        }

        // Add to existing selection
        setSelectedFiles(prev => [...prev, ...imageFiles]);

        // Clear previous results
        setUploadResult(null);
        setError(null);
    }, []);

    /**
     * handleDragOver — Must prevent default to allow drop.
     *
     * If you don't call preventDefault() on dragover,
     * the browser will NOT fire the drop event!
     * This is the #1 drag-and-drop gotcha.
     */
    const handleDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        event.stopPropagation();
        setIsDragOver(true);
    }, []);

    /**
     * handleDragLeave — Remove visual highlight when drag leaves zone.
     */
    const handleDragLeave = useCallback((event: React.DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        event.stopPropagation();
        setIsDragOver(false);
    }, []);

    /**
     * openFilePicker — Programmatically opens the file picker dialog.
     *
     * We have a hidden <input type="file"> and a pretty button.
     * When the user clicks the button, we trigger the hidden input.
     */
    const openFilePicker = useCallback(() => {
        fileInputRef.current?.click();
    }, []);

    /**
     * removeFile — Removes a single file from the selection.
     *
     * Users can click X next to a file to remove it before uploading.
     */
    const removeFile = useCallback((index: number) => {
        setSelectedFiles(prev => prev.filter((_, i) => i !== index));
    }, []);

    /**
     * clearFiles — Removes all selected files.
     */
    const clearFiles = useCallback(() => {
        setSelectedFiles([]);
        setUploadResult(null);
        setError(null);
        setUploadProgress(0);
    }, []);

    // ============================================
    // Upload Handler
    // ============================================

    /**
     * handleUpload — Sends selected files to the backend.
     *
     * Uses the uploadImages function from our API service,
     * which sends all files as multipart/form-data with
     * progress tracking.
     */
    const handleUpload = useCallback(async () => {
        if (selectedFiles.length === 0) {
            setError('No files selected. Please select or drop images first.');
            return;
        }

        setIsUploading(true);
        setUploadProgress(0);
        setError(null);
        setUploadResult(null);

        try {
            // Call our API service function with progress callback
            const result = await uploadImages(
                selectedFiles,
                (percent) => {
                    setUploadProgress(percent);
                }
            );

            setUploadResult(result);

            if (result.success) {
                // Notify parent component
                onUpload(result);

                // Clear selection after successful upload
                setSelectedFiles([]);
            } else {
                setError(result.message);
            }
        } catch (err) {
            const message = err instanceof Error
                ? err.message
                : 'Upload failed. Please try again.';
            setError(message);
        } finally {
            setIsUploading(false);
        }
    }, [selectedFiles, onUpload]);

    // ============================================
    // Utility Functions
    // ============================================

    /**
     * formatFileSize — Converts bytes to human-readable size.
     */
    function formatFileSize(bytes: number): string {
        if (bytes === 0) return '0 B';
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    }

    /**
     * getTotalSize — Calculates total size of all selected files.
     */
    function getTotalSize(): number {
        return selectedFiles.reduce((total, file) => total + file.size, 0);
    }

    // ============================================
    // Derived State
    // ============================================

    const isButtonDisabled = disabled || isLoading || isUploading;
    const hasFiles = selectedFiles.length > 0;
    const hasResult = uploadResult !== null;

    // ============================================
    // Render
    // ============================================

    return (
        <div style={{
            maxWidth: '640px',
            margin: '0 auto',
            padding: '20px',
        }}>
            <h2 style={{ fontSize: '24px', marginBottom: '8px', color: '#1a1a2e', textAlign: 'center' }}>
                📁 Upload Your Images
            </h2>
            <p style={{ fontSize: '14px', color: '#666', marginBottom: '20px', textAlign: 'center' }}>
                Select or drag images to find matching faces
            </p>

            {/* ─── Drop Zone ─────────────────────────────── */}
            <div
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onClick={openFilePicker}
                style={{
                    border: `3px dashed ${isDragOver ? '#3b82f6' : '#d1d5db'}`,
                    borderRadius: '12px',
                    padding: '40px 20px',
                    textAlign: 'center',
                    cursor: 'pointer',
                    backgroundColor: isDragOver ? '#eff6ff' : '#f9fafb',
                    transition: 'all 0.2s ease',
                    marginBottom: '20px',
                }}
            >
                <span style={{ fontSize: '48px', display: 'block', marginBottom: '12px' }}>
                    {isDragOver ? '📥' : '📂'}
                </span>
                <p style={{ fontSize: '16px', color: '#374151', marginBottom: '8px', fontWeight: 'bold' }}>
                    {isDragOver ? 'Drop images here!' : 'Drag & drop images here'}
                </p>
                <p style={{ fontSize: '14px', color: '#6b7280', marginBottom: '4px' }}>
                    or click to browse files
                </p>
                <p style={{ fontSize: '12px', color: '#9ca3af' }}>
                    Supported: JPG, JPEG, PNG, BMP, WebP — Max 10MB per file
                </p>
            </div>

            {/* Hidden file input */}
            <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="image/jpeg,image/png,image/bmp,image/webp"
                onChange={handleFileSelect}
                style={{ display: 'none' }}
            />

            {/* ─── Selected Files List ───────────────────── */}
            {hasFiles && (
                <div style={{
                    backgroundColor: '#f9fafb',
                    borderRadius: '8px',
                    padding: '16px',
                    marginBottom: '16px',
                    border: '1px solid #e5e7eb',
                }}>
                    <div style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginBottom: '12px',
                    }}>
                        <span style={{ fontWeight: 'bold', color: '#374151' }}>
                            Selected Files ({selectedFiles.length})
                        </span>
                        <span style={{ fontSize: '14px', color: '#6b7280' }}>
                            Total: {formatFileSize(getTotalSize())}
                        </span>
                    </div>

                    {/* File list with scroll */}
                    <div style={{
                        maxHeight: '200px',
                        overflowY: 'auto',
                    }}>
                        {selectedFiles.map((file, index) => (
                            <div
                                key={`${file.name}-${index}`}
                                style={{
                                    display: 'flex',
                                    justifyContent: 'space-between',
                                    alignItems: 'center',
                                    padding: '8px 12px',
                                    backgroundColor: index % 2 === 0 ? '#ffffff' : '#f3f4f6',
                                    borderRadius: '4px',
                                    marginBottom: '4px',
                                }}
                            >
                                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flex: 1, overflow: 'hidden' }}>
                                    <span>🖼️</span>
                                    <span style={{
                                        fontSize: '14px',
                                        color: '#374151',
                                        overflow: 'hidden',
                                        textOverflow: 'ellipsis',
                                        whiteSpace: 'nowrap',
                                    }}>
                                        {file.name}
                                    </span>
                                </div>
                                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexShrink: 0 }}>
                                    <span style={{ fontSize: '12px', color: '#9ca3af' }}>
                                        {formatFileSize(file.size)}
                                    </span>
                                    <button
                                        onClick={(e) => {
                                            e.stopPropagation();
                                            removeFile(index);
                                        }}
                                        style={{
                                            background: 'none',
                                            border: 'none',
                                            cursor: 'pointer',
                                            fontSize: '16px',
                                            padding: '2px 6px',
                                            borderRadius: '4px',
                                            color: '#ef4444',
                                        }}
                                        title="Remove file"
                                    >
                                        ✕
                                    </button>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            )}

            {/* ─── Upload Progress Bar ───────────────────── */}
            {isUploading && (
                <div style={{ marginBottom: '16px' }}>
                    <div style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        marginBottom: '6px',
                    }}>
                        <span style={{ fontSize: '14px', color: '#374151', fontWeight: 'bold' }}>
                            Uploading...
                        </span>
                        <span style={{ fontSize: '14px', color: '#3b82f6', fontWeight: 'bold' }}>
                            {uploadProgress}%
                        </span>
                    </div>
                    <div style={{
                        width: '100%',
                        height: '12px',
                        backgroundColor: '#e5e7eb',
                        borderRadius: '6px',
                        overflow: 'hidden',
                    }}>
                        <div style={{
                            width: `${uploadProgress}%`,
                            height: '100%',
                            backgroundColor: '#3b82f6',
                            borderRadius: '6px',
                            transition: 'width 0.3s ease',
                        }} />
                    </div>
                </div>
            )}

            {/* ─── Error Message ──────────────────────────── */}
            {error && (
                <div style={{
                    backgroundColor: '#fee2e2',
                    color: '#dc2626',
                    padding: '12px 16px',
                    borderRadius: '8px',
                    marginBottom: '16px',
                    fontSize: '14px',
                    textAlign: 'left',
                }}>
                    {error}
                </div>
            )}

            {/* ─── Upload Result ──────────────────────────── */}
            {hasResult && (
                <div style={{
                    backgroundColor: uploadResult!.success ? '#dcfce7' : '#fee2e2',
                    color: uploadResult!.success ? '#16a34a' : '#dc2626',
                    padding: '12px 16px',
                    borderRadius: '8px',
                    marginBottom: '16px',
                    fontSize: '14px',
                    textAlign: 'left',
                }}>
                    <p style={{ fontWeight: 'bold', marginBottom: '4px' }}>
                        {uploadResult!.message}
                    </p>
                    <p>
                        ✅ Accepted: {uploadResult!.accepted_files} &nbsp;|&nbsp;
                        ❌ Rejected: {uploadResult!.rejected_files} &nbsp;|&nbsp;
                        📁 Total: {uploadResult!.total_files}
                    </p>

                    {/* Show rejected file reasons */}
                    {uploadResult!.rejected_reasons.length > 0 && (
                        <div style={{ marginTop: '8px' }}>
                            <p style={{ fontWeight: 'bold', fontSize: '13px' }}>Rejected files:</p>
                            {uploadResult!.rejected_reasons.map((r, i) => (
                                <p key={i} style={{ fontSize: '12px', marginLeft: '12px', color: '#991b1b' }}>
                                    • {r.filename}: {r.reason}
                                </p>
                            ))}
                        </div>
                    )}
                </div>
            )}

            {/* ─── Action Buttons ────────────────────────── */}
            <div style={{
                display: 'flex',
                gap: '12px',
                justifyContent: 'center',
                flexWrap: 'wrap',
            }}>
                {/* Upload Button */}
                {hasFiles && !isUploading && (
                    <button
                        onClick={handleUpload}
                        disabled={isButtonDisabled}
                        style={{
                            padding: '14px 32px',
                            fontSize: '16px',
                            fontWeight: 'bold',
                            border: 'none',
                            borderRadius: '8px',
                            cursor: isButtonDisabled ? 'not-allowed' : 'pointer',
                            backgroundColor: '#3b82f6',
                            color: 'white',
                            opacity: isButtonDisabled ? 0.5 : 1,
                        }}
                    >
                        📤 Upload {selectedFiles.length} Image{selectedFiles.length !== 1 ? 's' : ''}
                    </button>
                )}

                {/* Add More Button */}
                {hasFiles && !isUploading && (
                    <button
                        onClick={openFilePicker}
                        disabled={isButtonDisabled}
                        style={{
                            padding: '12px 24px',
                            fontSize: '16px',
                            fontWeight: 'bold',
                            border: '2px solid #3b82f6',
                            borderRadius: '8px',
                            cursor: isButtonDisabled ? 'not-allowed' : 'pointer',
                            backgroundColor: 'white',
                            color: '#3b82f6',
                            opacity: isButtonDisabled ? 0.5 : 1,
                        }}
                    >
                        ➕ Add More
                    </button>
                )}

                {/* Clear Button */}
                {(hasFiles || hasResult) && !isUploading && (
                    <button
                        onClick={clearFiles}
                        style={{
                            padding: '12px 24px',
                            fontSize: '16px',
                            fontWeight: 'bold',
                            border: 'none',
                            borderRadius: '8px',
                            cursor: 'pointer',
                            backgroundColor: '#6b7280',
                            color: 'white',
                        }}
                    >
                        ❌ Clear
                    </button>
                )}
            </div>
        </div>
    );
}

export default ImageUploader;