import { useState, useRef, useEffect, useCallback } from 'react';
import { CameraCaptureProps } from '../types';
import { captureFace } from '../services/api';

function CameraCapture({ onCapture, isLoading = false, disabled = false }: CameraCaptureProps) {

    const [isCameraActive, setIsCameraActive] = useState<boolean>(false);
    const [capturedImage, setCapturedImage] = useState<string | null>(null);
    const [isProcessing, setIsProcessing] = useState<boolean>(false);
    const [error, setError] = useState<string | null>(null);
    const [statusMessage, setStatusMessage] = useState<string | null>(null);

    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const streamRef = useRef<MediaStream | null>(null);

    const startCamera = useCallback(async () => {
        setError(null);
        setStatusMessage(null);
        setCapturedImage(null);

        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: true,
                audio: false,
            });

            streamRef.current = stream;

            const video = videoRef.current;
            if (!video) {
                setError('Video element not ready. Please try again.');
                return;
            }

            video.srcObject = stream;

            await new Promise<void>((resolve) => {
                video.onloadedmetadata = () => {
                    resolve();
                };
                setTimeout(() => resolve(), 5000);
            });

            await video.play();

            setIsCameraActive(true);
            setStatusMessage('Camera is ready. Position your face and click Capture.');

        } catch (err) {
            const errorMessage = getCameraErrorMessage(err);
            setError(errorMessage);
            setIsCameraActive(false);

            if (streamRef.current) {
                streamRef.current.getTracks().forEach(t => t.stop());
                streamRef.current = null;
            }
        }
    }, []);

    const stopCamera = useCallback(() => {
        if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => {
                track.stop();
            });
            streamRef.current = null;
        }

        if (videoRef.current) {
            videoRef.current.srcObject = null;
        }

        setIsCameraActive(false);
    }, []);

    const captureFrame = useCallback(async () => {
        if (!videoRef.current || !canvasRef.current) {
            setError('Camera not ready. Please try again.');
            return;
        }

        const video = videoRef.current;
        const canvas = canvasRef.current;

        if (video.videoWidth === 0 || video.videoHeight === 0) {
            setError('Camera not ready yet. Please wait a moment and try again.');
            return;
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext('2d');
        if (!context) {
            setError('Cannot create canvas context.');
            return;
        }

        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
        setCapturedImage(dataUrl);

        stopCamera();

        canvas.toBlob(
            async (blob) => {
                if (!blob) {
                    setError('Failed to capture image. Please try again.');
                    return;
                }
                await sendToBackend(blob);
            },
            'image/jpeg',
            0.9
        );
    }, [stopCamera]);

    const sendToBackend = async (blob: Blob) => {
        setIsProcessing(true);
        setError(null);
        setStatusMessage('Processing face...');

        try {
            const result = await captureFace(blob, 'webcam_capture.jpg');

            if (result.success) {
                setStatusMessage(
                    `✅ Face captured successfully! ` +
                    `Detected ${result.face_count} face(s).`
                );
                onCapture(result.encoding_id);
            } else {
                setError(result.message);
                setCapturedImage(null);
            }
        } catch (err) {
            const message = err instanceof Error
                ? err.message
                : 'Failed to process face. Please try again.';
            setError(message);
            setCapturedImage(null);
        } finally {
            setIsProcessing(false);
        }
    };

    const retake = useCallback(() => {
        setCapturedImage(null);
        setError(null);
        setStatusMessage(null);
        startCamera();
    }, [startCamera]);

    useEffect(() => {
        return () => {
            stopCamera();
        };
    }, [stopCamera]);

    function getCameraErrorMessage(err: unknown): string {
        if (err instanceof DOMException) {
            switch (err.name) {
                case 'NotAllowedError':
                    return '📷 Camera permission denied. Please allow camera access and refresh.';
                case 'NotFoundError':
                    return '📷 No camera found. Please connect a webcam.';
                case 'NotReadableError':
                    return '📷 Camera is in use by another app. Close other apps and retry.';
                default:
                    return `📷 Camera error: ${err.message}`;
            }
        }
        if (err instanceof Error) {
            return `📷 Camera error: ${err.message}`;
        }
        return '📷 An unknown camera error occurred.';
    }

    const isButtonDisabled = disabled || isLoading || isProcessing;

    return (
        <div style={{
            maxWidth: '640px',
            margin: '0 auto',
            padding: '20px',
            textAlign: 'center',
        }}>
            <h2 style={{ fontSize: '24px', marginBottom: '8px', color: '#1a1a2e' }}>
                📸 Capture Your Face
            </h2>
            <p style={{ fontSize: '14px', color: '#666', marginBottom: '20px' }}>
                Position your face clearly in the frame and click Capture
            </p>

            {/* ─── Preview Area ─────────────────────────── */}
            <div style={{
                width: '100%',
                maxWidth: '480px',
                height: '360px',
                backgroundColor: '#1a1a2e',
                margin: '0 auto 20px',
                borderRadius: '12px',
                overflow: 'hidden',
                border: '2px solid #333',
                position: 'relative',
            }}>
                {/* Video is ALWAYS in DOM, hidden when not active */}
                <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    style={{
                        width: '100%',
                        height: '100%',
                        objectFit: 'cover',
                        display: isCameraActive && !capturedImage ? 'block' : 'none',
                    }}
                />

                {/* Captured image preview */}
                {capturedImage && (
                    <img
                        src={capturedImage}
                        alt="Captured face"
                        style={{
                            width: '100%',
                            height: '100%',
                            objectFit: 'cover',
                        }}
                    />
                )}

                {/* Placeholder when camera is off */}
                {!isCameraActive && !capturedImage && (
                    <div style={{
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        justifyContent: 'center',
                        height: '100%',
                        color: '#666',
                    }}>
                        <span style={{ fontSize: '48px', marginBottom: '10px' }}>📷</span>
                        <p>Click "Start Camera" to begin</p>
                    </div>
                )}

                {/* Hidden canvas for frame capture */}
                <canvas ref={canvasRef} style={{ display: 'none' }} />
            </div>

            {/* ─── Status Messages ───────────────────────── */}
            {error && (
                <div style={{
                    backgroundColor: '#fee2e2',
                    color: '#dc2626',
                    padding: '12px 16px',
                    borderRadius: '8px',
                    marginBottom: '16px',
                    fontSize: '14px',
                    textAlign: 'left',
                    maxWidth: '480px',
                    margin: '0 auto 16px',
                }}>
                    {error}
                </div>
            )}

            {statusMessage && !error && (
                <div style={{
                    backgroundColor: '#dcfce7',
                    color: '#16a34a',
                    padding: '12px 16px',
                    borderRadius: '8px',
                    marginBottom: '16px',
                    fontSize: '14px',
                    textAlign: 'left',
                    maxWidth: '480px',
                    margin: '0 auto 16px',
                }}>
                    {statusMessage}
                </div>
            )}

            {/* ─── Action Buttons ────────────────────────── */}
            <div style={{
                display: 'flex',
                gap: '12px',
                justifyContent: 'center',
                flexWrap: 'wrap',
                marginTop: '10px',
            }}>
                {/* Start Camera Button */}
                {!isCameraActive && !capturedImage && (
                    <button
                        onClick={startCamera}
                        disabled={isButtonDisabled}
                        style={{
                            padding: '12px 24px',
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
                        🎥 Start Camera
                    </button>
                )}

                {/* Capture + Stop Buttons */}
                {isCameraActive && !capturedImage && (
                    <>
                        <button
                            onClick={captureFrame}
                            disabled={isButtonDisabled}
                            style={{
                                padding: '14px 32px',
                                fontSize: '18px',
                                fontWeight: 'bold',
                                border: 'none',
                                borderRadius: '8px',
                                cursor: isButtonDisabled ? 'not-allowed' : 'pointer',
                                backgroundColor: '#22c55e',
                                color: 'white',
                                opacity: isButtonDisabled ? 0.5 : 1,
                            }}
                        >
                            📸 Capture Face
                        </button>

                        <button
                            onClick={stopCamera}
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
                            ⏹ Stop
                        </button>
                    </>
                )}

                {/* Retake Button */}
                {capturedImage && !isProcessing && (
                    <button
                        onClick={retake}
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
                        🔄 Retake Photo
                    </button>
                )}

                {/* Processing indicator */}
                {isProcessing && (
                    <div style={{
                        padding: '12px 24px',
                        fontSize: '16px',
                        color: '#3b82f6',
                        fontWeight: 'bold',
                    }}>
                        ⏳ Processing face encoding...
                    </div>
                )}
            </div>
        </div>
    );
}

export default CameraCapture;