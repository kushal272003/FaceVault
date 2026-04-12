import { useState, useRef, useEffect, useCallback } from 'react'
import { CameraCaptureProps } from '../types'
import { captureFace } from '../services/api'

function CameraCapture({ onCapture }: CameraCaptureProps) {

  const [mode, setMode] = useState<'camera' | 'upload'>('camera')
  const [isCameraActive, setIsCameraActive] = useState(false)
  const [capturedImage, setCapturedImage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [isProcessing, setIsProcessing] = useState(false)

  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const streamRef = useRef<MediaStream | null>(null)

  // ==========================
  // CAMERA MODE
  // ==========================

  const startCamera = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      })

      streamRef.current = stream

      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      setIsCameraActive(true)
    } catch (err) {
      setError('Camera access denied or not available.')
    }
  }

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }
    setIsCameraActive(false)
  }

  const captureFrame = async () => {
    if (!videoRef.current || !canvasRef.current) return

    const video = videoRef.current
    const canvas = canvasRef.current

    canvas.width = video.videoWidth
    canvas.height = video.videoHeight

    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.drawImage(video, 0, 0)

    canvas.toBlob(async blob => {
      if (!blob) return
      await sendToBackend(blob)
    }, 'image/jpeg', 0.9)

    stopCamera()
  }

  // ==========================
  // UPLOAD MODE
  // ==========================

  const handleFileSelect = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = () => {
      setCapturedImage(reader.result as string)
    }
    reader.readAsDataURL(file)

    await sendToBackend(file)
  }

  // ==========================
  // COMMON BACKEND CALL
  // ==========================

  const sendToBackend = async (blob: Blob) => {
    setIsProcessing(true)
    setError(null)

    try {
      const result = await captureFace(blob)

      if (result.success) {
        onCapture(result.encoding_id)
      } else {
        setError(result.message)
      }
    } catch (err) {
      setError((err as Error).message)
    } finally {
      setIsProcessing(false)
    }
  }

  useEffect(() => {
    return () => stopCamera()
  }, [])

  // ==========================
  // UI
  // ==========================

  return (
    <div className="text-center">

      <h3 className="text-xl font-semibold mb-6">
        Capture Your Face
      </h3>

      {/* Mode Selector */}
      <div className="flex justify-center gap-4 mb-6">
        <button
          onClick={() => setMode('camera')}
          className="px-6 py-2 rounded-lg border border-cyan-500/50 text-cyan-400 hover:bg-cyan-950 transition-all"
        >
          📷 Use Camera
        </button>

        <button
          onClick={() => setMode('upload')}
         className="px-6 py-2 rounded-lg border border-cyan-500/50 text-cyan-400 hover:bg-cyan-950 transition-all"
        >
          📁 Upload Image
        </button>
      </div>

      {/* CAMERA VIEW */}
      {mode === 'camera' && (
        <>
          <div className="w-96 h-72 mx-auto bg-black rounded-xl overflow-hidden mb-4">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full object-cover ${
                isCameraActive ? 'block' : 'hidden'
              }`}
            />
          </div>

          {!isCameraActive ? (
            <button
              onClick={startCamera}
              className="px-6 py-2 rounded-lg border border-cyan-500/50 text-cyan-400 hover:bg-cyan-950 transition-all"
            >
              Start Camera
            </button>
          ) : (
            <button
              onClick={captureFrame}
              className="px-6 py-2 rounded-lg border border-cyan-500/50 text-cyan-400 hover:bg-cyan-950 transition-all"
            >
              Capture Face
            </button>
          )}
        </>
      )}

      {/* UPLOAD VIEW */}
      {mode === 'upload' && (
        <>
          <input
            type="file"
            accept="image/*"
            ref={fileInputRef}
            onChange={handleFileSelect}
            className="hidden"
          />

          <button
            onClick={() => fileInputRef.current?.click()}
            className="px-6 py-2 rounded-lg border border-cyan-500/50 text-cyan-400 hover:bg-cyan-950 transition-all"
          >
            Choose Image
          </button>
        </>
      )}

      {/* ERROR */}
      {error && (
        <div className="text-red-400 mt-4">
          {error}
        </div>
      )}

      {/* PROCESSING */}
      {isProcessing && (
        <div className="text-blue-400 mt-4">
          Processing...
        </div>
      )}

      <canvas ref={canvasRef} className="hidden" />

    </div>
  )
}

export default CameraCapture