import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import Tilt from 'react-parallax-tilt'
import Typewriter from 'typewriter-effect'

import CameraCapture from './components/CameraCapture'
import ImageUploader from './components/ImageUploader'
import ResultGallery from './components/ResultGallery'
import ThreeBackground from './components/ThreeBackground'
import ScanningLoader from './components/ScanningLoader'
import IntroSequence from './components/IntroSequence'

import { startJob, getJobStatus, getJobResults } from './services/api'
import { AppState, initialAppState, UploadResponse } from './types'
import { useVoice } from './hooks/useVoice'

function App() {
  const [showIntro, setShowIntro] = useState(true)
  const [state, setState] = useState<AppState>(initialAppState)
  const { speak } = useVoice()

  const steps = ['capture', 'upload', 'processing', 'results']
  const currentStepIndex = steps.indexOf(state.currentStep)

  // Voice triggers only after intro
  useEffect(() => {
    if (!showIntro) {
      speak("System Online. Secure Face Vault initialized.")
    }
  }, [showIntro, speak])

  const goToCapture = () => {
    speak("Returning to capture mode.")
    setState(initialAppState)
  }
  
  const goToUpload = () => {
    speak("Returning to upload interface.")
    setState(prev => ({ ...prev, currentStep: 'upload', jobId: null, jobStatus: null, results: null }))
  }

  const handleCapture = (encodingId: string) => {
    speak("Biometric data captured. Proceed to upload database.")
    setState(prev => ({ ...prev, encodingId, currentStep: 'upload', error: null }))
  }

  const handleUpload = (result: UploadResponse) => {
    if (result.success) {
      speak(`Files secured. ${result.accepted_files} images ready for analysis.`)
      setState(prev => ({ ...prev, uploadedCount: result.accepted_files, currentStep: 'processing', error: null }))
    }
  }

  const startMatching = async () => {
    if (!state.encodingId) return
    speak("Initiating scanning sequence. Please wait.")
    
    try {
      const response = await startJob(state.encodingId)
      if (response.success) {
        setState(prev => ({ ...prev, jobId: response.job_id }))
      } else {
        speak("Error initiating scan.")
        setState(prev => ({ ...prev, error: response.message }))
      }
    } catch (err) {
      speak("System error detected.")
      setState(prev => ({ ...prev, error: (err as Error).message }))
    }
  }

  useEffect(() => {
    if (!state.jobId) return
    const jobId = state.jobId
    
    const poll = async () => {
      try {
        const status = await getJobStatus(jobId)
        setState(prev => ({ ...prev, jobStatus: status }))

        if (status.status === 'completed') {
          const results = await getJobResults(jobId)
          const count = results.matches.length
          if (count > 0) {
            speak(`Analysis complete. Target identified in ${count} images.`)
          } else {
            speak("Analysis complete. No matches found.")
          }
          setState(prev => ({ ...prev, results, currentStep: 'results' }))
        } else if (status.status === 'failed') {
          speak("Processing failed. Please retry.")
          setState(prev => ({ ...prev, error: status.error_message || 'Job failed.' }))
        } else {
          setTimeout(poll, 2000)
        }
      } catch (err) {
        setState(prev => ({ ...prev, error: (err as Error).message }))
      }
    }
    poll()
  }, [state.jobId, speak])

  return (
    <>
      <AnimatePresence mode="wait">
        {showIntro ? (
          <IntroSequence key="intro" onComplete={() => setShowIntro(false)} />
        ) : (
          <motion.div
            key="app"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 1 }}
            className="relative min-h-screen text-white overflow-hidden selection:bg-cyan-500 selection:text-black"
          >
            {/* 🌌 3D Universe Background */}
            <ThreeBackground />
            
            {/* 🚀 Navbar */}
            <nav className="relative z-10 flex justify-between items-center px-8 py-6 border-b border-cyan-900/30 bg-slate-950/20 backdrop-blur-sm">
              <h1 className="text-2xl font-bold tracking-widest flex items-center gap-2">
                <span className="text-cyan-400 text-3xl">❖</span> 
                <span className="tracking-[0.2em]">FACE VAULT</span>
              </h1>
              <div className="flex items-center gap-2 text-xs font-mono text-cyan-500/70 border border-cyan-900/50 px-3 py-1 rounded-full bg-slate-900/50">
                <span className="w-2 h-2 bg-green-500 rounded-full animate-pulse shadow-[0_0_8px_rgba(34,197,94,0.8)]" />
                SYSTEM ONLINE
              </div>
            </nav>

            {/* 🤖 Header with Glitch Effect */}
            <section className="relative z-10 text-center py-12 px-4">
              <div className="glitch-wrapper mb-4">
                <h1 className="glitch text-5xl md:text-7xl font-black" data-text="IDENTITY VERIFIED">
                  IDENTITY VERIFIED
                </h1>
              </div>
              <p className="text-cyan-200/60 max-w-xl mx-auto font-mono text-sm tracking-widest uppercase">
                Biometric Scanning • Neural Matching • Secure Access
              </p>
            </section>

            {/* 📦 Main Interface with 3D Tilt */}
            <div className="relative z-10 max-w-5xl mx-auto px-6 pb-20">
              <Tilt
                glareEnable={true}
                glareMaxOpacity={0.1}
                glareColor="#06b6d4"
                glarePosition="all"
                scale={1.01}
                transitionSpeed={2000}
                tiltMaxAngleX={2}
                tiltMaxAngleY={2}
              >
                <div className="neon-card p-8 md:p-12 relative overflow-hidden bg-slate-900/80">
                  <div className="absolute top-0 left-0 w-8 h-8 border-t-2 border-l-2 border-cyan-500/50" />
                  <div className="absolute top-0 right-0 w-8 h-8 border-t-2 border-r-2 border-cyan-500/50" />
                  <div className="absolute bottom-0 left-0 w-8 h-8 border-b-2 border-l-2 border-cyan-500/50" />
                  <div className="absolute bottom-0 right-0 w-8 h-8 border-b-2 border-r-2 border-cyan-500/50" />

                  <div className="flex justify-between items-center mb-12 px-4 md:px-10">
                    {steps.map((step, index) => (
                      <div key={step} className="flex-1 text-center relative">
                        <div
                          className={`w-10 h-10 mx-auto rounded-full flex items-center justify-center font-bold text-sm border transition-all duration-500
                          ${index <= currentStepIndex
                              ? 'bg-cyan-500/20 border-cyan-400 text-cyan-300 shadow-[0_0_15px_rgba(6,182,212,0.5)] scale-110'
                              : 'bg-slate-800/50 border-slate-700 text-slate-500'
                            }`}
                        >
                          {index + 1}
                        </div>
                        <p className={`text-[10px] mt-3 uppercase tracking-widest font-semibold transition-colors duration-300 ${index <= currentStepIndex ? 'text-cyan-400' : 'text-slate-600'}`}>
                          {step}
                        </p>
                        {index !== steps.length - 1 && (
                          <div className="absolute top-5 left-1/2 w-full h-[1px] -z-10 bg-slate-800">
                            <motion.div 
                              className="h-full bg-cyan-500 shadow-[0_0_10px_rgba(6,182,212,0.5)]"
                              initial={{ width: "0%" }}
                              animate={{ width: index < currentStepIndex ? "100%" : "0%" }}
                              transition={{ duration: 0.8 }}
                            />
                          </div>
                        )}
                      </div>
                    ))}
                  </div>

                  <AnimatePresence mode="wait">
                    <motion.div
                      key={state.currentStep}
                      initial={{ opacity: 0, scale: 0.95, filter: "blur(10px)" }}
                      animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
                      exit={{ opacity: 0, scale: 0.95, filter: "blur(10px)" }}
                      transition={{ duration: 0.4 }}
                    >
                      {state.currentStep === 'capture' && (
                        <CameraCapture onCapture={handleCapture} />
                      )}
                      {state.currentStep === 'upload' && (
                        <>
                          <button onClick={goToCapture} className="text-cyan-500 hover:text-cyan-300 transition mb-6 font-mono text-xs flex items-center gap-2">◀ REBOOT CAPTURE</button>
                          <ImageUploader onUpload={handleUpload} />
                        </>
                      )}
                      {state.currentStep === 'processing' && (
                        <div className="py-10">
                          {!state.jobId ? (
                            <div className="text-center">
                              <button onClick={goToUpload} className="text-cyan-500 hover:text-cyan-300 mb-8 font-mono text-xs">◀ ABORT UPLOAD</button>
                              <h3 className="text-2xl font-bold mb-8 text-white">Files Secured. Initiate Scan?</h3>
                              <button onClick={startMatching} className="neon-button text-lg tracking-widest">INITIATE SCAN SEQUENCE</button>
                            </div>
                          ) : (
                            <ScanningLoader progress={state.jobStatus?.progress_percent || 0} />
                          )}
                        </div>
                      )}
                      {state.currentStep === 'results' && state.results && (
                        <>
                          <button onClick={goToUpload} className="text-cyan-500 hover:text-cyan-300 mb-6 font-mono text-xs flex items-center gap-2">◀ NEW SEARCH</button>
                          <ResultGallery
                            matches={state.results.matches}
                            summary={state.results.summary}
                            totalProcessed={state.results.total_images_processed}
                            baseUrl=""
                            jobId={state.jobId!}
                          />
                        </>
                      )}
                    </motion.div>
                  </AnimatePresence>
                </div>
              </Tilt>
            </div>

            <footer className="text-center py-8 text-slate-700 text-[10px] font-mono tracking-[0.2em] border-t border-slate-900 bg-black">
              SYSTEM VERSION 2.0.4 • SECURE ENCRYPTION ENABLED • FACE VAULT
            </footer>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  )
}

export default App