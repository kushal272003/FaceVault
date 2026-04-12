import { motion } from "framer-motion";

const ScanningLoader = ({ progress }: { progress: number }) => {
  return (
    <div className="text-center">
      <div className="relative w-64 h-64 mx-auto border-2 border-cyan-500/50 rounded-2xl overflow-hidden bg-slate-900/50 shadow-[0_0_40px_rgba(6,182,212,0.2)] mb-8">
        
        {/* Face Icon */}
        <div className="absolute inset-0 flex items-center justify-center text-cyan-500/20">
          <svg className="w-32 h-32" fill="currentColor" viewBox="0 0 24 24">
            <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 3c1.66 0 3 1.34 3 3s-1.34 3-3 3-3-1.34-3-3 1.34-3 3-3zm0 14.2c-2.5 0-4.71-1.28-6-3.22.03-1.99 4-3.08 6-3.08 1.99 0 5.97 1.09 6 3.08-1.29 1.94-3.5 3.22-6 3.22z"/>
          </svg>
        </div>

        {/* Laser Bar */}
        <motion.div
          className="absolute w-full h-1 bg-cyan-400 shadow-[0_0_20px_rgba(6,182,212,1)] z-10"
          animate={{ top: ["0%", "100%", "0%"] }}
          transition={{ duration: 2.5, repeat: Infinity, ease: "linear" }}
        />
        
        {/* Grid Lines */}
        <div className="absolute inset-0 bg-[linear-gradient(rgba(6,182,212,0.1)_1px,transparent_1px),linear-gradient(90deg,rgba(6,182,212,0.1)_1px,transparent_1px)] bg-[size:20px_20px]" />
      </div>

      <div className="w-full max-w-md mx-auto bg-slate-800/50 rounded-full h-2 overflow-hidden border border-slate-700">
        <motion.div
          className="bg-cyan-500 h-full shadow-[0_0_15px_rgba(6,182,212,0.8)]"
          initial={{ width: 0 }}
          animate={{ width: `${progress}%` }}
          transition={{ duration: 0.5 }}
        />
      </div>
      <p className="mt-4 text-cyan-400 font-mono tracking-widest text-lg animate-pulse">
        PROCESSING DATA... {progress}%
      </p>
    </div>
  );
};

export default ScanningLoader;