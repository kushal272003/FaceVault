import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const lines = [
  "INITIALIZING SECURE PROTOCOL...",
  "ESTABLISHING NEURAL LINK...",
  "ACCESSING BIOMETRIC DATABASE...",
  "DECRYPTING VAULT KEY...",
  "ACCESS GRANTED."
];

interface IntroProps {
  onComplete: () => void;
}

const IntroSequence = ({ onComplete }: IntroProps) => {
  const [currentLine, setCurrentLine] = useState(0);

  useEffect(() => {
    if (currentLine < lines.length) {
      const timeout = setTimeout(() => {
        setCurrentLine((prev) => prev + 1);
      }, 800); // Speed of each line
      return () => clearTimeout(timeout);
    } else {
      // Wait a bit after last line, then finish
      setTimeout(onComplete, 1000);
    }
  }, [currentLine, onComplete]);

  return (
    <motion.div
      className="fixed inset-0 z-50 bg-black flex flex-col items-center justify-center font-mono text-green-500"
      initial={{ opacity: 1 }}
      exit={{ opacity: 0, scale: 1.1, filter: "blur(10px)" }}
      transition={{ duration: 0.8 }}
    >
      <div className="w-full max-w-md p-6">
        {lines.map((line, index) => (
          <motion.div
            key={index}
            initial={{ opacity: 0, x: -20 }}
            animate={index <= currentLine ? { opacity: 1, x: 0 } : {}}
            className="mb-2 text-sm md:text-base tracking-widest"
          >
            <span className="mr-2 text-green-700">{">"}</span>
            {index <= currentLine ? line : ""}
            {index === currentLine && (
              <span className="inline-block w-2 h-4 bg-green-500 ml-1 animate-pulse" />
            )}
          </motion.div>
        ))}
      </div>

      {/* Progress Bar */}
      <div className="absolute bottom-10 w-64 h-1 bg-green-900/30 rounded-full overflow-hidden">
        <motion.div 
          className="h-full bg-green-500 shadow-[0_0_10px_rgba(34,197,94,0.8)]"
          initial={{ width: "0%" }}
          animate={{ width: "100%" }}
          transition={{ duration: 4.5, ease: "linear" }}
        />
      </div>
    </motion.div>
  );
};

export default IntroSequence;