import { useCallback } from 'react';

export const useVoice = () => {
  const speak = useCallback((text: string) => {
    if (!window.speechSynthesis) return;

    // Stop any current speech
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    
    // Voice Settings (Robotic Feel)
    utterance.pitch = 0.8; // Thoda deep voice
    utterance.rate = 1.1;  // Thoda fast
    utterance.volume = 1;

    // Select a good voice (Prefer Google US English or Microsoft)
    const voices = window.speechSynthesis.getVoices();
    const preferredVoice = voices.find(
      (v) => v.name.includes("Google US English") || v.name.includes("Microsoft Zira")
    );

    if (preferredVoice) {
      utterance.voice = preferredVoice;
    }

    window.speechSynthesis.speak(utterance);
  }, []);

  return { speak };
};