import { useEffect, useState, useSyncExternalStore } from "react";

const motionQuery =
  typeof window === "undefined"
    ? null
    : window.matchMedia("(prefers-reduced-motion: reduce)");
const subscribe = (listener: () => void) => {
  motionQuery?.addEventListener("change", listener);
  return () => motionQuery?.removeEventListener("change", listener);
};

export function usePlayback(maxStep: number) {
  const [step, setStep] = useState(maxStep);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const reducedMotion = useSyncExternalStore(
    subscribe,
    () => motionQuery?.matches ?? false,
    () => false,
  );
  const ended = step >= maxStep;

  useEffect(() => {
    if (reducedMotion) setPlaying(false);
  }, [reducedMotion]);

  useEffect(() => {
    if (!playing || reducedMotion || ended) return;
    const timer = window.setInterval(
      () => setStep((current) => Math.min(maxStep, current + 10)),
      300 / speed,
    );
    return () => window.clearInterval(timer);
  }, [playing, reducedMotion, maxStep, speed, ended]);

  const isPlaying = playing && step < maxStep && !reducedMotion;
  const seek = (value: number) => {
    setPlaying(false);
    setStep(Math.max(1, Math.min(maxStep, value)));
  };
  const toggle = () => {
    if (reducedMotion) {
      seek(step >= maxStep ? 1 : step + 10);
      return;
    }
    if (isPlaying) {
      setPlaying(false);
      return;
    }
    if (step >= maxStep) setStep(1);
    setPlaying(true);
  };
  return {
    step,
    playing: isPlaying,
    speed,
    setSpeed,
    seek,
    toggle,
    reducedMotion,
  };
}
