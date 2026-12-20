"use client";

import { useCallback, useEffect, useState } from "react";

import { fetchModels } from "./client";
import { DEFAULT_LIMITS, type Model, type ServerLimits } from "./models";

export interface ModelsState {
  models: Model[] | null;
  /** What the server holds every request to, as its listing states. */
  limits: ServerLimits;
  error: string | null;
  refresh: () => void;
}

/** The server's model listing, refreshed every `intervalMs` while the page is visible. */
export function useModels(intervalMs = 5000): ModelsState {
  const [models, setModels] = useState<Model[] | null>(null);
  const [limits, setLimits] = useState<ServerLimits>(DEFAULT_LIMITS);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    fetchModels(controller.signal)
      .then((listing) => {
        setModels(listing.models);
        setLimits(listing.limits);
        setError(null);
      })
      .catch((e: Error) => {
        if (!controller.signal.aborted) setError(e.message);
      });
    return () => controller.abort();
  }, [tick]);

  useEffect(() => {
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, intervalMs);
    return () => clearInterval(timer);
  }, [intervalMs, refresh]);

  return { models, limits, error, refresh };
}
