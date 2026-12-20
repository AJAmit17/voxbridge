"use client";

import { useEffect, useMemo, useRef } from "react";

/** An object URL for `blob`; the previous one is released when the blob changes. */
export function useObjectUrl(blob: Blob | null): string | null {
  const url = useMemo(() => (blob ? URL.createObjectURL(blob) : null), [blob]);
  const previous = useRef<string | null>(null);
  useEffect(() => {
    const old = previous.current;
    previous.current = url;
    if (old && old !== url) URL.revokeObjectURL(old);
  }, [url]);
  return url;
}
