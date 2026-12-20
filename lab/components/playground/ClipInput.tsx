"use client";

import { useEffect, useRef, useState } from "react";

import { decodeClip, inputWav, startRecording, type Recording } from "@/lib/browser-audio";
import { formatSeconds } from "@/lib/constraints";
import { formatBytes } from "@/lib/format";
import { useObjectUrl } from "@/lib/use-object-url";

import { Mic, Stop, Upload } from "../icons";
import { Waveform } from "./parts";

export interface Clip {
  /** What is sent: the file as chosen, or the recording as a 16 kHz WAV. */
  blob: Blob;
  name: string;
  sizeBytes: number;
  durationS: number | null;
  samples: Float32Array | null;
  origin: "file" | "recording";
  /** Why the browser could not measure it, when it could not. */
  note: string | null;
}

export async function clipFromFile(file: Blob, name: string): Promise<Clip> {
  try {
    const decoded = await decodeClip(file);
    return {
      blob: file,
      name,
      sizeBytes: file.size,
      durationS: decoded.durationS,
      samples: decoded.samples,
      origin: "file",
      note: null,
    };
  } catch {
    return {
      blob: file,
      name,
      sizeBytes: file.size,
      durationS: null,
      samples: null,
      origin: "file",
      note: "The browser could not decode this file, so its length is unknown; the server may still read it.",
    };
  }
}

export function ClipInput({ clip, onClip }: { clip: Clip | null; onClip: (clip: Clip | null) => void }) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [startedAt, setStartedAt] = useState(0);
  const [level, setLevel] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const url = useObjectUrl(clip?.blob ?? null);

  useEffect(() => {
    if (!recording) return;
    let frame = 0;
    const tick = () => {
      setLevel(recording.level());
      setElapsed((performance.now() - startedAt) / 1000);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [recording, startedAt]);

  useEffect(() => () => recording?.cancel(), [recording]);

  async function takeFile(file: File | undefined) {
    if (!file) return;
    setError(null);
    setBusy(true);
    onClip(await clipFromFile(file, file.name));
    setBusy(false);
  }

  async function toggleRecording() {
    setError(null);
    if (recording) {
      setBusy(true);
      const blob = await recording.stop();
      setRecording(null);
      try {
        const decoded = await decodeClip(blob);
        const wav = inputWav(decoded.samples);
        onClip({
          blob: wav,
          name: "recording.wav",
          sizeBytes: wav.size,
          durationS: decoded.durationS,
          samples: decoded.samples,
          origin: "recording",
          note: null,
        });
      } catch {
        setError("The recording could not be decoded. Try again, or choose a file.");
      }
      setBusy(false);
      return;
    }
    try {
      const r = await startRecording();
      setStartedAt(performance.now());
      setElapsed(0);
      setRecording(r);
    } catch (e) {
      const name = (e as DOMException).name;
      setError(
        name === "NotAllowedError"
          ? "Microphone access was refused. Allow it in the browser's site settings, or choose a file."
          : name === "NotFoundError"
            ? "No microphone was found. Choose a file instead."
            : `The microphone could not start (${(e as Error).message}).`,
      );
    }
  }

  return (
    <div
      className="dropzone"
      data-over={over}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        void takeFile(e.dataTransfer.files[0]);
      }}
    >
      {clip && !recording ? (
        <div className="clip">
          <div className="clip-meta">
            <strong title={clip.name}>{clip.name}</strong>
            <span className="num">
              {clip.durationS !== null ? formatSeconds(clip.durationS) : "length unknown"} · {formatBytes(clip.sizeBytes)}
            </span>
          </div>
          <Waveform samples={clip.samples} label={`Waveform of ${clip.name}`} />
          {url && <audio controls src={url} aria-label={`Play ${clip.name}`} />}
          {clip.note && <p className="hint">{clip.note}</p>}
        </div>
      ) : recording ? (
        <div className="clip" role="status">
          <div className="clip-meta">
            <strong>Recording</strong>
            <span className="num">{formatSeconds(elapsed)}</span>
          </div>
          <div className="meter" aria-hidden>
            <div style={{ width: `${Math.round(level * 100)}%` }} />
          </div>
        </div>
      ) : (
        <p className="hint">Drop an audio file here, choose one, or record from the microphone.</p>
      )}

      <div className="dropzone-actions">
        <button type="button" className="button" onClick={() => fileInput.current?.click()} disabled={busy || !!recording}>
          <Upload /> {clip ? "Choose another" : "Choose file"}
        </button>
        <button
          type="button"
          className={`button${recording ? " recording" : ""}`}
          onClick={() => void toggleRecording()}
          disabled={busy}
          aria-pressed={!!recording}
        >
          {recording ? (
            <>
              <Stop /> Stop recording
            </>
          ) : (
            <>
              <Mic /> Record
            </>
          )}
        </button>
        {clip && !recording && (
          <button type="button" className="button quiet" onClick={() => onClip(null)}>
            Clear
          </button>
        )}
        <input
          ref={fileInput}
          type="file"
          accept="audio/*,video/*,.wav,.mp3,.flac,.ogg,.opus,.m4a,.webm"
          hidden
          aria-label="Audio file"
          data-testid="file-input"
          onChange={(e) => {
            void takeFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </div>
      {error && (
        <p className="notice error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
