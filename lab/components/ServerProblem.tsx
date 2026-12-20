"use client";

export function ServerProblem({ message, onRetry, compact }: { message: string; onRetry: () => void; compact?: boolean }) {
  if (compact) {
    return (
      <p className="notice error" role="alert" style={{ marginBottom: 16 }}>
        The model list could not be refreshed: {message}
      </p>
    );
  }
  return (
    <div className="results-empty" role="alert">
      <h3>The Lab cannot reach VoxBridge</h3>
      <p style={{ marginBottom: 12 }}>{message}</p>
      <p style={{ marginBottom: 16 }}>
        Start the server with <code>cargo run --release -- serve</code> from the repository, or point the Lab at another one with{" "}
        <code>VOXBRIDGE_URL</code>.
      </p>
      <button type="button" className="button" onClick={onRetry}>
        Try again
      </button>
    </div>
  );
}
