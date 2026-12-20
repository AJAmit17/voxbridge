import type { NextConfig } from "next";

const config: NextConfig = {
  // Compression would hold back streamed speech until a buffer fills; this is a local tool.
  compress: false,
  poweredByHeader: false,
  reactStrictMode: true,
  // Keep `next dev` from writing assistant instruction files into the project.
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default config;
