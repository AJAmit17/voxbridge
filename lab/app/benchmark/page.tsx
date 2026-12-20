import type { Metadata } from "next";

import { Benchmark } from "@/components/Benchmark";
import { loadReport } from "@/lib/report-source";

export const metadata: Metadata = { title: "Benchmark" };
export const dynamic = "force-dynamic";

export default async function BenchmarkPage() {
  const { raw, ...source } = await loadReport();
  return <Benchmark raw={raw} source={source} />;
}
