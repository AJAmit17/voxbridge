import "@fontsource-variable/ibm-plex-sans";
import "@fontsource-variable/noto-sans-devanagari";
import "@fontsource-variable/noto-sans-kannada";
import "@fontsource-variable/noto-sans-tamil";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import "./globals.css";

import type { Metadata } from "next";
import type { ReactNode } from "react";

import { Header } from "@/components/Header";
import { voxbridgeUrl } from "@/lib/upstream";

export const metadata: Metadata = {
  title: { default: "VoxBridge Lab", template: "%s · VoxBridge Lab" },
  description: "Try and compare the speech models your VoxBridge server runs.",
};

// The server address is read per request, so this layout is never prerendered with a stale one.
export const dynamic = "force-dynamic";

// Runs before paint, so a saved or system dark theme never flashes light.
const themeScript = `try{var t=localStorage.getItem("lab-theme");if(t!=="light"&&t!=="dark")t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <a className="skip-link" href="#main">
          Skip to content
        </a>
        <Header server={voxbridgeUrl()} />
        <main id="main" className="page">
          {children}
        </main>
      </body>
    </html>
  );
}
