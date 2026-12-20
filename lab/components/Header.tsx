"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState, useSyncExternalStore } from "react";

import { Logo, Moon, Sun } from "./icons";

const LINKS = [
  { href: "/", label: "Playground" },
  { href: "/models", label: "Models" },
  { href: "/benchmark", label: "Benchmark" },
];

function ServerStatus({ server }: { server: string }) {
  const [state, setState] = useState<"checking" | "up" | "down">("checking");
  useEffect(() => {
    let live = true;
    const check = () =>
      fetch("/api/vb/health", { cache: "no-store" })
        .then((r) => live && setState(r.ok ? "up" : "down"))
        .catch(() => live && setState("down"));
    void check();
    const timer = setInterval(check, 10_000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  const host = server.replace(/^https?:\/\//, "");
  const words = { checking: "Checking", up: "Connected", down: "Not reachable" }[state];
  return (
    <div className="server" data-state={state} role="status" title={`VoxBridge at ${server}`}>
      <span className="dot" aria-hidden />
      <span>
        {words}
        <span className="where">
          {" "}
          to <span className="mono">{host}</span>
        </span>
      </span>
    </div>
  );
}

const THEME_EVENT = "lab-theme";

function subscribeTheme(onChange: () => void) {
  window.addEventListener(THEME_EVENT, onChange);
  return () => window.removeEventListener(THEME_EVENT, onChange);
}

function ThemeToggle() {
  const theme = useSyncExternalStore(
    subscribeTheme,
    () => document.documentElement.dataset.theme ?? "light",
    () => null,
  );
  const next = theme === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      className="icon-button"
      aria-label={`Use the ${next} theme`}
      title={`Use the ${next} theme`}
      onClick={() => {
        document.documentElement.dataset.theme = next;
        localStorage.setItem("lab-theme", next);
        window.dispatchEvent(new Event(THEME_EVENT));
      }}
    >
      {theme === "dark" ? <Sun /> : <Moon />}
    </button>
  );
}

export function Header({ server }: { server: string }) {
  const pathname = usePathname();
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <Link href="/" className="wordmark">
          <Logo />
          VoxBridge <span>Lab</span>
        </Link>
        <nav className="nav" aria-label="Screens">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} aria-current={pathname === l.href ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
        </nav>
        <div className="topbar-end">
          <ServerStatus server={server} />
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
