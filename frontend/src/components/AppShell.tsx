import { useCallback, useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  History,
  LayoutDashboard,
  Menu,
  Plus,
  Settings2,
  Wifi,
  WifiOff,
} from "lucide-react";
import { api } from "../api";
import type { SystemSettings } from "../types";

const navigation = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/new", label: "New execution", icon: Plus },
  { to: "/executions", label: "Executions history", icon: History },
  { to: "/benchmark", label: "Benchmark", icon: BarChart3 },
  { to: "/settings", label: "Settings", icon: Settings2 },
];

export interface WorkspaceContext {
  backendConnected: boolean | null;
  systemSettings: SystemSettings | null;
  systemError: string | null;
  refreshSystem: () => void;
}

const pageNames: Record<string, string> = {
  "/": "Overview",
  "/new": "New execution",
  "/executions": "Executions history",
  "/benchmark": "Benchmark",
  "/settings": "Settings",
};

export default function AppShell() {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [backendConnected, setBackendConnected] = useState<boolean | null>(null);
  const [systemSettings, setSystemSettings] = useState<SystemSettings | null>(null);
  const [systemError, setSystemError] = useState<string | null>(null);
  const location = useLocation();

  const refreshSystem = useCallback(() => {
    void api.health()
      .then(() => setBackendConnected(true))
      .catch(() => setBackendConnected(false));
    void api.settings()
      .then((value) => {
        setSystemSettings(value);
        setSystemError(null);
      })
      .catch((error: unknown) => {
        setSystemError(error instanceof Error ? error.message : "Settings are unavailable.");
      });
  }, []);

  useEffect(() => {
    refreshSystem();
    const interval = window.setInterval(refreshSystem, 15000);
    return () => window.clearInterval(interval);
  }, [refreshSystem]);

  const context: WorkspaceContext = { backendConnected, systemSettings, systemError, refreshSystem };
  const title = location.pathname.startsWith("/executions/")
    ? "Execution detail"
    : pageNames[location.pathname] ?? "MEDHA workspace";
  const configuredProviders = systemSettings?.providers.filter((provider) => provider.ready) ?? [];
  const providerLabel = systemSettings
    ? configuredProviders.length
      ? configuredProviders.map((provider) => provider.id.toUpperCase()).join(" + ")
      : "No zero-cost-ready provider"
    : "Provider state unavailable";

  return (
    <div className={`workspace ${collapsed ? "sidebar-collapsed" : ""}`}>
      {mobileOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? "mobile-open" : ""}`} aria-label="Primary navigation">
        <Link className="brand" to="/" aria-label="MEDHA workspace home" onClick={() => setMobileOpen(false)}>
          <span className="brand-mark">M</span>
          <span className="brand-copy"><strong>MEDHA</strong><small>INTELLIGENCE WORKSPACE</small></span>
        </Link>
        <div className="sidebar-label">WORKSPACE</div>
        <nav className="side-nav">
          {navigation.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
              aria-label={label}
              title={collapsed ? label : undefined}
              onClick={() => setMobileOpen(false)}
            >
              <Icon size={18} aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="version-block"><span>VERSION</span><strong>1.0.0</strong></div>
          <button
            className="collapse-button"
            onClick={() => setCollapsed((value) => !value)}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
          </button>
        </div>
      </aside>

      <section className="main-column">
        <header className="topbar">
          <div className="topbar-title">
            <button className="mobile-menu icon-button" aria-label="Open navigation" onClick={() => setMobileOpen(true)}>
              <Menu size={19} />
            </button>
            <div><div className="eyebrow">MEDHA / WORKSPACE</div><h1>{title}</h1></div>
          </div>
          <div className="topbar-status">
            <span className={`connection ${backendConnected === true ? "connected" : backendConnected === false ? "disconnected" : "checking"}`} role="status">
              {backendConnected === true ? <Wifi size={15} /> : backendConnected === false ? <WifiOff size={15} /> : <Activity size={15} />}
              {backendConnected === true ? "API connected" : backendConnected === false ? "API unavailable" : "Checking API"}
            </span>
            <span className="provider-state" title="Zero-cost policy readiness only; provider billing status and live health are not verified.">
              <span className={`provider-dot ${configuredProviders.length ? "configured" : "missing"}`} />
              {providerLabel}
              <CircleHelp size={13} aria-label="Readiness is not a provider billing or health check" />
            </span>
          </div>
        </header>
        {systemError && backendConnected !== false && <div className="system-warning" role="alert">Settings unavailable: {systemError}</div>}
        <main className="page-content"><Outlet context={context} /></main>
      </section>
    </div>
  );
}
