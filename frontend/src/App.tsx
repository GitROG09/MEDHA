import { lazy, Suspense } from "react";
import { Activity } from "lucide-react";
import { Navigate, Route, Routes } from "react-router-dom";

const AppShell = lazy(() => import("./components/AppShell"));
const ExecutionDetailPage = lazy(() => import("./pages/ExecutionDetailPage"));
const HistoryPage = lazy(() => import("./pages/HistoryPage"));
const NewExecutionPage = lazy(() => import("./pages/NewExecutionPage"));
const OverviewPage = lazy(() => import("./pages/OverviewPage"));
const BenchmarkPage = lazy(() => import("./pages/WorkspacePages").then((module) => ({ default: module.BenchmarkPage })));
const SettingsPage = lazy(() => import("./pages/WorkspacePages").then((module) => ({ default: module.SettingsPage })));

function PageLoading() {
  return <div className="loading-state" role="status"><Activity className="spin" size={17} /> Loading workspace view…</div>;
}

export default function App() {
  return (
    <Suspense fallback={<PageLoading />}>
      <Routes>
        <Route element={<AppShell />}>
          <Route index element={<OverviewPage />} />
          <Route path="new" element={<NewExecutionPage />} />
          <Route path="executions" element={<HistoryPage />} />
          <Route path="executions/:executionId" element={<ExecutionDetailPage />} />
          <Route path="benchmark" element={<BenchmarkPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </Suspense>
  );
}
