import { useCallback, useEffect, useRef, useState } from "react";
import { ActivityPage } from "./activity";
import { AgentPage } from "./agent";
import { api, JOB_LABEL, Status } from "./api";
import { usePoll } from "./hooks";
import { RobotPage } from "./robot";
import { SkillsPage } from "./skills";
import { TaskPage, TasksPage } from "./tasks";
import { Logo } from "./ui";

type Route =
  | { page: "agent"; session: string | null }
  | { page: "skills" } | { page: "tasks"; task: string | null } | { page: "robot" } | { page: "activity" };

function parse(hash: string): Route {
  const [, a = "", b = ""] = hash.replace(/^#/, "").split("/");
  if (a === "s" && b) return { page: "agent", session: decodeURIComponent(b) };
  if (a === "skills") return { page: "skills" };
  if (a === "tasks") return { page: "tasks", task: b ? decodeURIComponent(b) : null };
  if (a === "robot") return { page: "robot" };
  if (a === "activity") return { page: "activity" };
  return { page: "agent", session: null };
}

const NAV: { id: Route["page"]; label: string; href: string }[] = [
  { id: "agent", label: "tensquared", href: "#/" },
  { id: "skills", label: "Skills", href: "#/skills" },
  { id: "tasks", label: "Tasks", href: "#/tasks" },
  { id: "robot", label: "Robot", href: "#/robot" },
  { id: "activity", label: "Activity", href: "#/activity" },
];

export default function App() {
  const [route, setRoute] = useState<Route>(() => parse(location.hash));
  const [status, statusErr, reloadStatus] = usePoll(api.status, 2000);
  const [sessions, , reloadSessions] = usePoll(api.sessions, status?.active_job?.kind === "agent" ? 4000 : 15000, [status?.active_job?.id]);
  const [toasts, setToasts] = useState<{ id: number; msg: string }[]>([]);
  const lastJob = useRef<string | null>(null);

  useEffect(() => {
    const on = () => setRoute(parse(location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (hash: string) => { if (location.hash !== hash) location.hash = hash; else setRoute(parse(hash)); };

  const toast = useCallback((msg: string) => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, msg }]);
    window.setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 5000);
  }, []);

  // Tell the user when a job they're not looking at finishes.
  useEffect(() => {
    const now = status?.active_job?.id ?? null;
    const prev = lastJob.current;
    lastJob.current = now;
    if (prev && prev !== now) {
      api.job(prev, 1e9).then((j) => {
        if (j.kind === "agent") return;
        const what = JOB_LABEL[j.kind] ?? j.kind;
        toast(j.status === "done" ? `${what} finished${j.task ? ` on ${j.task}` : ""}.` : j.status === "failed" ? `${what} failed: ${j.error ?? "see Activity"}` : `${what} stopped.`);
      }).catch(() => {});
    }
  }, [status?.active_job?.id, toast]);

  const onStop = useCallback(async (id: string) => {
    try { await api.cancel(id); toast("Stopping…"); reloadStatus(); } catch (e: any) { toast(e.message); }
  }, [toast, reloadStatus]);

  const ctx = { status, reloadStatus, toast, onStop };
  const current = route.page === "agent" ? route.session : null;
  const runningSession = status?.active_job?.kind === "agent" ? status.active_job.args?.session : null;

  return (
    <div className="shell">
      <nav className="rail" aria-label="Main">
        <a className="brand" href="#/" style={{ textDecoration: "none", color: "inherit" }}><Logo /><span className="brand-name">tensquared</span></a>
        {NAV.map((n) => (
          <a key={n.id} className="nav-item" href={n.href} aria-current={route.page === n.id && !(n.id === "agent" && current) ? "page" : undefined}
            style={{ textDecoration: "none" }} onClick={() => n.id === route.page && go(n.href)}>
            {n.label}
            {n.id === "skills" && !!status?.skills && <span className="count">{status.skills}</span>}
            {n.id === "tasks" && !!status?.tasks.length && <span className="count">{status.tasks.length}</span>}
            {n.id === "activity" && status?.active_job && <span className="count" title="A job is running">●</span>}
          </a>
        ))}
        <div className="rail-section">
          <span>Conversations</span>
          <button className="btn small ghost" onClick={() => go("#/")} aria-label="New conversation">New</button>
        </div>
        <div className="rail-scroll">
          {!sessions?.length && <p className="faint" style={{ padding: "0 10px" }}>None yet.</p>}
          {sessions?.map((s) => (
            <button key={s.id} className="session-link" aria-current={s.id === current ? "true" : undefined} title={s.title}
              onClick={() => go(`#/s/${encodeURIComponent(s.id)}`)}>
              {(s.running || s.id === runningSession) && <span className="dot" aria-label="Working" />}{s.title}
            </button>
          ))}
        </div>
        <div className="rail-foot">
          {statusErr && <span className="error-line">Server unreachable</span>}
          <span className={status?.has_api_key ? "ok" : "no"}>{status?.has_api_key ? "Claude connected" : "No API key"}</span>
          <span className={status?.robot.follower_calibrated ? "ok" : "no"}>{status?.robot.follower_port ? (status.robot.follower_calibrated ? "SO-101 calibrated" : "SO-101 not calibrated") : "No arm, simulator only"}</span>
        </div>
      </nav>
      <main>
        {route.page === "agent" && (
          <AgentPage status={status} sessionId={route.session} openSession={(id) => go(id ? `#/s/${encodeURIComponent(id)}` : "#/")}
            reloadStatus={reloadStatus} reloadSessions={reloadSessions} onStop={onStop} />
        )}
        {route.page === "skills" && <SkillsPage status={status} reloadStatus={reloadStatus} toast={toast} openTask={(t) => go(`#/tasks/${t}`)} />}
        {route.page === "tasks" && (route.task
          ? <TaskPage key={route.task} name={route.task} {...ctx} back={() => go("#/tasks")} />
          : <TasksPage {...ctx} open={(t) => go(`#/tasks/${t}`)} />)}
        {route.page === "robot" && <RobotPage {...ctx} />}
        {route.page === "activity" && <ActivityPage status={status} onStop={onStop} />}
      </main>
      {toasts.length > 0 && <div className="toast" role="status">{toasts.map((t) => <div key={t.id}>{t.msg}</div>)}</div>}
    </div>
  );
}
