import { useEffect, useRef, useState } from "react";
import { ago, api, dur, JOB_LABEL, JobSummary, Status } from "./api";
import { useJob, usePoll } from "./hooks";
import { Bar, JobChip, progressLine } from "./ui";

export function ActivityPage({ status, onStop }: { status: Status | null; onStop: (id: string) => void }) {
  const running = status?.active_job?.id;
  const [jobs, err] = usePoll(() => api.jobs(80), running ? 2000 : 6000, [running]);
  const [sel, setSel] = useState<string | null>(null);
  const pick = sel ?? jobs?.[0]?.id ?? null;
  return (
    <div className="page wide">
      <div className="page-head">
        <div>
          <h1>Activity</h1>
          <p>Every job the platform has run: what tensquared started, what you started, and anything on the real arm. One job runs at a time.</p>
        </div>
      </div>
      {err && <p className="error-line">{err}</p>}
      {!jobs ? <p className="faint">Loading…</p> : !jobs.length ? <div className="empty">Nothing has run yet. Ask tensquared to teach the robot something.</div> : (
        <div className="activity">
          <ul className="job-list" role="listbox" aria-label="Jobs">
            {jobs.map((j) => (
              <li key={j.id} role="option" aria-selected={j.id === pick} tabIndex={0}
                onClick={() => setSel(j.id)} onKeyDown={(e) => e.key === "Enter" && setSel(j.id)}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <b>{JOB_LABEL[j.kind] ?? j.kind}</b><JobChip status={j.status} />
                </div>
                <div className="faint">{j.task || "no task"}, {ago(j.started)}{j.ended ? `, took ${dur(j.ended - j.started)}` : ""}</div>
              </li>
            ))}
          </ul>
          {pick && <JobDetail id={pick} summary={jobs.find((j) => j.id === pick)!} onStop={onStop} />}
        </div>
      )}
    </div>
  );
}

function JobDetail({ id, summary, onStop }: { id: string; summary: JobSummary; onStop: (id: string) => void }) {
  const { events, job, log } = useJob(id, 800);
  const j = job ?? summary;
  const p = progressLine(events, j);
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => { const el = ref.current; if (el) el.scrollTop = el.scrollHeight; }, [log.length]);
  const results = events.filter((e) => e.type === "result");
  const args = Object.entries(j.args ?? {}).filter(([, v]) => v != null && v !== "");
  return (
    <section className="panel job-detail">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>{JOB_LABEL[j.kind] ?? j.kind}{j.task ? ` on ${j.task}` : ""}</h2>
        <div className="row">
          <JobChip status={j.status} />
          {j.status === "running" && <button className="btn small danger" onClick={() => onStop(j.id)}>Stop</button>}
        </div>
      </div>
      <div className="faint">Started {new Date(j.started * 1000).toLocaleString()}{j.ended ? `, ran ${dur(j.ended - j.started)}` : ""}</div>
      {args.length > 0 && <div className="args">{args.map(([k, v]) => <span key={k} className="chip">{k}: {typeof v === "object" ? JSON.stringify(v) : String(v).slice(0, 60)}</span>)}</div>}
      {j.kind !== "agent" && (
        <div className="stack" style={{ gap: 6 }}>
          <Bar frac={j.status === "done" ? 1 : p.frac} yellow />
          <span className="faint">{j.status === "running" ? p.text : p.text === "Starting" ? "" : `Last: ${p.text}`}</span>
        </div>
      )}
      {j.error && <p className="error-line">{j.error}</p>}
      {results.length > 0 && (
        <div className="stack" style={{ gap: 4 }}>
          <h3>Results</h3>
          {results.map((r, i) => <div key={i} className="result-line">{describe(r)}</div>)}
        </div>
      )}
      <h3>Log</h3>
      <pre className="log" ref={ref}>{log.length ? log.join("\n") : "No output."}</pre>
    </section>
  );
}

function describe(r: any): string {
  const parts: string[] = [];
  if (r.stage) parts.push(String(r.stage));
  if (r.version != null) parts.push(`v${r.version}`);
  if (r.success_rate != null) parts.push(`${Math.round(r.success_rate * 100)}% success`);
  if (r.episodes != null) parts.push(`${r.episodes} episodes`);
  if (r.summary) parts.push(String(r.summary));
  if (r.text) parts.push(String(r.text).slice(0, 200));
  return parts.join(", ") || JSON.stringify(r).slice(0, 200);
}
