import { Fragment, ReactNode, useEffect, useState } from "react";
import { api, dur, Ev, JOB_LABEL, JobSummary, pct, Status, TaskCard } from "./api";
import { lastOf, useJob } from "./hooks";

export function Logo() {
  // Ten squared: 10 with a superscript 2.
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <rect x="0" y="0" width="32" height="32" rx="7" fill="var(--ink)" />
      <text x="3.2" y="25" fontFamily="var(--din)" fontWeight="700" fontSize="18" fill="var(--paper)">10</text>
      <text x="21.6" y="14" fontFamily="var(--din)" fontWeight="700" fontSize="11" fill="var(--yellow)">2</text>
    </svg>
  );
}

export function JobChip({ status }: { status: JobSummary["status"] }) {
  const cls = { running: "run", done: "ok", failed: "bad", cancelled: "" }[status];
  const label = { running: "Running", done: "Done", failed: "Failed", cancelled: "Stopped" }[status];
  return <span className={`chip ${cls}`}>{label}</span>;
}

export function Rate({ v, digits = 0 }: { v: number | null | undefined; digits?: number }) {
  return <span className="num">{pct(v, digits)}</span>;
}

export function Bar({ frac, yellow }: { frac: number; yellow?: boolean }) {
  return <div className={`bar ${yellow ? "yellow" : ""}`}><div style={{ width: `${Math.max(0, Math.min(1, frac)) * 100}%` }} /></div>;
}

/** One line describing where a job is up to. */
export function progressLine(events: Ev[], job: JobSummary | null): { frac: number; text: string } {
  const prog = lastOf(events, "progress") ?? job?.progress ?? null;
  const train = lastOf(events, "train");
  if (train && (!prog || (train.ts ?? 0) > (prog.ts ?? 0))) {
    return { frac: train.step / train.total, text: `Training step ${train.step.toLocaleString()} of ${train.total.toLocaleString()}, loss ${train.l1.toFixed(3)}` };
  }
  if (prog) {
    const extra = prog.success != null ? `, ${prog.success} succeeded` : prog.student_success != null ? `, student succeeded ${prog.student_success}` : "";
    const stage = String(prog.stage);
    return { frac: prog.done / Math.max(prog.total, 1), text: `${stage[0].toUpperCase()}${stage.slice(1)}: ${prog.done} of ${prog.total}${extra}` };
  }
  return { frac: 0, text: "Starting" };
}

export function JobPanel({ job, onStop }: { job: JobSummary; onStop?: () => void }) {
  const { events, job: live } = useJob(job.id);
  const j = live ?? job;
  const p = progressLine(events, j);
  const stage = lastOf(events, "stage");
  const elapsed = (j.ended ?? Date.now() / 1000) - j.started;
  const err = lastOf(events, "error");
  return (
    <div className="bench-job">
      <div className="top">
        <b>{JOB_LABEL[j.kind] ?? j.kind}</b>
        {j.task && <span className="faint">{j.task}</span>}
        {stage && <span className="chip">{stage.stage}{stage.round ? ` round ${stage.round}` : ""}</span>}
        <span style={{ marginLeft: "auto" }} className="faint num">{dur(elapsed)}</span>
      </div>
      {j.kind !== "agent" && <Bar frac={p.frac} yellow />}
      <div className="row" style={{ justifyContent: "space-between" }}>
        <span className="faint">{err ? <span className="error-line">{err.msg}</span> : j.kind === "agent" ? "tensquared is working" : p.text}</span>
        {j.status === "running" && onStop && <button className="btn small danger" onClick={onStop}>Stop</button>}
      </div>
    </div>
  );
}

/** The bench: live simulator (or real robot twin) view, plus readouts for the task being worked on. */
export function Bench({ status, focusTask, onStop }: { status: Status | null; focusTask?: string | null; onStop: (id: string) => void }) {
  const [meta, setMeta] = useState<Awaited<ReturnType<typeof api.liveMeta>> | null>(null);
  const [n, setN] = useState(0);
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const m = await api.liveMeta();
        if (!alive) return;
        setMeta(m);
        setN((x) => x + 1);
      } catch {}
    };
    tick();
    const id = window.setInterval(tick, meta?.active ? 250 : 2000);
    return () => { alive = false; clearInterval(id); };
  }, [meta?.active]);
  const active = status?.active_job;
  const taskName = focusTask ?? meta?.task ?? active?.task ?? null;
  const card: TaskCard | undefined = status?.tasks.find((t) => t.name === taskName);
  const live = !!meta?.active;
  return (
    <aside className="bench" aria-label="Bench">
      <div className={`screen ${live ? "live" : ""}`}>
        {meta?.label ? <img src={`/api/live/frame.jpg?n=${n}`} alt="Live view of the robot" /> :
          <div className="idle">The robot shows up here whenever something runs:<br />demos, evaluations, missions or the real arm.</div>}
        <div className="caption">
          <span>{meta?.label ? `${live ? "" : "Last: "}${meta.label}` : "Nothing running"}</span>
          {meta?.label && <span className="where">ep {(meta.episode ?? 0) + 1}, step {meta.step}</span>}
        </div>
      </div>
      {meta?.instruction && live && <div className="faint">Instruction: “{meta.instruction}”</div>}
      {active && <JobPanel job={active} onStop={() => onStop(active.id)} />}
      {card && (
        <>
          <div className="bench-h">{card.title}</div>
          <div className="readouts">
            <div className="readout"><div className="v">{pct(card.teacher_success)}</div><div className="l">Teacher</div></div>
            <div className="readout"><div className="v">{card.best ? pct(card.best.success_rate) : "–"}</div><div className="l">{card.best ? `Student v${card.best.version}` : "Student"}</div></div>
            <div className="readout"><div className="v">{card.episodes}</div><div className="l">Episodes</div></div>
          </div>
          {card.history.length > 1 && <Spark points={card.history.map((h) => h.success_rate)} />}
        </>
      )}
    </aside>
  );
}

export function Spark({ points }: { points: number[] }) {
  const w = 360, h = 48;
  const xs = (i: number) => (points.length < 2 ? w / 2 : (i / (points.length - 1)) * (w - 8) + 4);
  const ys = (v: number) => h - 4 - v * (h - 8);
  const d = points.map((v, i) => `${i ? "L" : "M"}${xs(i).toFixed(1)},${ys(v).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" height={h} role="img" aria-label="Student success by version">
      <line x1="0" x2={w} y1={ys(1)} y2={ys(1)} stroke="var(--rule)" strokeDasharray="3 4" />
      <path d={d} fill="none" stroke="var(--cobalt)" strokeWidth="2" />
      {points.map((v, i) => <circle key={i} cx={xs(i)} cy={ys(v)} r="3" fill="var(--cobalt)" />)}
    </svg>
  );
}

export function Videos({ urls, caption }: { urls: string[]; caption?: (u: string) => string }) {
  if (!urls.length) return <p className="faint">No videos yet.</p>;
  return (
    <div className="videos">
      {urls.map((u) => (
        <figure key={u}>
          <video src={`${u}#t=0.1`} controls muted loop playsInline preload="metadata" />
          <figcaption>{caption ? caption(u) : u.split("/").pop()!.replace(".mp4", "").replace(/_/g, " ")}</figcaption>
        </figure>
      ))}
    </div>
  );
}

export function Reasons({ reasons, total }: { reasons: Record<string, number>; total: number }) {
  const entries = Object.entries(reasons).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return <p className="faint">No failures.</p>;
  return (
    <div className="reasons">
      {entries.map(([r, n]) => (
        <div className="reason" key={r}>
          <div>{r}<Bar frac={n / total} /></div>
          <div className="num" style={{ textAlign: "right" }}>{n}</div>
        </div>
      ))}
    </div>
  );
}

/** Small markdown renderer for Claude's replies: paragraphs, lists, code, bold, inline code, headings. */
export function Md({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  const lines = text.replace(/\r/g, "").split("\n");
  let i = 0;
  const inline = (s: string): ReactNode[] => {
    const parts = s.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
    return parts.map((p, k) =>
      p.startsWith("`") && p.endsWith("`") && p.length > 1 ? <code key={k}>{p.slice(1, -1)}</code>
        : p.startsWith("**") && p.endsWith("**") && p.length > 3 ? <strong key={k}>{p.slice(2, -2)}</strong>
          : <Fragment key={k}>{p}</Fragment>);
  };
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith("```")) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) body.push(lines[i++]);
      i++;
      blocks.push(<pre key={i}>{body.join("\n")}</pre>);
    } else if (/^\s*([-*]|\d+\.)\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l);
      const items: string[] = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, ""));
      const L = ordered ? "ol" : "ul";
      blocks.push(<L key={i}>{items.map((t, k) => <li key={k}>{inline(t)}</li>)}</L>);
    } else if (/^#{1,4}\s/.test(l)) {
      blocks.push(<h4 key={i}>{inline(l.replace(/^#+\s/, ""))}</h4>);
      i++;
    } else if (!l.trim()) {
      i++;
    } else {
      const para: string[] = [];
      while (i < lines.length && lines[i].trim() && !/^(```|#{1,4}\s|\s*([-*]|\d+\.)\s+)/.test(lines[i])) para.push(lines[i++]);
      blocks.push(<p key={i}>{inline(para.join(" "))}</p>);
    }
  }
  return <div className="msg-text">{blocks}</div>;
}
