import { useEffect, useMemo, useRef, useState } from "react";
import { api, Ev, SessionDetail, Status } from "./api";
import { useJob } from "./hooks";
import { Bar, Bench, Md, progressLine } from "./ui";

const MODELS = [
  { id: "claude-opus-5-5", label: "Opus 5.5" },
  { id: "claude-sonnet-5-5", label: "Sonnet 5.5" },
];

const STARTERS = [
  { title: "Sort cubes into a bin", prompt: "Train the sort_cubes skill (put the red, green or blue cube in the bin) until the student succeeds at least 90% of the time in simulation, then add it to the skill library." },
  { title: "Teach a stacking skill", prompt: "Get stack_cubes working: check the teacher, record demos, train a student and improve it with DAgger until it's reliable. Report the numbers." },
  { title: "Rebuild my table from a photo", prompt: "Here's a photo of my table. Rebuild it in simulation as a new task and train a skill to pick up the object in it.", photo: true },
  { title: "Get ready for the real arm", prompt: "Check my SO-101 setup and tell me what's still missing before I can run a skill on the real arm." },
];

function phrase(name: string, a: Record<string, any>): string {
  const t = a.task ? ` ${a.task}` : "";
  switch (name) {
    case "list_tasks": return "Looked at the tasks";
    case "get_task": return `Read${t}`;
    case "create_task": return `Created task ${a.name} from ${a.template}`;
    case "update_task": return `Edited${t} task settings`;
    case "set_scene": return `Edited the${t} scene`;
    case "write_teacher": return `Wrote the${t} teacher`;
    case "render_scene": return `Rendered${t}${a.seed != null ? `, seed ${a.seed}` : ""}`;
    case "check_teacher": return `Checked the${t} teacher on ${a.episodes} episodes`;
    case "inspect_episode": return `Replayed the ${a.controller} on${t}, seed ${a.seed}`;
    case "record_demos": return `Recorded ${a.episodes} teacher demos for${t}`;
    case "clear_demos": return `Deleted ${a.source === "all" ? "all" : a.source} episodes of${t}`;
    case "train_student": return `Trained a student for${t}${a.steps ? ` (${a.steps.toLocaleString()} steps)` : ""}`;
    case "evaluate_student": return `Evaluated${t}${a.version ? ` v${a.version}` : ""} on ${a.episodes} episodes`;
    case "run_dagger": return `Ran DAgger on${t}, ${a.episodes} episodes`;
    case "promote_skill": return `Added${t} to the skill library`;
    case "list_skills": return "Looked at the skill library";
    case "run_mission": return `Ran a ${a.steps?.length ?? ""}-step mission in ${a.world}`;
    case "robot_status": return "Checked the robot setup";
    case "run_on_robot": return `${a.dry_run ? "Dry run of" : "Ran"}${t} on the real robot`;
    default: return name;
  }
}

function resultNote(name: string, content: string, isErr: boolean): string {
  if (isErr) return content.split("\n")[0].slice(0, 140);
  try {
    const j = JSON.parse(content);
    if (name === "check_teacher" || name === "evaluate_student") return `${Math.round(j.success_rate * 100)}% of ${j.episodes}`;
    if (name === "record_demos") return `${j.saved} saved`;
    if (name === "train_student") return `v${j.version}${j.metrics?.final_l1 != null ? `, loss ${j.metrics.final_l1.toFixed(3)}` : ""}`;
    if (name === "run_dagger") return `student ${Math.round(j.student_success_rate * 100)}%`;
    if (name === "run_mission") return j.summary ?? "";
    if (name === "promote_skill") return j.name;
  } catch {}
  return content.length < 60 ? content : "";
}

type Step = { kind: "step"; id: string; name: string; input: any; result?: { content: string; is_error: boolean };
  images: string[]; videos: string[]; progress: Ev[] };
type Item =
  | { kind: "user"; text: string; images: string[] }
  | { kind: "thinking"; text: string }
  | { kind: "text"; text: string }
  | Step
  | { kind: "approval"; id: string; title: string; detail: string; job: string; result?: boolean | null }
  | { kind: "error"; text: string }
  | { kind: "note"; text: string };

function build(events: Ev[]): Item[] {
  const items: Item[] = [];
  let pendingImgs: string[] = [];
  const steps = new Map<string, Step>();
  const openStep = () => [...steps.values()].reverse().find((s) => !s.result);
  for (const e of events) {
    if (e.type === "agent") {
      if (e.kind === "user_image") pendingImgs = e.urls;
      else if (e.kind === "user") { items.push({ kind: "user", text: e.content, images: pendingImgs }); pendingImgs = []; }
      else if (e.kind === "thinking") items.push({ kind: "thinking", text: e.content });
      else if (e.kind === "text") items.push({ kind: "text", text: e.content });
      else if (e.kind === "tool_call") {
        const s: Step = { kind: "step", id: e.id, name: e.name, input: e.input ?? {}, images: [], videos: [], progress: [] };
        steps.set(e.id, s); items.push(s);
      } else if (e.kind === "tool_result") { const s = steps.get(e.id); if (s) s.result = { content: e.content, is_error: e.is_error }; }
      else if (e.kind === "images") openStep()?.images.push(...e.urls);
      else if (e.kind === "videos") (openStep() ?? [...steps.values()].pop())?.videos.push(...e.urls);
    } else if (e.type === "progress" || e.type === "train") openStep()?.progress.push(e);
    else if (e.type === "approval") items.push({ kind: "approval", id: e.id, title: e.title, detail: e.detail, job: e.job });
    else if (e.type === "approval_result") {
      const a = items.find((x) => x.kind === "approval" && x.id === e.id) as any;
      if (a) a.result = e.approved;
    } else if (e.type === "error") items.push({ kind: "error", text: e.msg });
    else if (e.type === "log" && /limit|Stopped/.test(e.msg)) items.push({ kind: "note", text: e.msg });
  }
  return items;
}

function StepView({ s, running, jobId }: { s: Step; running: boolean; jobId?: string | null }) {
  const live = running && !s.result;
  const p = progressLine(s.progress, null);
  const note = s.result ? resultNote(s.name, s.result.content, s.result.is_error) : "";
  return (
    <div className={`step ${live ? "running" : ""} ${s.result?.is_error ? "error" : ""}`}>
      <div className="step-head">
        <span className="what">{phrase(s.name, s.input)}</span>
        <span className="state">{live ? "running" : s.result ? (s.result.is_error ? "failed" : note) : "stopped"}</span>
      </div>
      {live && s.progress.length > 0 && <><Bar frac={p.frac} yellow /><div className="faint">{p.text}</div></>}
      {(s.images.length > 0 || s.videos.length > 0) && (
        <div className="step-media">
          {s.images.map((u) => <a key={u} href={u} target="_blank" rel="noreferrer"><img src={u} alt="" /></a>)}
          {s.videos.map((u) => <video key={u} src={`${u}#t=0.1`} controls muted loop playsInline preload="metadata" />)}
        </div>
      )}
      {s.result && (
        <details>
          <summary>Details</summary>
          {Object.keys(s.input).length > 0 && <pre>{JSON.stringify(s.input, null, 1).slice(0, 4000)}</pre>}
          <pre>{s.result.content}</pre>
        </details>
      )}
      {jobId && null}
    </div>
  );
}

export function Composer({ onSend, running, onStop, hasKey, autoFocus, initial, wantPhoto, onPhotoPrompted }: {
  onSend: (text: string, model: string, photo: File | null) => Promise<void>; running: boolean; onStop?: () => void;
  hasKey: boolean; autoFocus?: boolean; initial?: string; wantPhoto?: boolean; onPhotoPrompted?: () => void;
}) {
  const [text, setText] = useState(initial ?? "");
  const [model, setModel] = useState(MODELS[0].id);
  const [photo, setPhoto] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const ta = useRef<HTMLTextAreaElement>(null);
  const file = useRef<HTMLInputElement>(null);
  useEffect(() => { if (initial != null) { setText(initial); ta.current?.focus(); } }, [initial]);
  useEffect(() => { if (wantPhoto) { file.current?.click(); onPhotoPrompted?.(); } }, [wantPhoto, onPhotoPrompted]);
  useEffect(() => {
    const t = ta.current;
    if (t) { t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, 260)}px`; }
  }, [text]);
  const send = async () => {
    if (!text.trim() || busy) return;
    setBusy(true); setErr(null);
    try { await onSend(text.trim(), model, photo); setText(""); setPhoto(null); }
    catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  };
  return (
    <div>
      <div className="composer">
        <textarea ref={ta} value={text} autoFocus={autoFocus} rows={2} aria-label="Message to tensquared"
          placeholder={running ? "Add a note for tensquared. It reads it after the current step." : "Tell tensquared what the robot should learn"}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
        <div className="composer-bar">
          <input ref={file} type="file" accept="image/*" hidden onChange={(e) => setPhoto(e.target.files?.[0] ?? null)} />
          {!running && <button className="btn ghost small" onClick={() => file.current?.click()} title="Attach a photo of your real scene">Attach photo</button>}
          {photo && <span className="attach-chip">{photo.name}<button aria-label="Remove photo" onClick={() => setPhoto(null)}>×</button></span>}
          {!running && (
            <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
              {MODELS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          )}
          {running && onStop && <button className="btn small danger" onClick={onStop}>Stop tensquared</button>}
          <button className="btn primary send" disabled={!text.trim() || busy || !hasKey} onClick={send}>
            {running ? "Send note" : "Send"}
          </button>
        </div>
      </div>
      {err && <p className="error-line" style={{ marginTop: 8 }}>{err}</p>}
    </div>
  );
}

function KeyBox({ onSaved }: { onSaved: () => void }) {
  const [k, setK] = useState("");
  const [err, setErr] = useState<string | null>(null);
  return (
    <div className="keybox">
      <div><b>Add your Anthropic API key to talk to tensquared.</b> <span className="muted">It stays in this server's memory and isn't saved to disk. You can also start the server with ANTHROPIC_API_KEY set.</span></div>
      <div className="row">
        <input className="input" style={{ flex: 1, minWidth: 220 }} type="password" placeholder="sk-ant-…" value={k} onChange={(e) => setK(e.target.value)} aria-label="Anthropic API key" />
        <button className="btn" disabled={!k} onClick={async () => { try { await api.setKey(k); setK(""); onSaved(); } catch (e: any) { setErr(e.message); } }}>Save key</button>
      </div>
      {err && <span className="error-line">{err}</span>}
    </div>
  );
}

const tok = (n: number) => (n < 1000 ? String(n) : `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}k`);

export function AgentPage({ status, sessionId, openSession, reloadStatus, reloadSessions, onStop }: {
  status: Status | null; sessionId: string | null; openSession: (id: string | null) => void;
  reloadStatus: () => void; reloadSessions: () => void; onStop: (id: string) => void;
}) {
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [starter, setStarter] = useState<{ prompt: string; photo?: boolean } | null>(null);
  const [focusTask, setFocusTask] = useState<string | null>(null);
  const runningJob = detail?.running_job ?? null;
  const { events: liveEvents, job: liveJob } = useJob(runningJob, 600);
  const bottom = useRef<HTMLDivElement>(null);

  const load = () => { if (sessionId) api.session(sessionId).then(setDetail).catch(() => setDetail(null)); else setDetail(null); };
  useEffect(load, [sessionId]);
  useEffect(() => {
    if (liveJob && liveJob.status !== "running") { load(); reloadSessions(); reloadStatus(); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [liveJob?.status]);

  const history = useMemo(() => (detail?.events ?? []).filter((e) => e.job !== runningJob), [detail, runningJob]);
  const all = useMemo<Ev[]>(() => [...history, ...liveEvents.map((e) => ({ ...e, job: runningJob }))], [history, liveEvents, runningJob]);
  const items = useMemo(() => build(all), [all]);
  const running = !!runningJob && liveJob?.status !== "done" && liveJob?.status !== "failed" && liveJob?.status !== "cancelled";

  // Streaming text since the last complete block, and what tensquared is doing right now.
  const { streaming, statusText } = useMemo(() => {
    let buf = "", st = "";
    for (const e of liveEvents) {
      if (e.type === "agent_delta" && e.kind === "text") buf += e.text;
      else if (e.type === "agent" && ["text", "thinking", "tool_call"].includes(e.kind)) buf = "";
      else if (e.type === "agent_status") st = e.status === "thinking" ? "Thinking" : e.status === "writing" ? `Preparing ${e.tool}` : e.status === "running" ? "" : "";
    }
    return { streaming: buf, statusText: st };
  }, [liveEvents]);

  useEffect(() => {
    const t = [...all].reverse().find((e) => e.type === "agent" && e.kind === "tool_call" && e.input?.task);
    if (t) setFocusTask(t.input.task);
  }, [all]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [items.length, streaming.length]);

  const send = async (text: string, model: string, photo: File | null) => {
    const fd = new FormData();
    fd.append("prompt", text);
    if (photo) fd.append("photo", photo);
    if (!sessionId) {
      fd.append("model", model);
      const r = await api.newSession(fd);
      openSession(r.session);
      reloadSessions();
    } else {
      await api.message(sessionId, fd);
      load();
    }
    reloadStatus();
  };
  const hasKey = !!status?.has_api_key;
  const otherJob = status?.active_job && status.active_job.id !== runningJob ? status.active_job : null;

  return (
    <div className="agent">
      <section className="convo-col" aria-label="Conversation with tensquared">
        {!sessionId ? (
          <div className="convo">
            <div className="welcome">
              <h1>What should the robot learn?</h1>
              <p>Describe a skill for your SO-101. tensquared builds the simulation, writes a teacher, records demos, trains a student policy and improves it until it works, then adds it to your skill library.</p>
              {!hasKey && <KeyBox onSaved={reloadStatus} />}
              {otherJob && <p className="warning">A {otherJob.kind} job is running. tensquared can start once it finishes or you stop it.</p>}
              <Composer onSend={send} running={false} hasKey={hasKey} autoFocus initial={starter?.prompt}
                wantPhoto={!!starter?.photo} onPhotoPrompted={() => setStarter((s) => s && { ...s, photo: false })} />
              <div className="starters">
                {STARTERS.map((s) => (
                  <button key={s.title} className="starter" onClick={() => setStarter({ prompt: s.prompt, photo: s.photo })}>
                    <b>{s.title}</b><span>{s.prompt.length > 92 ? s.prompt.slice(0, 90) + "…" : s.prompt}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <>
            <header className="convo-head">
              <h1>{detail?.title ?? "…"}</h1>
              {detail?.usage && <span className="usage num">{tok(detail.usage.input + detail.usage.cache_read)} tokens in, {tok(detail.usage.output)} out</span>}
            </header>
            <div className="convo">
              <div className="convo-inner">
                {items.map((it, i) => {
                  if (it.kind === "user") return (
                    <div key={i} className="msg-user">{it.images.map((u) => <img key={u} src={u} alt="Attached photo" />)}{it.text}</div>);
                  if (it.kind === "thinking") return (
                    <details key={i} className="thinking"><summary>Thought about it</summary><p>{it.text}</p></details>);
                  if (it.kind === "text") return <Md key={i} text={it.text} />;
                  if (it.kind === "step") return <StepView key={it.id} s={it} running={running} />;
                  if (it.kind === "approval") {
                    const pending = it.result == null && running && it.job === runningJob;
                    return (
                      <div key={i} className={`approval ${pending ? "" : "resolved"}`}>
                        <h3>{it.title}</h3>
                        <div>{it.detail}</div>
                        {pending ? (
                          <div className="row">
                            <button className="btn primary" onClick={() => api.inbox(runningJob!, { cmd: "approval", id: it.id, approve: true })}>Approve this run</button>
                            <button className="btn" onClick={() => api.inbox(runningJob!, { cmd: "approval", id: it.id, approve: false })}>Don't run</button>
                          </div>
                        ) : <div className="faint" style={{ marginTop: 6 }}>{it.result ? "Approved" : "Not approved"}</div>}
                      </div>
                    );
                  }
                  if (it.kind === "error") return <div key={i} className="error-line">{it.text}</div>;
                  return <div key={i} className="faint">{it.text}</div>;
                })}
                {running && streaming && <Md text={streaming} />}
                {running && !streaming && <div className="status-line"><span className="pulse" />{statusText || "Working"}</div>}
                <div ref={bottom} />
              </div>
            </div>
          </>
        )}
        {sessionId && (
          <div className="composer-wrap">
            {!hasKey && <KeyBox onSaved={reloadStatus} />}
            <div style={{ maxWidth: 760, margin: "0 auto" }}>
              <Composer onSend={send} running={running} hasKey={hasKey} onStop={runningJob ? () => onStop(runningJob) : undefined} />
            </div>
          </div>
        )}
      </section>
      <Bench status={status} focusTask={focusTask} onStop={onStop} />
    </div>
  );
}
