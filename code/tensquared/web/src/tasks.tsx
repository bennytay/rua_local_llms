import { Fragment, useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ago, api, pct, Status, TaskDetail, Version, videoUrl } from "./api";
import { lastOf, useJob, usePoll } from "./hooks";
import { Bar, JobPanel, Reasons, Videos } from "./ui";

type Ctx = { status: Status | null; reloadStatus: () => void; toast: (m: string) => void; onStop: (id: string) => void };

function goalText(g: any) {
  if (!g) return "";
  if (g.type === "lift") return `lift ${g.object} ${Math.round((g.height ?? 0.05) * 100)} cm`;
  if (g.type === "in_fixture") return `${g.object} in ${g.fixture}`;
  return `${g.object} on ${g.base}`;
}

export function TasksPage({ status, open, reloadStatus, toast }: Ctx & { open: (t: string) => void }) {
  const [creating, setCreating] = useState(false);
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Tasks</h1>
          <p>Each task is a simulated scene, a teacher that solves it with perfect knowledge, and the student policies trained from it.</p>
        </div>
        <div className="actions"><button className="btn primary" onClick={() => setCreating(true)}>New task</button></div>
      </div>
      {creating && <NewTask status={status} onDone={(t) => { setCreating(false); reloadStatus(); if (t) open(t); }} toast={toast} />}
      <div className="task-list">
        <div className="task-row" style={{ cursor: "default", background: "none" }} aria-hidden="true">
          <span className="faint">Task</span><span className="faint">Teacher</span><span className="faint hide-s">Episodes</span>
          <span className="faint hide-s">Versions</span><span className="faint">Student</span><span />
        </div>
        {status?.tasks.map((t) => (
          <button key={t.name} className="task-row" onClick={() => open(t.name)}>
            <div style={{ minWidth: 0 }}>
              <div className="title">{t.title}</div>
              <div className="sub">“{t.instruction}”{Object.keys(t.variables).length ? `, ${Object.values(t.variables)[0].length} variants` : ""}</div>
            </div>
            <span className="cell">{pct(t.teacher_success)}</span>
            <span className="cell hide-s">{t.episodes}</span>
            <span className="cell hide-s">{t.versions}{t.training && <small>training</small>}</span>
            <span className="cell">{t.best ? pct(t.best.success_rate) : "–"}{t.best && <small>v{t.best.version}</small>}</span>
            <span className="faint">›</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function NewTask({ status, onDone, toast }: { status: Status | null; onDone: (t: string | null) => void; toast: (m: string) => void }) {
  const [name, setName] = useState("");
  const [template, setTemplate] = useState("pick_cube");
  const [instruction, setInstruction] = useState("");
  const [err, setErr] = useState<string | null>(null);
  return (
    <div className="panel" style={{ marginBottom: 16 }}>
      <h2>New task</h2>
      <div className="row" style={{ alignItems: "end" }}>
        <label className="field">Name<input className="input" value={name} placeholder="pick_blue_block" onChange={(e) => setName(e.target.value)} /></label>
        <label className="field">Start from
          <select className="input" value={template} onChange={(e) => setTemplate(e.target.value)}>
            {Object.entries(status?.templates ?? {}).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </label>
        <label className="field" style={{ flex: 1, minWidth: 240 }}>Instruction (optional)
          <input className="input" value={instruction} placeholder="Leave empty to keep the template's" onChange={(e) => setInstruction(e.target.value)} /></label>
        <button className="btn primary" disabled={!name} onClick={async () => {
          try { await api.createTask({ name, template, instruction: instruction || undefined }); toast(`Created ${name}`); onDone(name); }
          catch (e: any) { setErr(e.message); }
        }}>Create task</button>
        <button className="btn ghost" onClick={() => onDone(null)}>Cancel</button>
      </div>
      {err && <p className="error-line">{err}</p>}
      <p className="faint" style={{ marginBottom: 0 }}>Then edit its scene and teacher, or ask tensquared to adapt it for you.</p>
    </div>
  );
}

const TABS = ["Overview", "Scene", "Teacher", "Data", "Training", "Evaluation"] as const;

export function TaskPage({ name, status, reloadStatus, toast, onStop, back }: Ctx & { name: string; back: () => void }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Overview");
  const active = status?.active_job;
  const mine = active && active.task === name ? active : null;
  const [d, err, reload] = usePoll(() => api.task(name), mine ? 4000 : 0, [name, mine?.id]);
  useEffect(() => { if (!mine) reload(); }, [mine?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async (kind: string, args: Record<string, any> = {}) => {
    try { await api.startJob(name, kind, args); reloadStatus(); }
    catch (e: any) { toast(e.message); }
  };
  if (err) return <div className="page"><p className="error-line">{err}</p></div>;
  if (!d) return <div className="page faint">Loading…</div>;
  const busy = !!active;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <button className="btn ghost small" onClick={back} style={{ marginLeft: -9 }}>‹ Tasks</button>
          <h1>{d.card.title}</h1>
          <p>“{d.task.instruction}”{Object.keys(d.card.variables).length > 0 && <> with {Object.entries(d.card.variables).map(([k, v]) => `${k} = ${v.join(", ")}`).join("; ")}</>}. Done when: {goalText(d.task.goal)}.</p>
        </div>
      </div>
      {mine && <div style={{ marginBottom: 16, maxWidth: 560 }}><JobPanel job={mine} onStop={() => onStop(mine.id)} /></div>}
      <div className="tabs" role="tablist">
        {TABS.map((t) => <button key={t} role="tab" className="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}
      </div>
      {tab === "Overview" && <Overview d={d} run={run} busy={busy} toast={toast} reload={reload} />}
      {tab === "Scene" && <SceneTab d={d} reload={reload} toast={toast} />}
      {tab === "Teacher" && <TeacherTab d={d} reload={reload} run={run} busy={busy} toast={toast} />}
      {tab === "Data" && <DataTab d={d} run={run} busy={busy} reload={reload} toast={toast} />}
      {tab === "Training" && <TrainTab d={d} run={run} busy={busy} status={status} activeId={mine?.kind === "train" || mine?.kind === "loop" ? mine.id : null} />}
      {tab === "Evaluation" && <EvalTab d={d} run={run} busy={busy} toast={toast} reloadStatus={reloadStatus} />}
    </div>
  );
}

function Overview({ d, run, busy, toast, reload }: { d: TaskDetail; run: (k: string, a?: any) => void; busy: boolean; toast: (m: string) => void; reload: () => void }) {
  const [seed, setSeed] = useState(0);
  const [rounds, setRounds] = useState(2);
  const c = d.card;
  const dagger = d.data.by_source.dagger?.episodes ?? 0;
  const steps = [
    { t: "Scene", s: `${d.scene.objects.length} object${d.scene.objects.length === 1 ? "" : "s"}${d.scene.fixtures?.length ? `, ${d.scene.fixtures.length} fixture` : ""}`, done: true },
    { t: "Teacher", s: c.teacher_success == null ? "not checked" : `${pct(c.teacher_success)} success`, done: (c.teacher_success ?? 0) >= 0.9 },
    { t: "Demos", s: `${d.data.by_source.teacher?.episodes ?? 0} teacher episodes`, done: (d.data.by_source.teacher?.episodes ?? 0) > 0 },
    { t: "Student", s: c.best ? `v${c.best.version}, ${pct(c.best.success_rate)}` : "not trained", done: !!c.best },
    { t: "DAgger", s: dagger ? `${dagger} corrected episodes` : "none yet", done: dagger > 0 },
  ];
  return (
    <div className="stack">
      <div className="pipeline">
        {steps.map((s, i) => (
          <div key={s.t} className={s.done ? "done" : "todo"}>
            <div className="n">{i + 1}</div><div className="t">{s.t}</div><div className="s">{s.s}</div>
          </div>
        ))}
      </div>
      <div className="grid2">
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <h2 style={{ margin: 0 }}>Start state</h2>
            <button className="btn small" onClick={() => setSeed((s) => s + 1)}>Another start state</button>
          </div>
          <Preview task={c.name} seed={seed} />
        </div>
        <div className="panel">
          <h2>Run the loop</h2>
          <p className="muted" style={{ marginTop: 0 }}>Records teacher demos if there are none, trains the student, then repeats DAgger, retrain and evaluate. Stops early at 95%.</p>
          <div className="row" style={{ alignItems: "end" }}>
            <label className="field">Rounds<input className="input" type="number" min={1} max={10} value={rounds} onChange={(e) => setRounds(+e.target.value)} style={{ width: 80 }} /></label>
            <button className="btn primary" disabled={busy} onClick={() => run("loop", { rounds, demos: 100, dagger_n: 30, eval_n: 30 })}>Run loop</button>
          </div>
          <p className="faint">Each round takes about 10 to 20 minutes on this Mac, mostly training.</p>
          <h3 style={{ marginTop: 18 }}>Or one step at a time</h3>
          <div className="row">
            <button className="btn" disabled={busy} onClick={() => run("teacher-check", { n: 30 })}>Check teacher</button>
            <button className="btn" disabled={busy} onClick={() => run("demos", { n: 60 })}>Record 60 demos</button>
            <button className="btn" disabled={busy || !d.data.episodes} onClick={() => run("train", {})}>Train</button>
            <button className="btn" disabled={busy || !c.versions} onClick={() => run("eval", { n: 30 })}>Evaluate</button>
            <button className="btn" disabled={busy || !c.versions} onClick={() => run("dagger", { n: 30 })}>DAgger</button>
          </div>
          {c.best && (
            <div style={{ marginTop: 18 }}>
              <h3>Skill library</h3>
              <button className="btn" onClick={async () => { try { const s = await api.promote({ task: c.name, version: c.best!.version }); toast(`Added ${s.name} v${s.version} to the skill library`); reload(); } catch (e: any) { toast(e.message); } }}>
                Add v{c.best.version} to the skill library
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function Preview({ task, seed, bump = 0 }: { task: string; seed: number; bump?: number }) {
  const q = `seed=${seed}&b=${bump}`;
  return (
    <div className="preview-pair">
      <img src={`/api/tasks/${task}/preview.png?${q}&cam=view`} alt="Overview of the simulated scene" />
      <div className="cams">
        <img src={`/api/tasks/${task}/preview.png?${q}&cam=front`} alt="Front camera" title="Front camera (what the student sees)" style={{ imageRendering: "pixelated" }} />
        <img src={`/api/tasks/${task}/preview.png?${q}&cam=wrist`} alt="Wrist camera" title="Wrist camera (what the student sees)" style={{ imageRendering: "pixelated" }} />
      </div>
    </div>
  );
}

function JsonEditor({ initial, onSave, label }: { initial: any; onSave: (doc: any) => Promise<void>; label: string }) {
  const [text, setText] = useState(JSON.stringify(initial, null, 2));
  const [msg, setMsg] = useState<{ ok: boolean; t: string } | null>(null);
  useEffect(() => setText(JSON.stringify(initial, null, 2)), [initial]);
  return (
    <div className="stack">
      <textarea className="code-editor" value={text} spellCheck={false} aria-label={label} onChange={(e) => setText(e.target.value)} />
      <div className="row">
        <button className="btn primary" onClick={async () => {
          try { await onSave(JSON.parse(text)); setMsg({ ok: true, t: "Saved" }); }
          catch (e: any) { setMsg({ ok: false, t: e.message }); }
        }}>Save {label}</button>
        {msg && <span className={msg.ok ? "faint" : "error-line"}>{msg.t}</span>}
      </div>
    </div>
  );
}

function SceneTab({ d, reload, toast }: { d: TaskDetail; reload: () => void; toast: (m: string) => void }) {
  const [seed, setSeed] = useState(0);
  const [bump, setBump] = useState(0);
  return (
    <div className="grid2">
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
          <h2 style={{ margin: 0 }}>Preview</h2>
          <div className="row"><span className="faint num">seed {seed}</span><button className="btn small" onClick={() => setSeed((s) => s + 1)}>Next</button></div>
        </div>
        <Preview task={d.card.name} seed={seed} bump={bump} />
        <p className="faint">Objects and fixtures spawn at random inside their ranges every episode, and colours, lighting and the camera are jittered so the student doesn't overfit to one look.</p>
      </div>
      <div className="stack">
        <div className="panel">
          <h2>scene.json</h2>
          <JsonEditor initial={d.scene} label="scene" onSave={async (doc) => { await api.putScene(d.card.name, doc); setBump((b) => b + 1); reload(); toast("Scene saved"); }} />
        </div>
        <div className="panel">
          <h2>task.json</h2>
          <JsonEditor initial={d.task} label="task settings" onSave={async (doc) => { await api.putTask(d.card.name, doc); reload(); toast("Task settings saved"); }} />
        </div>
      </div>
    </div>
  );
}

function TeacherTab({ d, reload, run, busy, toast }: { d: TaskDetail; reload: () => void; run: (k: string, a?: any) => void; busy: boolean; toast: (m: string) => void }) {
  const [src, setSrc] = useState(d.teacher);
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => setSrc(d.teacher), [d.teacher]);
  const ev = d.teacher_eval;
  return (
    <div className="grid2">
      <div className="panel">
        <h2>teacher.py</h2>
        <p className="muted" style={{ marginTop: 0 }}>The teacher reads exact object positions from the simulator. It must decide from the current state alone, so it can take over from wherever the student ends up.</p>
        <textarea className="code-editor" value={src} spellCheck={false} aria-label="Teacher source" onChange={(e) => setSrc(e.target.value)} style={{ minHeight: 360 }} />
        <div className="row" style={{ marginTop: 10 }}>
          <button className="btn primary" disabled={src === d.teacher} onClick={async () => {
            try { await api.putTeacher(d.card.name, src); setMsg(null); reload(); toast("Teacher saved"); } catch (e: any) { setMsg(e.message); }
          }}>Save teacher</button>
          <button className="btn" disabled={busy} onClick={() => run("teacher-check", { n: 30 })}>Check teacher</button>
          {msg && <span className="error-line">{msg}</span>}
        </div>
      </div>
      <div className="panel">
        <h2>Last check</h2>
        {ev ? (
          <>
            <div className="row" style={{ alignItems: "baseline" }}><span className="num" style={{ fontSize: 34 }}>{pct(ev.success_rate)}</span><span className="faint">of {ev.episodes} held-out start states, {ago(ev.time)}</span></div>
            <h3 style={{ marginTop: 14 }}>Failures</h3>
            <Reasons reasons={ev.failure_reasons} total={ev.episodes} />
            <h3 style={{ marginTop: 14 }}>Videos</h3>
            <Videos urls={d.teacher_videos.map((v) => videoUrl(d.card.name, "teacher", v))} />
          </>
        ) : <p className="faint">Not checked yet.</p>}
      </div>
    </div>
  );
}

function DataTab({ d, run, busy, reload, toast }: { d: TaskDetail; run: (k: string, a?: any) => void; busy: boolean; reload: () => void; toast: (m: string) => void }) {
  const [n, setN] = useState(60);
  const [sel, setSel] = useState<number | null>(null);
  const label: Record<string, string> = { teacher: "Teacher demos", dagger: "DAgger corrections", real: "Real teleoperation" };
  return (
    <div className="stack">
      <div className="grid2">
        <div className="panel">
          <h2>Dataset</h2>
          <table className="table">
            <thead><tr><th>Source</th><th>Episodes</th><th>Steps</th></tr></thead>
            <tbody>
              {Object.entries(d.data.by_source).map(([k, v]) => <tr key={k}><td>{label[k] ?? k}</td><td className="num">{v.episodes}</td><td className="num">{v.steps.toLocaleString()}</td></tr>)}
              <tr><td><b>Total</b></td><td className="num">{d.data.episodes}</td><td className="num">{d.data.steps.toLocaleString()}</td></tr>
            </tbody>
          </table>
          <p className="faint">{(d.data.bytes / 1e6).toFixed(1)} MB on disk. Each step stores both camera images, the joint state and the action label.</p>
          {Object.keys(d.data.by_instruction).length > 1 && (
            <>
              <h3>By instruction</h3>
              {Object.entries(d.data.by_instruction).map(([k, v]) => <div key={k} className="row" style={{ justifyContent: "space-between" }}><span>“{k}”</span><span className="num">{v}</span></div>)}
            </>
          )}
        </div>
        <div className="panel">
          <h2>Record</h2>
          <div className="row" style={{ alignItems: "end" }}>
            <label className="field">Teacher demos<input className="input" type="number" min={1} max={400} value={n} onChange={(e) => setN(+e.target.value)} style={{ width: 90 }} /></label>
            <button className="btn primary" disabled={busy} onClick={() => run("demos", { n })}>Record demos</button>
          </div>
          <p className="faint">Failed teacher attempts are thrown away. Real-robot demos are recorded on the Robot page with a leader arm.</p>
          <h3 style={{ marginTop: 16 }}>Delete</h3>
          <div className="row">
            {["dagger", "real", "all"].map((s) => (
              <button key={s} className="btn danger small" disabled={busy || (s !== "all" && !d.data.by_source[s])} onClick={async () => {
                if (!confirm(`Delete ${s === "all" ? "every episode" : `all ${label[s]}`} in ${d.card.name}? This can't be undone.`)) return;
                try { await api.clearData(d.card.name, s); reload(); toast("Deleted"); } catch (e: any) { toast(e.message); }
              }}>{s === "all" ? "Delete everything" : `Delete ${label[s]}`}</button>
            ))}
          </div>
        </div>
      </div>
      <div className="panel">
        <h2>Recent episodes</h2>
        {!d.data.recent.length ? <p className="faint">No episodes yet.</p> : (
          <table className="table">
            <thead><tr><th>#</th><th>Source</th><th>Instruction</th><th>Steps</th><th>Outcome</th></tr></thead>
            <tbody>
              {d.data.recent.map((e) => (
                <Fragment key={e.id}>
                  <tr className={`click ${sel === e.id ? "sel" : ""}`} onClick={() => setSel(sel === e.id ? null : e.id)}>
                    <td className="num">{e.id}</td><td>{label[e.source] ?? e.source}</td><td>{e.instruction ?? ""}</td>
                    <td className="num">{e.steps}</td><td>{e.success ? <span className="chip ok">success</span> : <span className="chip bad">failed</span>}</td>
                  </tr>
                  {sel === e.id && (
                    <tr key={`s${e.id}`}><td colSpan={5}>
                      <div className="faint" style={{ marginBottom: 4 }}>Front camera, what the student learns from:</div>
                      <img className="strip" src={`/api/tasks/${d.card.name}/episodes/${e.id}/strip.png?cam=front`} alt="Front camera frames" />
                      <img className="strip" style={{ marginTop: 6 }} src={`/api/tasks/${d.card.name}/episodes/${e.id}/strip.png?cam=wrist`} alt="Wrist camera frames" />
                    </td></tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

function TrainTab({ d, run, busy, status, activeId }: { d: TaskDetail; run: (k: string, a?: any) => void; busy: boolean; status: Status | null; activeId: string | null }) {
  const [policy, setPolicy] = useState(d.task.policy ?? "act");
  const [steps, setSteps] = useState(6000);
  const [scratch, setScratch] = useState(false);
  const { events } = useJob(activeId, 1500);
  const live = useMemo(() => events.filter((e) => e.type === "train").map((e) => ({ step: e.step, l1: e.l1 })), [events]);
  const latest = [...d.versions].reverse()[0];
  const curve = live.length ? live : (latest?.train_log ?? []).map((r) => ({ step: r.step, l1: r.l1 }));
  const pol = status?.policies.find((p) => p.name === policy);
  const lastTrain = lastOf(events, "train");
  return (
    <div className="grid2">
      <div className="panel">
        <h2>Train a student</h2>
        <div className="stack">
          <label className="field">Policy
            <select className="input" value={policy} onChange={(e) => setPolicy(e.target.value)}>
              {status?.policies.map((p) => <option key={p.name} value={p.name}>{p.label}</option>)}
            </select>
          </label>
          {pol && <p className="faint" style={{ margin: 0 }}>{pol.description}</p>}
          <div className="row" style={{ alignItems: "end" }}>
            <label className="field">Steps<input className="input" type="number" min={100} max={20000} step={500} value={steps} onChange={(e) => setSteps(+e.target.value)} style={{ width: 110 }} /></label>
            <label className="row" style={{ gap: 6 }}><input type="checkbox" checked={scratch} onChange={(e) => setScratch(e.target.checked)} />From scratch</label>
            <button className="btn primary" disabled={busy || !d.data.episodes} onClick={() => run("train", { steps, policy, from_scratch: scratch })}>Train v{Math.max(0, ...d.versions.map((v) => v.version)) + 1}</button>
          </div>
          <p className="faint" style={{ margin: 0 }}>Without "from scratch", training fine-tunes the latest version, which is faster after DAgger. About 0.15 s per step on this Mac.</p>
        </div>
      </div>
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2 style={{ margin: 0 }}>Loss</h2>
          <span className="faint">{live.length ? `live, step ${lastTrain?.step}` : latest ? `v${latest.version}` : ""}</span>
        </div>
        {curve.length ? (
          <div style={{ height: 220, marginTop: 10 }}>
            <ResponsiveContainer>
              <LineChart data={curve} margin={{ left: -18, right: 8, top: 6 }}>
                <CartesianGrid stroke="var(--rule-2)" vertical={false} />
                <XAxis dataKey="step" tick={{ fontSize: 11, fill: "var(--ink-3)" }} stroke="var(--rule)" />
                <YAxis scale="log" domain={["auto", "auto"]} tick={{ fontSize: 11, fill: "var(--ink-3)" }} stroke="var(--rule)" tickFormatter={(v) => v.toFixed(2)} />
                <Tooltip formatter={(v: any) => Number(v).toFixed(4)} labelFormatter={(l) => `step ${l}`} />
                <Line dataKey="l1" stroke="var(--cobalt)" dot={false} strokeWidth={2} isAnimationActive={false} name="L1 loss" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : <p className="faint">No training yet.</p>}
        {live.length > 0 && lastTrain && <Bar frac={lastTrain.step / lastTrain.total} yellow />}
      </div>
      <div className="panel" style={{ gridColumn: "1 / -1" }}>
        <h2>Versions</h2>
        <VersionTable versions={d.versions} />
      </div>
    </div>
  );
}

function VersionTable({ versions, sel, onSel }: { versions: Version[]; sel?: number | null; onSel?: (v: number) => void }) {
  if (!versions.length) return <p className="faint">No versions yet.</p>;
  return (
    <table className="table">
      <thead><tr><th>Version</th><th>Policy</th><th>From</th><th>Episodes</th><th>Steps</th><th>Success</th><th>Inference</th><th>Trained</th></tr></thead>
      <tbody>
        {[...versions].reverse().map((v) => (
          <tr key={v.version} className={`${onSel ? "click" : ""} ${sel === v.version ? "sel" : ""}`} onClick={() => onSel?.(v.version)}>
            <td><b className="num">v{v.version}</b> {v.status !== "trained" && <span className={`chip ${v.status === "training" ? "run" : ""}`}>{v.status === "stopped" ? "stopped early" : v.status}</span>}</td>
            <td>{v.policy}</td><td>{v.parent ?? "scratch"}</td><td className="num">{v.episodes}</td>
            <td className="num">{v.metrics?.steps?.toLocaleString() ?? "–"}</td>
            <td className="num">{v.eval ? pct(v.eval.success_rate) : <span className="faint">not evaluated</span>}</td>
            <td className="num">{v.eval?.inference_ms ? `${v.eval.inference_ms.toFixed(0)} ms` : "–"}</td>
            <td className="faint">{ago(v.created)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function EvalTab({ d, run, busy, toast, reloadStatus }: { d: TaskDetail; run: (k: string, a?: any) => void; busy: boolean; toast: (m: string) => void; reloadStatus: () => void }) {
  const usable = d.versions.filter((v) => v.status === "trained" || v.status === "stopped");
  const [sel, setSel] = useState<number | null>(null);
  const v = usable.find((x) => x.version === sel) ?? [...usable].reverse().find((x) => x.eval) ?? usable[usable.length - 1];
  const [n, setN] = useState(30);
  if (!v) return <p className="empty">Train a student first.</p>;
  const ev = v.eval;
  return (
    <div className="stack">
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
          <h2 style={{ margin: 0 }}>Versions</h2>
          <div className="row">
            <input className="input" type="number" min={1} max={100} value={n} onChange={(e) => setN(+e.target.value)} style={{ width: 70 }} aria-label="Episodes" />
            <button className="btn primary" disabled={busy} onClick={() => run("eval", { n, version: v.version })}>Evaluate v{v.version}</button>
            {v.status === "trained" && <button className="btn" onClick={async () => { try { await api.promote({ task: d.card.name, version: v.version }); toast(`Added v${v.version} to the skill library`); reloadStatus(); } catch (e: any) { toast(e.message); } }}>Add to skill library</button>}
          </div>
        </div>
        <p className="faint" style={{ marginTop: 0 }}>Every version is tested on the same 30 held-out start states, so the numbers compare fairly. Click a row to see it.</p>
        <VersionTable versions={usable} sel={v.version} onSel={setSel} />
      </div>
      {ev ? (
        <div className="grid2">
          <div className="panel">
            <div className="row" style={{ alignItems: "baseline" }}>
              <span className="num" style={{ fontSize: 40, lineHeight: 1 }}>{pct(ev.success_rate)}</span>
              <span className="faint">v{v.version} on {ev.episodes} episodes, {ago(ev.time)}</span>
            </div>
            {ev.by_instruction && Object.keys(ev.by_instruction).length > 1 && (
              <>
                <h3 style={{ marginTop: 16 }}>By instruction</h3>
                {Object.entries(ev.by_instruction).map(([k, b]) => (
                  <div key={k} style={{ marginBottom: 8 }}>
                    <div className="row" style={{ justifyContent: "space-between" }}><span>“{k}”</span><span className="num">{b.success} / {b.episodes}</span></div>
                    <Bar frac={b.success / b.episodes} />
                  </div>
                ))}
              </>
            )}
            <h3 style={{ marginTop: 16 }}>Why it failed</h3>
            <Reasons reasons={ev.failure_reasons} total={ev.episodes} />
            {ev.failures.length > 0 && (
              <details style={{ marginTop: 12 }}><summary className="faint">Failed episodes</summary>
                <table className="table" style={{ marginTop: 6 }}>
                  <thead><tr><th>Seed</th><th>Reason</th><th>Closest (cm)</th><th>Lift (cm)</th></tr></thead>
                  <tbody>{ev.failures.map((f) => <tr key={f.seed}><td className="num">{f.seed}</td><td>{f.reason}</td><td className="num">{f.min_xy_dist_cm}</td><td className="num">{f.max_lift_cm}</td></tr>)}</tbody>
                </table>
              </details>
            )}
          </div>
          <div className="panel">
            <h2>Videos</h2>
            <Videos urls={v.videos.map((x) => videoUrl(d.card.name, v.version, x))} />
          </div>
        </div>
      ) : <p className="empty">v{v.version} hasn't been evaluated yet.</p>}
    </div>
  );
}
