import { useEffect, useState } from "react";
import { api, Ev, RobotInfo, Status } from "./api";
import { lastOf, useJob, usePoll } from "./hooks";
import { Bench } from "./ui";

const JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
const NICE: Record<string, string> = { shoulder_pan: "Shoulder pan", shoulder_lift: "Shoulder lift", elbow_flex: "Elbow", wrist_flex: "Wrist flex", wrist_roll: "Wrist roll", gripper: "Gripper" };

type Ctx = { status: Status | null; reloadStatus: () => void; toast: (m: string) => void; onStop: (id: string) => void };

export function RobotPage({ status, reloadStatus, toast, onStop }: Ctx) {
  const [info, err, reload] = usePoll(api.robot, 0);
  const active = status?.active_job;
  const robotJob = active && active.kind.startsWith("robot-") ? active : null;
  const { events } = useJob(robotJob?.id, 300);
  useEffect(() => { if (!robotJob) reload(); }, [robotJob?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async (kind: string, args: Record<string, any> = {}) => {
    try { await api.robotJob(kind, args); reloadStatus(); } catch (e: any) { toast(e.message); }
  };
  const send = (msg: any) => robotJob && api.inbox(robotJob.id, msg).catch((e) => toast(e.message));

  return (
    <div className="agent robot-layout">
      <div style={{ overflowY: "auto", minHeight: 0 }}>
        <div className="page">
          <div className="page-head">
            <div>
              <h1>Robot</h1>
              <p>Connect a real SO-101 follower arm (and a leader arm for teleoperation), calibrate it, and run skills on it. Everything here also works without an arm: runs can target the simulator.</p>
            </div>
          </div>
          {err && <p className="error-line">{err}</p>}
          <p className="warning">This driver hasn't been tested on a physical arm yet. Start with dry runs and the digital twin, keep the speed limit low, and keep a hand near the power switch.</p>
          {info && <Connection info={info} reload={reload} toast={toast} busy={!!active} />}
          {info && <Calibrate info={info} job={robotJob?.kind === "robot-calibrate" ? robotJob.id : null} events={events} start={start} send={send} stop={() => robotJob && onStop(robotJob.id)} busy={!!active} reload={reload} />}
          <Twin job={robotJob?.kind === "robot-mirror" ? robotJob.id : null} events={events} start={start} stop={() => robotJob && onStop(robotJob.id)} busy={!!active} info={info} />
          <Teleop status={status} job={robotJob?.kind === "robot-teleop" ? robotJob.id : null} events={events} start={start} send={send} stop={() => robotJob && onStop(robotJob.id)} busy={!!active} />
          <Deploy status={status} start={start} busy={!!active} />
        </div>
      </div>
      <Bench status={status} onStop={onStop} />
    </div>
  );
}

function Connection({ info, reload, toast, busy }: { info: RobotInfo; reload: () => void; toast: (m: string) => void; busy: boolean }) {
  const [cfg, setCfg] = useState(info.config);
  const [cams, setCams] = useState<{ index: number; width: number; height: number }[] | null>(null);
  useEffect(() => setCfg(info.config), [info.config]);
  const portSelect = (key: "follower_port" | "leader_port") => (
    <label className="field">{key === "follower_port" ? "Follower arm port" : "Leader arm port"}
      <select className="input" value={cfg[key]} onChange={(e) => setCfg({ ...cfg, [key]: e.target.value })}>
        <option value="">Not connected</option>
        {cfg[key] && !info.ports.some((p) => p.device === cfg[key]) && <option value={cfg[key]}>{cfg[key]} (not seen now)</option>}
        {info.ports.map((p) => <option key={p.device} value={p.device}>{p.device}{p.description && p.description !== "n/a" ? ` (${p.description})` : ""}</option>)}
      </select>
    </label>
  );
  return (
    <section className="panel">
      <h2>Connection</h2>
      <div className="row" style={{ alignItems: "end" }}>
        {portSelect("follower_port")}
        {portSelect("leader_port")}
        <button className="btn small" onClick={reload}>Rescan ports</button>
      </div>
      {!info.ports.length && <p className="faint">No USB serial devices found. Plug in the arm's controller board and power it, then rescan.</p>}
      <div className="row" style={{ alignItems: "end", marginTop: 12 }}>
        {(["front", "wrist"] as const).map((c) => (
          <label key={c} className="field">{c === "front" ? "Front camera" : "Wrist camera"}
            <input className="input" type="number" min={0} max={9} value={cfg.cameras?.[c] ?? 0} style={{ width: 80 }}
              onChange={(e) => setCfg({ ...cfg, cameras: { ...cfg.cameras, [c]: +e.target.value } })} />
          </label>
        ))}
        <button className="btn small" disabled={busy} onClick={async () => { try { setCams(await api.cameras()); } catch (e: any) { toast(e.message); } }}>Find cameras</button>
        <label className="field">Speed limit (rad/s)
          <input className="input" type="number" min={0.1} max={3} step={0.1} value={cfg.max_speed} style={{ width: 90 }} onChange={(e) => setCfg({ ...cfg, max_speed: +e.target.value })} />
        </label>
      </div>
      {cams && <p className="faint">{cams.length ? `Cameras found: ${cams.map((c) => `#${c.index} (${c.width}×${c.height})`).join(", ")}` : "No cameras found. macOS may need camera permission for the app running the server."}</p>}
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn primary" onClick={async () => { try { await api.robotConfig(cfg); reload(); toast("Robot settings saved"); } catch (e: any) { toast(e.message); } }}>Save settings</button>
      </div>
    </section>
  );
}

function JointBars({ raw, min, max }: { raw: Record<string, number>; min?: Record<string, number>; max?: Record<string, number> }) {
  return (
    <div className="joints">
      {JOINTS.map((j) => {
        const v = raw[j] ?? 0, lo = min?.[j], hi = max?.[j];
        return (
          <div key={j} className="joint">
            <span>{NICE[j]}</span>
            <div className="track">
              {lo != null && hi != null && <div className="range" style={{ left: `${(lo / 4096) * 100}%`, width: `${((hi - lo) / 4096) * 100}%` }} />}
              <div className="knob" style={{ left: `${(v / 4096) * 100}%` }} />
            </div>
            <span className="num">{v}</span>
            <span className="faint num">{lo != null && hi != null ? `${hi - lo} range` : ""}</span>
          </div>
        );
      })}
    </div>
  );
}

function Calibrate({ info, job, events, start, send, stop, busy, reload }: {
  info: RobotInfo; job: string | null; events: Ev[]; start: (k: string, a?: any) => void; send: (m: any) => void; stop: () => void; busy: boolean; reload: () => void;
}) {
  const [role, setRole] = useState<"follower" | "leader">("follower");
  const c = lastOf(events, "calib");
  const saved = lastOf(events, "result", (e) => e.stage === "calibrate");
  useEffect(() => { if (saved) reload(); }, [saved?.ts]); // eslint-disable-line react-hooks/exhaustive-deps
  const cal = info.calibration[role];
  const has = (k: string) => !!c && (k === "zero" ? Object.keys(c.zero ?? {}).length === 5 : c[k] != null);
  return (
    <section className="panel">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <h2 style={{ margin: 0 }}>Calibration</h2>
        <div className="row">
          {(["follower", "leader"] as const).map((r) => (
            <span key={r} className={`chip ${info.calibration[r].complete ? "ok" : ""}`}>{r}: {info.calibration[r].complete ? "calibrated" : "not calibrated"}</span>
          ))}
        </div>
      </div>
      <p className="muted">Calibration maps each servo's raw reading onto the simulator's joint angles, so policies trained in simulation command the real joints correctly.</p>
      {!job ? (
        <div className="row">
          <select className="input" value={role} onChange={(e) => setRole(e.target.value as any)} aria-label="Which arm">
            <option value="follower">Follower arm</option><option value="leader">Leader arm</option>
          </select>
          <button className="btn primary" disabled={busy || !info.config[`${role}_port`]} onClick={() => start("robot-calibrate", { role })}>Start calibrating the {role}</button>
          {!info.config[`${role}_port`] && <span className="faint">Set its port first.</span>}
          {!cal.complete && cal.missing.length > 0 && <span className="faint">Missing: {cal.missing.join(", ")}</span>}
        </div>
      ) : (
        <div className="stack">
          <p className="faint" style={{ margin: 0 }}>Torque is off: move the arm by hand.</p>
          <ol className="steps-list">
            <li className={has("zero") ? "done" : ""}><div><b>Stand the arm straight up.</b> Every link vertical, the gripper pointing at the ceiling, jaws opening toward the front and back.</div><button className="btn small" onClick={() => send({ cmd: "capture_zero" })}>Capture</button></li>
            <li className={has("gripper_closed") ? "done" : ""}><div><b>Close the gripper</b> fully.</div><button className="btn small" onClick={() => send({ cmd: "gripper_closed" })}>Capture</button></li>
            <li className={has("gripper_open") ? "done" : ""}><div><b>Open the gripper</b> fully.</div><button className="btn small" onClick={() => send({ cmd: "gripper_open" })}>Capture</button></li>
            <li><div><b>Move every joint through its whole range</b>, gently, end to end. The blue bands grow as you go.</div><button className="btn small" onClick={() => send({ cmd: "reset_range" })}>Reset ranges</button></li>
            <li className={saved ? "done" : ""}><div><b>Save.</b> Then check the directions with the digital twin below.</div><button className="btn small primary" onClick={() => send({ cmd: "save" })}>Save calibration</button></li>
          </ol>
          {c && <JointBars raw={c.raw} min={c.min} max={c.max} />}
          {saved && <p className={saved.complete ? "faint" : "error-line"}>{saved.complete ? "Saved." : `Saved, still missing: ${saved.missing.join(", ")}`}</p>}
          <div><button className="btn" onClick={stop}>Finish</button></div>
        </div>
      )}
    </section>
  );
}

function Twin({ job, events, start, stop, busy, info }: { job: string | null; events: Ev[]; start: (k: string, a?: any) => void; stop: () => void; busy: boolean; info: RobotInfo | null }) {
  const [role, setRole] = useState<"follower" | "leader">("follower");
  const r = lastOf(events, "robot");
  const cal = info?.calibration[role];
  return (
    <section className="panel">
      <h2>Digital twin</h2>
      <p className="muted" style={{ marginTop: 0 }}>Shows the arm's live pose on the simulated arm (on the bench). Move the real arm by hand: if a joint on the twin turns the other way, flip its direction.</p>
      {!job ? (
        <div className="row">
          <select className="input" value={role} onChange={(e) => setRole(e.target.value as any)} aria-label="Which arm"><option value="follower">Follower arm</option><option value="leader">Leader arm</option></select>
          <button className="btn" disabled={busy || !info?.config[`${role}_port`]} onClick={() => start("robot-mirror", { role })}>Start the twin</button>
        </div>
      ) : (
        <div className="stack">
          {r ? <JointBars raw={r.raw} /> : <p className="faint">Connecting…</p>}
          {r?.grip_pos && <p className="faint num">Gripper at x {r.grip_pos[0]}, y {r.grip_pos[1]}, z {r.grip_pos[2]} m</p>}
          {cal && (
            <div className="row">
              {JOINTS.slice(0, 5).map((j) => (
                <button key={j} className="btn small" onClick={async () => { await api.robotSign(role, j, -(cal.sign[j] ?? 1)); stop(); setTimeout(() => start("robot-mirror", { role }), 1500); }}>
                  Flip {NICE[j].toLowerCase()}
                </button>
              ))}
            </div>
          )}
          <div><button className="btn" onClick={stop}>Stop the twin</button></div>
        </div>
      )}
    </section>
  );
}

function Teleop({ status, job, events, start, send, stop, busy }: { status: Status | null; job: string | null; events: Ev[]; start: (k: string, a?: any) => void; send: (m: any) => void; stop: () => void; busy: boolean }) {
  const [task, setTask] = useState("pick_cube");
  const [instruction, setInstruction] = useState("");
  const [recording, setRecording] = useState(false);
  const saved = lastOf(events, "progress", (e) => e.stage === "real demos");
  const ready = status?.robot.follower_calibrated && status?.robot.leader_calibrated;
  const card = status?.tasks.find((t) => t.name === task);
  return (
    <section className="panel">
      <h2>Record real demos</h2>
      <p className="muted" style={{ marginTop: 0 }}>Drive the follower with the leader arm. Episodes go into the task's dataset next to the simulated ones, which is the most reliable way to close the gap between simulation and your real table.</p>
      {!job ? (
        <div className="row" style={{ alignItems: "end" }}>
          <label className="field">Task<select className="input" value={task} onChange={(e) => setTask(e.target.value)}>{status?.tasks.map((t) => <option key={t.name} value={t.name}>{t.title}</option>)}</select></label>
          <label className="field" style={{ flex: 1, minWidth: 220 }}>Instruction<input className="input" value={instruction} placeholder={card?.instruction} onChange={(e) => setInstruction(e.target.value)} /></label>
          <button className="btn primary" disabled={busy || !ready} onClick={() => start("robot-teleop", { task, instruction: instruction || undefined })}>Start teleoperation</button>
          {!ready && <span className="faint">Calibrate both arms first.</span>}
        </div>
      ) : (
        <div className="row">
          {!recording ? <button className="btn primary" onClick={() => { send({ cmd: "start" }); setRecording(true); }}>Record episode</button> : (
            <>
              <button className="btn primary" onClick={() => { send({ cmd: "stop", success: true }); setRecording(false); }}>Save episode</button>
              <button className="btn" onClick={() => { send({ cmd: "stop", success: false }); setRecording(false); }}>Save as failed</button>
              <button className="btn ghost" onClick={() => { send({ cmd: "discard" }); setRecording(false); }}>Discard</button>
            </>
          )}
          <span className="faint num">{saved ? `${saved.done} saved` : "0 saved"}</span>
          <button className="btn" style={{ marginLeft: "auto" }} onClick={stop}>Finish</button>
        </div>
      )}
    </section>
  );
}

function Deploy({ status, start, busy }: { status: Status | null; start: (k: string, a?: any) => void; busy: boolean }) {
  const trained = status?.tasks.filter((t) => t.best) ?? [];
  const [task, setTask] = useState<string>("");
  const [seconds, setSeconds] = useState(15);
  const [dry, setDry] = useState(true);
  const [target, setTarget] = useState<"real" | "sim">("sim");
  const [instruction, setInstruction] = useState("");
  const t = trained.find((x) => x.name === task) ?? trained[0];
  const real = target === "real";
  return (
    <section className="panel">
      <h2>Run a skill</h2>
      {!t ? <p className="faint">Train a student first.</p> : (
        <div className="stack">
          <div className="row" style={{ alignItems: "end" }}>
            <label className="field">Task<select className="input" value={t.name} onChange={(e) => setTask(e.target.value)}>{trained.map((x) => <option key={x.name} value={x.name}>{x.title} (v{x.best!.version}, {Math.round(x.best!.success_rate * 100)}%)</option>)}</select></label>
            {Object.keys(t.variables).length > 0 && (
              <label className="field">Instruction<select className="input" value={instruction} onChange={(e) => setInstruction(e.target.value)}>
                <option value="">Choose…</option>
                {Object.values(t.variables)[0].map((v) => { const s = t.instruction.replace(/\{\w+\}/, v); return <option key={s} value={s}>{s}</option>; })}
              </select></label>
            )}
            <label className="field">Seconds<input className="input" type="number" min={2} max={60} value={seconds} onChange={(e) => setSeconds(+e.target.value)} style={{ width: 80 }} /></label>
          </div>
          <div className="row">
            <label className="row" style={{ gap: 6 }}><input type="radio" checked={!real} onChange={() => setTarget("sim")} />Simulator</label>
            <label className="row" style={{ gap: 6 }}><input type="radio" checked={real} onChange={() => setTarget("real")} disabled={!status?.robot.follower_calibrated} />Real arm</label>
            {real && <label className="row" style={{ gap: 6 }}><input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} />Dry run (compute actions, don't move)</label>}
            <button className="btn primary" style={{ marginLeft: "auto" }}
              disabled={busy || (Object.keys(t.variables).length > 0 && !instruction)}
              onClick={() => {
                if (real && !dry && !confirm("The real arm will move. Keep the area clear and a hand near the power switch. Run?")) return;
                start("robot-deploy", { task: t.name, version: t.best!.version, seconds, dry_run: real ? dry : false, target, instruction: instruction || undefined });
              }}>{real ? (dry ? "Start dry run" : "Run on the arm") : "Run in simulator"}</button>
          </div>
          <p className="faint" style={{ margin: 0 }}>Safety limits on the real arm: joint ranges from calibration, the speed limit above, and no commands that would put the gripper into the table.</p>
        </div>
      )}
    </section>
  );
}
