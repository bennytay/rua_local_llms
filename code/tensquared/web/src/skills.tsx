import { useState } from "react";
import { ago, api, pct, Status, videoUrl } from "./api";
import { usePoll } from "./hooks";
import { Videos } from "./ui";

export function SkillsPage({ status, reloadStatus, toast, openTask }: {
  status: Status | null; reloadStatus: () => void; toast: (m: string) => void; openTask: (t: string) => void;
}) {
  const [skills, , reload] = usePoll(api.skills, 0);
  const [missions, , reloadMissions] = usePoll(api.missions, status?.active_job?.kind === "mission" ? 3000 : 0, [status?.active_job?.id]);
  const worlds = status?.tasks ?? [];
  const [world, setWorld] = useState("sort_cubes");
  const [mode, setMode] = useState<"steps" | "goal">("steps");
  const [steps, setSteps] = useState("put the red cube in the bin\nput the green cube in the bin\nput the blue cube in the bin");
  const [goal, setGoal] = useState("Clear every cube off the table into the bin.");
  const [target, setTarget] = useState<"sim" | "real">("sim");
  const allInstructions = (skills ?? []).flatMap((s) => s.instructions);
  const busy = !!status?.active_job;

  const start = async () => {
    try {
      const args: any = { target, seed: Math.floor(Math.random() * 1000) };
      if (mode === "steps") args.steps = steps.split("\n").map((s) => s.trim()).filter(Boolean);
      else args.goal = goal;
      if (target === "real" && !confirm("Run this mission on the real arm? Keep the area clear and a hand near the power switch.")) return;
      await api.startJob(world, "mission", args);
      reloadStatus();
      toast("Mission started. Watch it on the tensquared page bench or here when it finishes.");
      setTimeout(reloadMissions, 2000);
    } catch (e: any) { toast(e.message); }
  };

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Skills</h1>
          <p>Trained students you've added to the library. A mission chains them: the arm returns to its start pose between steps, and each step runs one skill.</p>
        </div>
      </div>
      {!skills ? <p className="faint">Loading…</p> : !skills.length ? (
        <div className="empty">No skills yet. Train a student on a task and add it to the library, or ask tensquared to.</div>
      ) : (
        <div className="shelf">
          {skills.map((s) => (
            <article key={s.name} className="skill">
              {s.videos[0] ? <video src={`${videoUrl(s.task, s.version, s.videos[0])}#t=0.1`} muted loop playsInline preload="metadata"
                onMouseEnter={(e) => e.currentTarget.play()} onMouseLeave={(e) => e.currentTarget.pause()} /> : <div style={{ aspectRatio: "4/3", background: "var(--screen)" }} />}
              <div className="body">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="name">{s.name}</span>
                  <span className="rate">{pct(s.success_rate)}</span>
                </div>
                <div className="faint">{s.task} v{s.version}, {s.policy.toUpperCase()}, added {ago(s.created)}</div>
                <ul>{s.instructions.map((i) => <li key={i}>“{i}”{s.by_instruction?.[i] ? ` ${s.by_instruction[i].success}/${s.by_instruction[i].episodes}` : ""}</li>)}</ul>
                <div className="row" style={{ marginTop: 4 }}>
                  <button className="btn small" onClick={() => openTask(s.task)}>Open task</button>
                  <button className="btn small ghost danger" onClick={async () => { if (confirm(`Remove ${s.name} from the library? The trained model stays.`)) { await api.deleteSkill(s.name); reload(); reloadStatus(); } }}>Remove</button>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}

      <div className="grid2" style={{ marginTop: 28 }}>
        <div className="panel">
          <h2>Run a mission</h2>
          <div className="stack">
            <label className="field">Scene
              <select className="input" value={world} onChange={(e) => setWorld(e.target.value)}>
                {worlds.map((w) => <option key={w.name} value={w.name}>{w.title} ({w.name})</option>)}
              </select>
            </label>
            <div className="tabs" role="tablist" style={{ marginBottom: 0 }}>
              <button role="tab" className="tab" aria-selected={mode === "steps"} onClick={() => setMode("steps")}>I'll list the steps</button>
              <button role="tab" className="tab" aria-selected={mode === "goal"} onClick={() => setMode("goal")}>Claude plans it</button>
            </div>
            {mode === "steps" ? (
              <label className="field">One instruction per line
                <textarea className="input" rows={4} value={steps} onChange={(e) => setSteps(e.target.value)} />
              </label>
            ) : (
              <label className="field">Goal
                <textarea className="input" rows={3} value={goal} onChange={(e) => setGoal(e.target.value)} />
                <span className="faint">Claude looks at the camera, picks a skill, checks the result and continues. Needs an API key.</span>
              </label>
            )}
            {mode === "steps" && allInstructions.length > 0 && (
              <div className="faint">Instructions your skills follow: {allInstructions.map((i) => `“${i}”`).join(", ")}</div>
            )}
            <div className="row">
              <label className="row" style={{ gap: 6 }}><input type="radio" checked={target === "sim"} onChange={() => setTarget("sim")} />Simulator</label>
              <label className="row" style={{ gap: 6 }}><input type="radio" checked={target === "real"} onChange={() => setTarget("real")} disabled={!status?.robot.follower_calibrated} />Real arm{!status?.robot.follower_calibrated && <span className="faint">(set up on the Robot page)</span>}</label>
              <button className="btn primary" style={{ marginLeft: "auto" }} disabled={busy || !skills?.length || (mode === "goal" && !status?.has_api_key)} onClick={start}>Run mission</button>
            </div>
          </div>
        </div>
        <div className="panel">
          <h2>Past missions</h2>
          {!missions?.length ? <p className="faint">None yet.</p> : missions.slice(0, 6).map((m) => (
            <details key={m.id} style={{ borderBottom: "1px solid var(--rule-2)", padding: "8px 0" }}>
              <summary style={{ cursor: "pointer" }}>
                <b>{m.world}</b> <span className="faint">{ago(m.time)}, {m.target === "sim" ? "simulator" : "real arm"}:</span> {m.summary}
              </summary>
              <ol className="mission-steps" style={{ margin: "10px 0" }}>
                {m.steps.map((s, i) => (
                  <li key={i}>
                    {s.success === true ? <span className="chip ok">done</span> : s.success === false ? <span className="chip bad">failed</span> : <span className="chip">unchecked</span>}
                    <span>{s.instruction}</span>{s.error && <span className="faint">{s.error}</span>}
                  </li>
                ))}
              </ol>
              {m.video && <Videos urls={[`/files/missions/${m.video}`]} caption={() => "Mission recording"} />}
            </details>
          ))}
        </div>
      </div>
    </div>
  );
}
