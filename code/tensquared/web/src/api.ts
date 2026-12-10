export type Goal = { type: string; object: string; fixture?: string; base?: string; height?: number };
export type TaskCard = {
  name: string; title: string; instruction: string; variables: Record<string, string[]>; goal: Goal; policy: string;
  teacher_success: number | null; episodes: number; by_source: Record<string, number>; versions: number; training: boolean;
  best: { version: number; success_rate: number } | null; history: { version: number; success_rate: number }[];
};
export type JobSummary = {
  id: string; kind: string; task: string; args: Record<string, any>; status: "running" | "done" | "failed" | "cancelled";
  started: number; ended: number | null; progress: Ev | null; error: string | null; n_events: number;
};
export type Ev = { type: string; ts?: number; [k: string]: any };
export type Policy = { name: string; label: string; description: string; trains_locally: boolean };
export type Status = {
  tasks: TaskCard[]; active_job: JobSummary | null; has_api_key: boolean; policies: Policy[];
  templates: Record<string, string>; skills: number;
  robot: { follower_port: string; leader_port: string; follower_calibrated: boolean; leader_calibrated: boolean };
};
export type EvalResult = {
  version?: number; success_rate: number; episodes: number; failure_reasons: Record<string, number>;
  by_instruction?: Record<string, { episodes: number; success: number }>;
  failures: { seed: number; reason: string; instruction?: string; min_xy_dist_cm: number; max_lift_cm: number; closest_to_destination_cm?: number | null }[];
  inference_ms?: number; time: number; mean_steps_success?: number;
};
export type Version = {
  version: number; policy: string; created: number; episodes: number; status: string; parent: string | null;
  by_source: Record<string, { episodes: number; steps: number }>; metrics?: Record<string, any>;
  eval: EvalResult | null; train_log: { step: number; l1: number; loss: number }[]; videos: string[]; steps_planned?: number;
};
export type Episode = { id: number; file: string; steps: number; source: string; round: number; seed: number | null; success: boolean; instruction?: string };
export type TaskDetail = {
  card: TaskCard; task: Record<string, any>; scene: Record<string, any>; teacher: string;
  data: { episodes: number; steps: number; by_source: Record<string, { episodes: number; steps: number }>; by_instruction: Record<string, number>; bytes: number; recent: Episode[] };
  versions: Version[]; teacher_eval: EvalResult | null; teacher_videos: string[]; history: string[];
};
export type Skill = {
  name: string; task: string; version: number; policy: string; instruction: string; variables: Record<string, string[]>;
  instructions: string[]; description: string; created: number; success_rate?: number;
  by_instruction?: Record<string, { episodes: number; success: number }>; videos: string[];
};
export type Mission = { id: string; world: string; target: string; summary: string; video: string | null; time: number;
  steps: { skill: string | null; instruction: string; success: boolean | null; steps?: number; error?: string }[] };
export type SessionSummary = { id: string; title: string; created: number; updated: number; model: string; jobs: string[]; running?: boolean;
  usage: { input: number; output: number; cache_read: number } };
export type SessionDetail = { id: string; title: string; model: string; usage: SessionSummary["usage"]; created: number;
  jobs: string[]; running_job: string | null; events: Ev[] };
export type Calib = { role: string; ids: Record<string, number>; zero: Record<string, number>; sign: Record<string, number>;
  range_min: Record<string, number>; range_max: Record<string, number>; gripper_closed: number | null; gripper_open: number | null;
  complete: boolean; missing: string[] };
export type RobotInfo = {
  config: { follower_port: string; leader_port: string; cameras: Record<string, number>; max_speed: number; control_hz: number };
  ports: { device: string; description: string }[]; calibration: Record<"follower" | "leader", Calib>;
};

async function req<T>(method: string, url: string, body?: any): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) { init.body = JSON.stringify(body); init.headers = { "Content-Type": "application/json" }; }
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j); } catch {}
    throw new Error(msg);
  }
  return r.json();
}

export const api = {
  status: () => req<Status>("GET", "/api/status"),
  task: (t: string) => req<TaskDetail>("GET", `/api/tasks/${t}`),
  createTask: (b: { name: string; template: string; title?: string; instruction?: string }) => req("POST", "/api/tasks", b),
  putTask: (t: string, doc: any) => req("PUT", `/api/tasks/${t}/task`, { doc }),
  putScene: (t: string, doc: any) => req("PUT", `/api/tasks/${t}/scene`, { doc }),
  putTeacher: (t: string, source: string) => req("PUT", `/api/tasks/${t}/teacher`, { source }),
  clearData: (t: string, source: string) => req("POST", `/api/tasks/${t}/clear-data`, { source }),
  startJob: (t: string, kind: string, args: Record<string, any> = {}) => req<JobSummary>("POST", `/api/tasks/${t}/jobs`, { kind, args }),
  robotJob: (kind: string, args: Record<string, any> = {}) => req<JobSummary>("POST", "/api/robot/jobs", { kind, args }),
  jobs: (limit = 60) => req<JobSummary[]>("GET", `/api/jobs?limit=${limit}`),
  job: (id: string, since = 0) => req<JobSummary & { events: Ev[]; log: string[] }>("GET", `/api/jobs/${id}?since=${since}`),
  cancel: (id: string) => req<JobSummary>("POST", `/api/jobs/${id}/cancel`),
  inbox: (id: string, msg: any) => req("POST", `/api/jobs/${id}/inbox`, msg),
  sessions: () => req<SessionSummary[]>("GET", "/api/agent/sessions"),
  session: (id: string) => req<SessionDetail>("GET", `/api/agent/sessions/${id}`),
  newSession: (fd: FormData) => req<{ session: string; job: JobSummary }>("POST", "/api/agent/sessions", fd),
  message: (id: string, fd: FormData) => req<{ queued: boolean; job: JobSummary }>("POST", `/api/agent/sessions/${id}/message`, fd),
  setKey: (k: string) => req("POST", "/api/settings/api-key", { api_key: k }),
  skills: () => req<Skill[]>("GET", "/api/skills"),
  promote: (b: { task: string; version?: number; name?: string }) => req<Skill>("POST", "/api/skills", b),
  deleteSkill: (n: string) => req("DELETE", `/api/skills/${n}`),
  missions: () => req<Mission[]>("GET", "/api/missions"),
  robot: () => req<RobotInfo>("GET", "/api/robot"),
  cameras: () => req<{ index: number; width: number; height: number }[]>("GET", "/api/robot/cameras"),
  robotConfig: (b: any) => req("PUT", "/api/robot/config", b),
  robotSign: (role: string, joint: string, sign: number) => req("PUT", `/api/robot/calibration/${role}/sign`, { joint, sign }),
  liveMeta: () => req<{ label?: string; task?: string; episode?: number; step?: number; instruction?: string; active: boolean; time?: number }>("GET", "/api/live/meta"),
};

export const pct = (x: number | null | undefined, digits = 0) => (x == null ? "–" : `${(x * 100).toFixed(digits)}%`);
export const ago = (t: number) => {
  const s = Date.now() / 1000 - t;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString();
};
export const dur = (s: number) => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`);

export const JOB_LABEL: Record<string, string> = {
  "teacher-check": "Teacher check", demos: "Recording demos", train: "Training", eval: "Evaluation", dagger: "DAgger",
  loop: "Sim loop", "clear-data": "Clearing data", agent: "tensquared", mission: "Mission", "robot-mirror": "Digital twin",
  "robot-calibrate": "Calibration", "robot-teleop": "Teleoperation", "robot-deploy": "Run on robot",
};

export const videoUrl = (task: string, v: number | "teacher", name: string) =>
  `/files/runs/${task}/${v === "teacher" ? "teacher" : `v${v}`}/videos/${name}`;
