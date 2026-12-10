import { useCallback, useEffect, useRef, useState } from "react";
import { api, Ev, JobSummary } from "./api";

/** Poll a function on an interval; returns [data, error, reload]. */
export function usePoll<T>(fn: () => Promise<T>, ms: number, deps: any[] = []): [T | null, string | null, () => void] {
  const [data, setData] = useState<T | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const load = useCallback(() => {
    fnRef.current().then((d) => { setData(d); setErr(null); }).catch((e) => setErr(String(e.message ?? e)));
  }, []);
  useEffect(() => {
    load();
    if (!ms) return;
    const id = window.setInterval(load, ms);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ms, load, ...deps]);
  return [data, err, load];
}

/** Follow one job's events incrementally. */
export function useJob(id: string | null | undefined, ms = 700) {
  const [events, setEvents] = useState<Ev[]>([]);
  const [job, setJob] = useState<JobSummary | null>(null);
  const [log, setLog] = useState<string[]>([]);
  const since = useRef(0);
  useEffect(() => {
    setEvents([]); setJob(null); setLog([]); since.current = 0;
    if (!id) return;
    let alive = true;
    let timer = 0;
    const tick = async () => {
      try {
        const j = await api.job(id, since.current);
        if (!alive) return;
        since.current += j.events.length;
        if (j.events.length) setEvents((e) => [...e, ...j.events]);
        setJob(j); setLog(j.log);
        if (j.status !== "running") return;
      } catch {}
      timer = window.setTimeout(tick, ms);
    };
    tick();
    return () => { alive = false; clearTimeout(timer); };
  }, [id, ms]);
  return { events, job, log };
}

export function lastOf(events: Ev[], type: string, pred?: (e: Ev) => boolean) {
  for (let i = events.length - 1; i >= 0; i--) if (events[i].type === type && (!pred || pred(events[i]))) return events[i];
  return null;
}
