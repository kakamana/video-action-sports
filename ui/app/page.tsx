"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type TopK = { label: string; probability: number };
type ClassifyResponse = {
  action: string;
  confidence: number;
  top3: TopK[];
  n_frames: number;
  decision_aid_disclaimer: string;
};

const ACTION_COLOURS: Record<string, string> = {
  running: "bg-emerald-100 text-emerald-800 border-emerald-300",
  spinning: "bg-violet-100 text-violet-800 border-violet-300",
  jumping: "bg-amber-100 text-amber-800 border-amber-300",
  kicking: "bg-rose-100 text-rose-800 border-rose-300",
  stationary: "bg-slate-100 text-slate-800 border-slate-300",
};

export default function Home() {
  const [pred, setPred] = useState<ClassifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filename, setFilename] = useState<string | null>(null);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setFilename(file.name);
    const reader = new FileReader();
    reader.onload = async () => {
      const dataUrl = reader.result as string;
      setLoading(true);
      try {
        const res = await fetch(`${API}/classify`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ frames_npz_b64: dataUrl }),
        });
        if (!res.ok) throw new Error(`API ${res.status}`);
        setPred(await res.json());
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  }

  async function runSampleStub() {
    setError(null);
    setLoading(true);
    setFilename("sample (server stub)");
    try {
      // Send a tiny placeholder NPZ-like payload so the stub path responds.
      // The API will fall back to the stub when the model artifact is missing.
      const placeholder = btoa("placeholder");
      const res = await fetch(`${API}/classify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frames_npz_b64: placeholder }),
      });
      if (!res.ok) throw new Error(`API ${res.status}`);
      setPred(await res.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">Video Action Recognition (Sports)</h1>
      <p className="opacity-70 mb-6">
        Upload a 16-frame NPZ clip — or use the pre-loaded sample. The model returns
        the top action label, calibrated confidence, and the top-3 alternatives.
      </p>

      <div className="flex gap-3 items-center">
        <label className="inline-block rounded-xl px-4 py-2 bg-black text-white cursor-pointer">
          {loading ? "Scoring..." : "Upload .npz clip"}
          <input
            type="file"
            accept=".npz,application/octet-stream"
            onChange={onUpload}
            className="hidden"
          />
        </label>
        <button
          onClick={runSampleStub}
          disabled={loading}
          className="rounded-xl px-4 py-2 border border-black text-black disabled:opacity-50"
        >
          Use sample
        </button>
      </div>

      {filename && (
        <p className="mt-3 text-sm opacity-60">file: {filename}</p>
      )}

      {error && (
        <p className="mt-4 text-sm text-rose-600">Error: {error}</p>
      )}

      {pred && (
        <div className="mt-8">
          <div className="grid grid-cols-2 gap-4 mb-6">
            <div
              className={`rounded-2xl border-2 p-4 ${ACTION_COLOURS[pred.action] ?? "border-neutral-300 bg-white"}`}
            >
              <div className="text-xs uppercase opacity-60">predicted action</div>
              <div className="text-2xl font-semibold capitalize mt-1">{pred.action}</div>
              <div className="text-sm opacity-70 mt-1">
                confidence {(pred.confidence * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-2xl border p-4">
              <div className="text-xs uppercase opacity-60">clip length</div>
              <div className="text-2xl font-semibold mt-1">{pred.n_frames} frames</div>
              <FrameTimeline n={pred.n_frames} />
            </div>
          </div>

          <div className="rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-2">Top-3 alternatives</div>
            <ul className="space-y-1 text-sm">
              {pred.top3.map((t) => (
                <li key={t.label} className="flex items-center gap-2">
                  <span className="w-24 capitalize">{t.label}</span>
                  <div className="flex-1 h-2 bg-neutral-200 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-neutral-700"
                      style={{ width: `${(t.probability * 100).toFixed(1)}%` }}
                    />
                  </div>
                  <span className="tabular-nums w-12 text-right">
                    {(t.probability * 100).toFixed(1)}%
                  </span>
                </li>
              ))}
            </ul>
          </div>

          <p className="mt-6 text-xs opacity-60 italic">
            {pred.decision_aid_disclaimer}
          </p>
        </div>
      )}
    </main>
  );
}

function FrameTimeline({ n }: { n: number }) {
  const ticks = Array.from({ length: n }, (_, i) => i);
  return (
    <div className="mt-3">
      <div className="flex gap-[2px]">
        {ticks.map((i) => (
          <div
            key={i}
            className="h-3 flex-1 rounded-sm bg-neutral-300"
            title={`frame ${i + 1}`}
          />
        ))}
      </div>
      <div className="flex justify-between text-[10px] opacity-50 mt-1">
        <span>t = 0</span>
        <span>t = {n - 1}</span>
      </div>
    </div>
  );
}
