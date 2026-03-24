#!/usr/bin/env python
"""
BCRAC Research Dashboard — live web UI backed by Flask API.

All data is fetched from the API on every render (no static bake).
Background jobs (flywheel, ablation, data-efficiency) can be triggered
from the UI and their status is polled live.

Launch:
    lerobot-dashboard --workdir outputs/research/flywheel_run --port 8501
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from shutil import which

import numpy as np


# ── helpers ──────────────────────────────────────────────────────────────

def _load_json_safe(p: Path) -> dict:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _resolve_exec(name: str) -> str:
    workspace_local = Path.cwd() / ".venv" / "bin" / name
    if workspace_local.exists():
        return str(workspace_local)
    hit = which(name)
    if hit:
        return hit
    local = Path(sys.executable).resolve().parent / name
    if local.exists():
        return str(local)
    return name


# ── data builders (re-read from disk every call) ────────────────────────

def _build_episode_summaries(workdir: Path) -> list[dict]:
    from lerobot.analysis.failure_miner import load_behavior_log

    candidates = [
        workdir / "behavior_log.npz",
        workdir / "behavior_log.parquet",
        workdir / "eval_behavior_log.npz",
    ]
    log_path = None
    for c in candidates:
        if c.exists():
            log_path = c
            break
    if log_path is None:
        return []
    data = load_behavior_log(log_path)
    episode_ids = np.asarray(data.get("episode_id", []), dtype=np.int32)
    if len(episode_ids) == 0:
        return []
    rewards = np.asarray(data.get("reward", []), dtype=np.float32)
    success = np.asarray(data.get("success", np.zeros(len(episode_ids))), dtype=np.bool_)
    uncertainty = np.asarray(data.get("uncertainty", np.zeros(len(episode_ids))), dtype=np.float32)
    task_name = np.asarray(data.get("task_name", ["unknown"] * len(episode_ids))).astype(str)
    clip_count = np.asarray(data.get("clip_count", np.zeros(len(episode_ids))), dtype=np.int32)
    cluster_id_arr = np.asarray(data.get("cluster_id", np.full(len(episode_ids), -1)), dtype=np.int32)

    cluster_meta_path = workdir / "failure_mining" / "cluster_metadata.json"
    cluster_labels: dict[int, str] = {}
    if cluster_meta_path.exists():
        cm = _load_json_safe(cluster_meta_path)
        for c in cm.get("clusters", []):
            cluster_labels[int(c["cluster_id"])] = c.get("auto_label", "")

    eps = []
    for ep_id in np.unique(episode_ids):
        mask = episode_ids == ep_id
        cid = int(cluster_id_arr[mask][0]) if np.any(cluster_id_arr[mask] >= 0) else None
        label_parts = []
        t = str(task_name[mask][0])
        if t != "unknown":
            label_parts.append(f"[{t}]")
        if cid is not None and cid in cluster_labels:
            label_parts.append(cluster_labels[cid])
        eps.append({
            "episode_id": int(ep_id),
            "task": t,
            "steps": int(mask.sum()),
            "success": bool(success[mask].max()),
            "total_reward": float(rewards[mask].sum()),
            "mean_uncertainty": float(uncertainty[mask].mean()),
            "total_clips": int(clip_count[mask].sum()),
            "cluster_id": cid,
            "label": " ".join(label_parts),
        })
    return eps


def _build_cluster_scatter(workdir: Path) -> dict:
    assignments_path = workdir / "failure_mining" / "failure_cluster_assignments.npz"
    if not assignments_path.exists():
        return {}
    candidates = [workdir / "behavior_log.npz", workdir / "behavior_log.parquet"]
    log_path = None
    for c in candidates:
        if c.exists():
            log_path = c
            break
    if log_path is None:
        return {}

    from lerobot.analysis.failure_miner import load_behavior_log

    data = load_behavior_log(log_path)
    obs = np.asarray(data["obs"], dtype=np.float32)
    assign = np.load(assignments_path)
    idx = assign["sample_indices"].astype(np.int32)
    labels = assign["cluster_labels"].astype(np.int32)
    valid = (idx >= 0) & (idx < len(obs))
    idx, labels = idx[valid], labels[valid]
    pts = obs[idx]
    if pts.shape[1] > 2:
        centered = pts - pts.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        pts_2d = centered @ vh[:2].T
    else:
        pts_2d = pts[:, :2]
    step = max(1, len(pts_2d) // 2000)
    return {
        "x": pts_2d[::step, 0].tolist(),
        "y": pts_2d[::step, 1].tolist(),
        "labels": labels[::step].tolist(),
    }


def _load_plots_b64(workdir: Path) -> list[dict]:
    plots_dir = workdir / "plots"
    if not plots_dir.exists():
        return []
    out = []
    for f in sorted(plots_dir.glob("*.png")):
        out.append({"name": f.name, "data": base64.b64encode(f.read_bytes()).decode()})
    return out


def build_dashboard_data(workdir: Path) -> dict:
    """Read all artefact files from *workdir* and return a JSON-serialisable dict."""
    report = _load_json_safe(workdir / "flywheel_report.json")
    report_md = ""
    md_path = workdir / "flywheel_report.md"
    if md_path.exists():
        report_md = md_path.read_text(encoding="utf-8")
    cluster_metadata = _load_json_safe(workdir / "failure_mining" / "cluster_metadata.json")
    stress_profile = _load_json_safe(workdir / "stress_profile.json")

    ablation = _load_json_safe(workdir / "ablation_results.json")
    if not ablation:
        ablation = _load_json_safe(workdir.parent / "ablation_study" / "ablation_results.json")
    data_eff = _load_json_safe(workdir / "data_efficiency_results.json")
    if not data_eff:
        data_eff = _load_json_safe(workdir.parent / "data_efficiency" / "data_efficiency_results.json")

    episodes = _build_episode_summaries(workdir)
    cluster_scatter = _build_cluster_scatter(workdir)
    plots = _load_plots_b64(workdir)

    return {
        "report": report,
        "report_md": report_md,
        "cluster_metadata": cluster_metadata,
        "stress_profile": stress_profile,
        "ablation": ablation,
        "data_efficiency": data_eff,
        "episodes": episodes,
        "cluster_scatter": cluster_scatter,
        "plots": plots,
    }


# ── background job manager ──────────────────────────────────────────────

class _JobManager:
    """Track background subprocess jobs so the frontend can poll status."""

    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self, job_type: str, cmd: list[str], cwd: Path) -> str:
        job_id = str(uuid.uuid4())[:8]
        resolved_cmd = [_resolve_exec(cmd[0]), *cmd[1:]]
        proc = subprocess.Popen(
            resolved_cmd, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        info = {
            "id": job_id,
            "type": job_type,
            "cmd": " ".join(resolved_cmd),
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "exit_code": None,
            "log_tail": "",
            "proc": proc,
        }
        with self._lock:
            self._jobs[job_id] = info

        def _watch():
            lines: list[str] = []
            for line in proc.stdout:
                lines.append(line)
                if len(lines) > 200:
                    lines = lines[-200:]
            proc.wait()
            with self._lock:
                info["status"] = "done" if proc.returncode == 0 else "failed"
                info["exit_code"] = proc.returncode
                info["finished_at"] = time.time()
                info["log_tail"] = "".join(lines[-100:])

        threading.Thread(target=_watch, daemon=True).start()
        return job_id

    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [
                {k: v for k, v in j.items() if k != "proc"}
                for j in self._jobs.values()
            ]

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            return {k: v for k, v in j.items() if k != "proc"}


# ── HTML (pure template, fetches /api/data dynamically) ─────────────────

_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BCRAC Research Dashboard</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700;900&display=swap" rel="stylesheet">
<style>
:root{--bg:#0b0e14;--surface:#131720;--surface2:#1a1f2e;--border:#252a3a;--text:#e0e4ef;--text-dim:#8892a8;--accent:#6366f1;--accent-light:#818cf8;--green:#22c55e;--yellow:#eab308;--red:#ef4444;--orange:#f97316;--blue:#3b82f6}
*{margin:0;padding:0;box-sizing:border-box}
body{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif}
a{color:var(--accent-light);text-decoration:none}

.topbar{background:var(--surface);border-bottom:1px solid var(--border);padding:12px 32px;display:flex;align-items:center;justify-content:space-between}
.topbar h1{font-size:1.1rem;font-weight:700;letter-spacing:-0.02em}
.topbar-right{display:flex;align-items:center;gap:12px}
.tag{padding:2px 10px;border-radius:4px;font-size:0.7rem;font-weight:600}
.tag-live{background:var(--green);color:#000}
.tag-stale{background:var(--yellow);color:#000}
.refresh-info{font-size:0.7rem;color:var(--text-dim);font-family:'JetBrains Mono',monospace}
.btn-sm{background:var(--surface2);border:1px solid var(--border);color:var(--text);padding:5px 12px;border-radius:5px;font-size:0.72rem;font-weight:600;cursor:pointer;transition:all .15s}
.btn-sm:hover{background:var(--accent);color:#fff;border-color:var(--accent)}

.tabs{background:var(--surface);border-bottom:1px solid var(--border);display:flex;gap:0;padding:0 32px;overflow-x:auto}
.tab-btn{background:none;border:none;color:var(--text-dim);padding:12px 20px;font-size:0.82rem;font-weight:600;cursor:pointer;border-bottom:2px solid transparent;transition:all .15s}
.tab-btn:hover{color:var(--text)}
.tab-btn.active{color:var(--accent-light);border-bottom-color:var(--accent)}

.content{padding:24px 32px;max-width:1440px;margin:0 auto}
.tab-panel{display:none}
.tab-panel.active{display:block}

.grid-3{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:20px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px}
.card-label{font-size:0.68rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-dim);margin-bottom:6px}
.card-value{font-size:1.8rem;font-weight:900;font-family:'JetBrains Mono',monospace}
.card-sub{font-size:0.72rem;color:var(--text-dim);margin-top:4px}
.green{color:var(--green)}.red{color:var(--red)}.yellow{color:var(--yellow)}.orange{color:var(--orange)}.blue{color:var(--blue)}

table{width:100%;border-collapse:collapse;font-size:0.82rem}
th{text-align:left;padding:10px 14px;border-bottom:2px solid var(--border);color:var(--text-dim);font-weight:600;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.06em}
td{padding:10px 14px;border-bottom:1px solid var(--border);font-family:'JetBrains Mono',monospace;font-size:0.78rem}
tr:hover{background:var(--surface2)}

.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:0.68rem;font-weight:600}
.badge-fail{background:rgba(239,68,68,0.15);color:var(--red)}
.badge-nom{background:rgba(34,197,94,0.15);color:var(--green)}
.badge-sel{background:rgba(99,102,241,0.15);color:var(--accent-light)}
.badge-running{background:rgba(234,179,8,0.15);color:var(--yellow)}
.badge-done{background:rgba(34,197,94,0.15);color:var(--green)}
.badge-failed-job{background:rgba(239,68,68,0.15);color:var(--red)}

.md-content{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:24px;font-size:0.85rem;line-height:1.7}
.md-content h1,.md-content h2,.md-content h3{margin:16px 0 8px 0}
.md-content code{background:var(--surface2);padding:2px 6px;border-radius:3px;font-family:'JetBrains Mono',monospace;font-size:0.8rem}
.md-content ul{margin-left:20px}

.search-box{display:flex;gap:8px;margin-bottom:16px;flex-wrap:wrap}
.search-box input,.search-box select{background:var(--surface);border:1px solid var(--border);color:var(--text);padding:10px 14px;border-radius:6px;font-size:0.82rem;font-family:'Inter',sans-serif}
.search-box input{flex:1;min-width:180px}
.search-box button,.action-btn{background:var(--accent);color:#fff;border:none;padding:10px 20px;border-radius:6px;font-weight:600;cursor:pointer;font-size:0.82rem;transition:opacity .15s}
.action-btn:hover{opacity:0.85}
.action-btn:disabled{opacity:0.4;cursor:not-allowed}

.chart-container{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px;margin-bottom:16px}
canvas{max-width:100%}

.img-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:16px}
.img-card{background:var(--surface);border:1px solid var(--border);border-radius:10px;overflow:hidden}
.img-card img{width:100%;display:block}
.img-card .img-label{padding:10px 14px;font-size:0.78rem;color:var(--text-dim)}

.empty-state{text-align:center;padding:60px 20px;color:var(--text-dim)}
.empty-state .icon{font-size:3rem;margin-bottom:12px}

.action-bar{display:flex;gap:10px;margin-bottom:18px;flex-wrap:wrap;align-items:center}
.action-bar .action-label{font-size:0.72rem;color:var(--text-dim);text-transform:uppercase;letter-spacing:0.06em;font-weight:600}

.job-log{background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:14px;font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:var(--text-dim);max-height:300px;overflow-y:auto;white-space:pre-wrap;margin-top:10px}

.pulse{animation:pulse 1.5s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.5}}
</style>
</head>
<body>
<div class="topbar">
  <h1>BCRAC Research Dashboard</h1>
  <div class="topbar-right">
    <span class="refresh-info" id="refresh-info">loading...</span>
    <span class="tag tag-live" id="status-tag">LIVE</span>
    <button class="btn-sm" onclick="fetchAll()">Refresh Now</button>
  </div>
</div>

<div class="tabs">
  <button class="tab-btn active" data-tab="overview">Overview</button>
  <button class="tab-btn" data-tab="clusters">Clusters</button>
  <button class="tab-btn" data-tab="report">Report</button>
  <button class="tab-btn" data-tab="search">Episode Search</button>
  <button class="tab-btn" data-tab="ablation">Ablation</button>
  <button class="tab-btn" data-tab="efficiency">Data Efficiency</button>
  <button class="tab-btn" data-tab="plots">Plots</button>
  <button class="tab-btn" data-tab="logs">Behavior Logs</button>
  <button class="tab-btn" data-tab="jobs">Jobs</button>
</div>

<div class="content">
  <!-- OVERVIEW -->
  <div class="tab-panel active" id="panel-overview">
    <div class="grid-3" id="overview-cards"></div>
    <div class="card" style="margin-bottom:14px"><div class="card-label">Stress Profile</div><div id="stress-profile" style="font-family:'JetBrains Mono',monospace;font-size:0.82rem;margin-top:8px"></div></div>
    <div class="card"><div class="card-label">Task Success Pre / Post</div><div class="chart-container"><canvas id="task-chart" height="250"></canvas></div></div>
  </div>

  <!-- CLUSTERS -->
  <div class="tab-panel" id="panel-clusters">
    <div class="card" style="margin-bottom:14px"><div class="card-label">Cluster Metadata</div><table id="cluster-table"><thead></thead><tbody></tbody></table></div>
    <div class="card"><div class="card-label">Cluster Scatter (PCA)</div><div class="chart-container"><canvas id="cluster-scatter" height="400"></canvas></div></div>
  </div>

  <!-- REPORT -->
  <div class="tab-panel" id="panel-report">
    <div class="action-bar">
      <span class="action-label">Actions</span>
      <button class="action-btn" onclick="runJob('flywheel')">Run Flywheel</button>
      <button class="action-btn" onclick="runJob('report')">Regenerate Report</button>
    </div>
    <div class="md-content" id="report-content"></div>
  </div>

  <!-- SEARCH -->
  <div class="tab-panel" id="panel-search">
    <div class="search-box">
      <select id="search-task"><option value="">All tasks</option></select>
      <select id="search-success"><option value="">Any</option><option value="true">Success</option><option value="false">Failure</option></select>
      <input type="text" id="search-text" placeholder="Search labels... (e.g. undershoot, stall)">
      <button onclick="doSearch()">Search</button>
    </div>
    <div class="card"><table id="search-results"><thead><tr><th>Episode</th><th>Task</th><th>Success</th><th>Cluster</th><th>Reward</th><th>Uncertainty</th></tr></thead><tbody></tbody></table></div>
  </div>

  <!-- ABLATION -->
  <div class="tab-panel" id="panel-ablation">
    <div class="action-bar">
      <span class="action-label">Actions</span>
      <button class="action-btn" id="btn-run-ablation" onclick="runJob('ablation')">Run Ablation Study</button>
    </div>
    <div class="card"><div class="card-label">Ablation Study Results</div><table id="ablation-table"><thead></thead><tbody></tbody></table></div>
    <div class="chart-container" style="margin-top:16px"><canvas id="ablation-chart" height="300"></canvas></div>
  </div>

  <!-- DATA EFFICIENCY -->
  <div class="tab-panel" id="panel-efficiency">
    <div class="action-bar">
      <span class="action-label">Actions</span>
      <button class="action-btn" id="btn-run-efficiency" onclick="runJob('data_efficiency')">Run Data Efficiency Sweep</button>
    </div>
    <div class="card"><div class="card-label">Data Efficiency Sweep</div><table id="efficiency-table"><thead></thead><tbody></tbody></table></div>
    <div class="chart-container" style="margin-top:16px"><canvas id="efficiency-chart" height="300"></canvas></div>
  </div>

  <!-- PLOTS -->
  <div class="tab-panel" id="panel-plots">
    <div class="action-bar">
      <span class="action-label">Actions</span>
      <button class="action-btn" onclick="runJob('plots')">Regenerate Plots</button>
    </div>
    <div class="img-grid" id="plots-grid"></div>
  </div>

  <!-- LOGS -->
  <div class="tab-panel" id="panel-logs">
    <div class="card" style="margin-bottom:14px"><div class="card-label">Behavior Log Summary</div><div id="log-summary" style="font-family:'JetBrains Mono',monospace;font-size:0.8rem"></div></div>
    <div class="card"><div class="card-label">Per-Episode Breakdown</div><table id="log-table"><thead><tr><th>Ep</th><th>Task</th><th>Steps</th><th>Success</th><th>Reward</th><th>Mean Unc.</th><th>Clips</th></tr></thead><tbody></tbody></table></div>
  </div>

  <!-- JOBS -->
  <div class="tab-panel" id="panel-jobs">
    <div class="card"><div class="card-label">Background Jobs</div><table id="jobs-table"><thead><tr><th>ID</th><th>Type</th><th>Status</th><th>Duration</th><th>Command</th></tr></thead><tbody></tbody></table></div>
    <div id="job-log-area"></div>
  </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script>
/* ── state ─────────────────────────────────────────────────── */
let DATA = {};
let chartInstances = {};
let autoRefreshId = null;
const AUTO_REFRESH_MS = 10000;

/* ── tab switching ─────────────────────────────────────────── */
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
  });
});

/* ── helpers ───────────────────────────────────────────────── */
function pct(v){ return (v*100).toFixed(1)+'%'; }
function clr(v){ return v>=0.7?'green':v>=0.4?'yellow':'red'; }
function destroyChart(key){
  if(chartInstances[key]){ chartInstances[key].destroy(); delete chartInstances[key]; }
}

/* ── API calls ─────────────────────────────────────────────── */
async function fetchData(){
  try {
    const r = await fetch('/api/data');
    DATA = await r.json();
    return true;
  } catch(e){ console.error('fetch error',e); return false; }
}

async function fetchJobs(){
  try {
    const r = await fetch('/api/jobs');
    return await r.json();
  } catch(e){ return []; }
}

async function runJob(jobType){
  try {
    const r = await fetch('/api/run/'+jobType, {method:'POST'});
    const d = await r.json();
    if(d.job_id){
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelector('[data-tab="jobs"]').classList.add('active');
      document.getElementById('panel-jobs').classList.add('active');
      renderJobs();
    } else {
      alert(d.error || 'Failed to start job');
    }
  } catch(e){ alert('Error: '+e.message); }
}

/* ── render: overview ──────────────────────────────────────── */
function renderOverview(){
  const r=DATA.report||{};
  const bm=r.before_metrics||{}, am=r.after_metrics||{}, d=r.delta||{};
  const cards=[
    {label:'Overall Success (Before)',value:pct(bm.overall_success_rate||0),cls:clr(bm.overall_success_rate||0)},
    {label:'Overall Success (After)',value:pct(am.overall_success_rate||0),cls:clr(am.overall_success_rate||0)},
    {label:'Delta',value:(d.overall_success_rate>=0?'+':'')+pct(d.overall_success_rate||0),cls:d.overall_success_rate>=0?'green':'red'},
    {label:'Recovery Rate (After)',value:pct(am.recovery_rate||0),cls:clr(am.recovery_rate||0)},
    {label:'Robustness (After)',value:pct(am.robustness_score||0),cls:clr(am.robustness_score||0)},
    {label:'Recovery Rate (Before)',value:pct(bm.recovery_rate||0),cls:clr(bm.recovery_rate||0)},
  ];
  document.getElementById('overview-cards').innerHTML=cards.map(c=>`<div class="card"><div class="card-label">${c.label}</div><div class="card-value ${c.cls}">${c.value}</div></div>`).join('');

  const sp=r.stress_profile||DATA.stress_profile||{};
  document.getElementById('stress-profile').innerHTML=Object.entries(sp).map(([k,v])=>`<span style="margin-right:18px">${k}=<b>${v}</b></span>`).join('');

  destroyChart('task');
  const tasks=['push_success_rate','drawer_success_rate','sequential_success_rate'];
  const labels=tasks.map(t=>t.replace('_success_rate',''));
  chartInstances['task']=new Chart(document.getElementById('task-chart'),{
    type:'bar',
    data:{labels,datasets:[
      {label:'Before',data:tasks.map(t=>bm[t]||0),backgroundColor:'rgba(99,102,241,0.5)',borderColor:'#6366f1',borderWidth:1},
      {label:'After',data:tasks.map(t=>am[t]||0),backgroundColor:'rgba(34,197,94,0.5)',borderColor:'#22c55e',borderWidth:1},
    ]},
    options:{responsive:true,scales:{y:{beginAtZero:true,max:1,ticks:{color:'#8892a8'},grid:{color:'#252a3a'}},x:{ticks:{color:'#8892a8'},grid:{display:false}}},plugins:{legend:{labels:{color:'#e0e4ef'}}}}
  });
}

/* ── render: clusters ──────────────────────────────────────── */
function renderClusters(){
  const cm=DATA.cluster_metadata||{};
  const clusters=cm.clusters||[];
  const thead=document.querySelector('#cluster-table thead');
  const tbody=document.querySelector('#cluster-table tbody');
  if(!clusters.length){thead.innerHTML='';tbody.innerHTML='<tr><td colspan="8" style="text-align:center;color:var(--text-dim)">No cluster data yet</td></tr>';return;}
  thead.innerHTML='<tr><th>ID</th><th>Count</th><th>Label</th><th>Task</th><th>Stage</th><th>Hardness</th><th>Type</th><th>Selected</th></tr>';
  const selected=new Set((DATA.report||{}).selected_cluster_ids||[]);
  tbody.innerHTML=clusters.map(c=>{
    const fail=c.is_failure_cluster;
    const sel=selected.has(c.cluster_id);
    return `<tr><td>${c.cluster_id}</td><td>${c.count}</td><td>${c.auto_label||'n/a'}</td><td>${c.dominant_task||'n/a'}</td><td>${c.typical_stage_id}</td><td>${(c.hardness_score||0).toFixed(3)}</td><td><span class="badge ${fail?'badge-fail':'badge-nom'}">${fail?'failure':'nominal'}</span></td><td>${sel?'<span class="badge badge-sel">selected</span>':''}</td></tr>`;
  }).join('');

  destroyChart('scatter');
  const scatter=DATA.cluster_scatter;
  if(scatter&&scatter.x&&scatter.x.length){
    const ulabels=[...new Set(scatter.labels)];
    const colors=['#6366f1','#22c55e','#ef4444','#eab308','#f97316','#3b82f6','#ec4899','#14b8a6','#a855f7','#f43f5e'];
    const datasets=ulabels.map((lbl,i)=>({
      label:'Cluster '+lbl,
      data:scatter.x.map((x,j)=>scatter.labels[j]===lbl?{x,y:scatter.y[j]}:null).filter(Boolean),
      backgroundColor:colors[i%colors.length]+'80',borderColor:colors[i%colors.length],pointRadius:3,
    }));
    chartInstances['scatter']=new Chart(document.getElementById('cluster-scatter'),{
      type:'scatter',data:{datasets},
      options:{responsive:true,scales:{x:{ticks:{color:'#8892a8'},grid:{color:'#252a3a'}},y:{ticks:{color:'#8892a8'},grid:{color:'#252a3a'}}},plugins:{legend:{labels:{color:'#e0e4ef'}}}}
    });
  }
}

/* ── render: report ────────────────────────────────────────── */
function renderReport(){
  const md=DATA.report_md||'';
  document.getElementById('report-content').innerHTML=md?marked.parse(md):'<div class="empty-state"><div class="icon">📄</div>No report found. Click "Run Flywheel" to generate one.</div>';
}

/* ── render: search ────────────────────────────────────────── */
function populateSearchFilters(){
  const eps=DATA.episodes||[];
  const tasks=[...new Set(eps.map(e=>e.task).filter(Boolean))];
  const sel=document.getElementById('search-task');
  const existing=new Set([...sel.options].map(o=>o.value));
  tasks.forEach(t=>{ if(!existing.has(t)){const o=document.createElement('option');o.value=t;o.textContent=t;sel.appendChild(o);}});
}
function doSearch(){
  const task=document.getElementById('search-task').value;
  const succ=document.getElementById('search-success').value;
  const text=document.getElementById('search-text').value.toLowerCase();
  const eps=DATA.episodes||[];
  const filtered=eps.filter(e=>{
    if(task&&e.task!==task)return false;
    if(succ==='true'&&!e.success)return false;
    if(succ==='false'&&e.success)return false;
    if(text&&!(e.label||'').toLowerCase().includes(text)&&!(e.task||'').toLowerCase().includes(text))return false;
    return true;
  });
  document.querySelector('#search-results tbody').innerHTML=filtered.slice(0,200).map(e=>`<tr><td>${e.episode_id}</td><td>${e.task}</td><td>${e.success?'<span class="green">Yes</span>':'<span class="red">No</span>'}</td><td>${e.cluster_id??'n/a'}</td><td>${(e.total_reward||0).toFixed(2)}</td><td>${(e.mean_uncertainty||0).toFixed(4)}</td></tr>`).join('');
}

/* ── render: ablation ──────────────────────────────────────── */
function renderAblation(){
  const ab=DATA.ablation||{};
  const keys=Object.keys(ab);
  const thead=document.querySelector('#ablation-table thead');
  const tbody=document.querySelector('#ablation-table tbody');
  if(!keys.length){thead.innerHTML='';tbody.innerHTML='<tr><td colspan="4" style="text-align:center;color:var(--text-dim)">No ablation data. Click "Run Ablation Study" above.</td></tr>';return;}
  thead.innerHTML='<tr><th>Method</th><th>Success</th><th>Robustness</th><th>Recovery Rate</th></tr>';
  tbody.innerHTML=keys.map(k=>{const m=ab[k];return `<tr><td><b>${k}</b></td><td class="${clr(m.overall_success_rate||0)}">${pct(m.overall_success_rate||0)}</td><td class="${clr(m.robustness_score||0)}">${pct(m.robustness_score||0)}</td><td class="${clr(m.recovery_rate||0)}">${pct(m.recovery_rate||0)}</td></tr>`;}).join('');
  destroyChart('ablation');
  chartInstances['ablation']=new Chart(document.getElementById('ablation-chart'),{
    type:'bar',
    data:{labels:keys,datasets:[
      {label:'Success',data:keys.map(k=>ab[k].overall_success_rate||0),backgroundColor:'rgba(99,102,241,0.6)'},
      {label:'Robustness',data:keys.map(k=>ab[k].robustness_score||0),backgroundColor:'rgba(34,197,94,0.6)'},
      {label:'Recovery',data:keys.map(k=>ab[k].recovery_rate||0),backgroundColor:'rgba(249,115,22,0.6)'},
    ]},
    options:{responsive:true,scales:{y:{beginAtZero:true,max:1,ticks:{color:'#8892a8'},grid:{color:'#252a3a'}},x:{ticks:{color:'#8892a8'},grid:{display:false}}},plugins:{legend:{labels:{color:'#e0e4ef'}}}}
  });
}

/* ── render: efficiency ────────────────────────────────────── */
function renderEfficiency(){
  const ef=DATA.data_efficiency||{};
  const keys=Object.keys(ef);
  const thead=document.querySelector('#efficiency-table thead');
  const tbody=document.querySelector('#efficiency-table tbody');
  if(!keys.length){thead.innerHTML='';tbody.innerHTML='<tr><td colspan="4" style="text-align:center;color:var(--text-dim)">No data efficiency data. Click "Run Data Efficiency Sweep" above.</td></tr>';return;}
  thead.innerHTML='<tr><th>Demos</th><th>Success</th><th>Robustness</th><th>Recovery Rate</th></tr>';
  tbody.innerHTML=keys.map(k=>{const m=ef[k];return `<tr><td><b>${k}</b></td><td class="${clr(m.overall_success_rate||0)}">${pct(m.overall_success_rate||0)}</td><td class="${clr(m.robustness_score||0)}">${pct(m.robustness_score||0)}</td><td class="${clr(m.recovery_rate||0)}">${pct(m.recovery_rate||0)}</td></tr>`;}).join('');
  destroyChart('efficiency');
  chartInstances['efficiency']=new Chart(document.getElementById('efficiency-chart'),{
    type:'line',
    data:{labels:keys,datasets:[
      {label:'Success',data:keys.map(k=>ef[k].overall_success_rate||0),borderColor:'#6366f1',tension:0.3},
      {label:'Robustness',data:keys.map(k=>ef[k].robustness_score||0),borderColor:'#22c55e',tension:0.3},
      {label:'Recovery',data:keys.map(k=>ef[k].recovery_rate||0),borderColor:'#f97316',tension:0.3},
    ]},
    options:{responsive:true,scales:{y:{beginAtZero:true,max:1,ticks:{color:'#8892a8'},grid:{color:'#252a3a'}},x:{ticks:{color:'#8892a8'},grid:{display:false}}},plugins:{legend:{labels:{color:'#e0e4ef'}}}}
  });
}

/* ── render: plots ─────────────────────────────────────────── */
function renderPlots(){
  const plots=DATA.plots||[];
  const grid=document.getElementById('plots-grid');
  if(!plots.length){grid.innerHTML='<div class="empty-state"><div class="icon">📈</div>No plot images found. Click "Regenerate Plots" above.</div>';return;}
  grid.innerHTML=plots.map(p=>`<div class="img-card"><img src="data:image/png;base64,${p.data}"><div class="img-label">${p.name}</div></div>`).join('');
}

/* ── render: logs ──────────────────────────────────────────── */
function renderLogs(){
  const eps=DATA.episodes||[];
  if(!eps.length){document.getElementById('log-summary').innerHTML='No behavior logs loaded.';document.querySelector('#log-table tbody').innerHTML='';return;}
  const total=eps.length, successes=eps.filter(e=>e.success).length;
  document.getElementById('log-summary').innerHTML=`Total episodes: <b>${total}</b> | Success: <b class="green">${successes}</b> | Failure: <b class="red">${total-successes}</b>`;
  document.querySelector('#log-table tbody').innerHTML=eps.map(e=>`<tr><td>${e.episode_id}</td><td>${e.task}</td><td>${e.steps}</td><td>${e.success?'<span class="green">✓</span>':'<span class="red">✗</span>'}</td><td>${(e.total_reward||0).toFixed(2)}</td><td>${(e.mean_uncertainty||0).toFixed(4)}</td><td>${e.total_clips||0}</td></tr>`).join('');
}

/* ── render: jobs ──────────────────────────────────────────── */
async function renderJobs(){
  const jobs=await fetchJobs();
  const tbody=document.querySelector('#jobs-table tbody');
  if(!jobs.length){tbody.innerHTML='<tr><td colspan="5" style="text-align:center;color:var(--text-dim)">No jobs yet. Trigger one from another tab.</td></tr>';return;}
  tbody.innerHTML=jobs.map(j=>{
    const dur=j.finished_at?(j.finished_at-j.started_at).toFixed(1)+'s':((Date.now()/1000-j.started_at).toFixed(0)+'s...');
    const cls=j.status==='running'?'badge-running':j.status==='done'?'badge-done':'badge-failed-job';
    return `<tr><td>${j.id}</td><td>${j.type}</td><td><span class="badge ${cls} ${j.status==='running'?'pulse':''}">${j.status}</span></td><td>${dur}</td><td style="font-size:0.68rem;max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${j.cmd}</td></tr>`;
  }).join('');

  const logArea=document.getElementById('job-log-area');
  const latest=jobs[jobs.length-1];
  if(latest&&latest.log_tail){
    logArea.innerHTML=`<div class="card" style="margin-top:14px"><div class="card-label">Latest Job Log (${latest.id})</div><div class="job-log">${latest.log_tail.replace(/</g,'&lt;')}</div></div>`;
  }
}

/* ── master render ─────────────────────────────────────────── */
function renderAll(){
  renderOverview();
  renderClusters();
  renderReport();
  populateSearchFilters();
  doSearch();
  renderAblation();
  renderEfficiency();
  renderPlots();
  renderLogs();
  renderJobs();
}

/* ── fetch + render ────────────────────────────────────────── */
async function fetchAll(){
  document.getElementById('refresh-info').textContent='refreshing...';
  const ok=await fetchData();
  const now=new Date().toLocaleTimeString();
  document.getElementById('refresh-info').textContent=ok?'updated '+now:'fetch failed';
  document.getElementById('status-tag').className='tag '+(ok?'tag-live':'tag-stale');
  document.getElementById('status-tag').textContent=ok?'LIVE':'STALE';
  renderAll();
}

/* ── init + auto-refresh ───────────────────────────────────── */
fetchAll();
autoRefreshId=setInterval(fetchAll, AUTO_REFRESH_MS);
</script>
</body>
</html>"""


# ── Flask app ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BCRAC Research Dashboard")
    parser.add_argument("--workdir", type=Path, default=Path("outputs/research/flywheel_run"))
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--demo-data", type=Path, default=None,
                        help="Path to .npz demos (needed for ablation/efficiency runs from UI)")
    parser.add_argument("--base-policy", type=Path, default=None,
                        help="Path to base policy (needed for flywheel runs from UI)")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    try:
        from flask import Flask, Response, request as flask_request
    except ImportError:
        args.workdir.mkdir(parents=True, exist_ok=True)
        data = build_dashboard_data(args.workdir)
        html = _DASHBOARD_HTML  # static fallback without API
        html_path = args.workdir / "dashboard.html"
        # For static fallback, inline the data
        static_html = html.replace(
            "const r = await fetch('/api/data');",
            "const r = {json: async()=>(" + json.dumps(data, default=str) + ")};",
        )
        html_path.write_text(static_html, encoding="utf-8")
        print(f"Flask not installed. Saved static dashboard to {html_path}")
        print(f"Open: file://{html_path.resolve()}")
        return

    app = Flask(__name__)
    jobs = _JobManager()
    cwd = Path.cwd()

    @app.route("/")
    def index():
        return Response(_DASHBOARD_HTML, mimetype="text/html")

    @app.route("/api/data")
    def api_data():
        data = build_dashboard_data(args.workdir)
        return Response(json.dumps(data, default=str), mimetype="application/json")

    @app.route("/api/jobs")
    def api_jobs():
        return Response(json.dumps(jobs.list_jobs(), default=str), mimetype="application/json")

    @app.route("/api/run/<job_type>", methods=["POST"])
    def api_run(job_type: str):
        if job_type == "flywheel":
            if args.base_policy is None:
                demo_data = args.demo_data or (args.workdir.parent / "mujoco_bcrac_demos.npz")
                if not demo_data.exists():
                    return Response(json.dumps({"error": "No --base-policy provided and no demo data found."}), mimetype="application/json", status=400)
            base_policy = args.base_policy or (args.workdir.parent.parent / "train" / "pour_proxy_bcrac")
            demo_data = args.demo_data or (args.workdir.parent / "mujoco_bcrac_demos.npz")
            cmd = [
                "lerobot-behavior-flywheel",
                "--base-policy", str(base_policy),
                "--base-data", str(demo_data),
                "--workdir", str(args.workdir),
                "--episodes", "10",
                "--device", args.device,
                "--cluster-selection", "hardest",
                "--hardest-k-clusters", "2",
                "--mid-episode-disturbance-prob", "0.15",
                "--state-randomization-level", "medium",
            ]
            jid = jobs.start("flywheel", cmd, cwd)
            return Response(json.dumps({"job_id": jid}), mimetype="application/json")

        elif job_type == "ablation":
            demo_data = args.demo_data or (args.workdir.parent / "mujoco_bcrac_demos.npz")
            if not demo_data.exists():
                return Response(json.dumps({"error": f"Demo data not found at {demo_data}. Pass --demo-data to the dashboard."}), mimetype="application/json", status=400)
            out_dir = args.workdir.parent / "ablation_study"
            cmd = [
                "lerobot-ablation-study",
                "--data", str(demo_data),
                "--workdir", str(out_dir),
                "--steps", "4000",
                "--eval-episodes", "10",
                "--device", args.device,
            ]
            jid = jobs.start("ablation", cmd, cwd)
            return Response(json.dumps({"job_id": jid}), mimetype="application/json")

        elif job_type == "data_efficiency":
            out_dir = args.workdir.parent / "data_efficiency"
            cmd = [
                "lerobot-data-efficiency",
                "--workdir", str(out_dir),
                "--demo-counts", "50,100,200",
                "--steps", "4000",
                "--eval-episodes", "10",
                "--device", args.device,
            ]
            jid = jobs.start("data_efficiency", cmd, cwd)
            return Response(json.dumps({"job_id": jid}), mimetype="application/json")

        elif job_type == "plots":
            behavior_log = args.workdir / "behavior_log.npz"
            assignments = args.workdir / "failure_mining" / "failure_cluster_assignments.npz"
            eval_json = args.workdir / "pre_post_eval.json"
            cmd = [
                "lerobot-behavior-plots",
                "--behavior-log", str(behavior_log),
                "--cluster-assignments", str(assignments),
                "--eval-jsons", str(eval_json),
                "--out-dir", str(args.workdir / "plots"),
            ]
            jid = jobs.start("plots", cmd, cwd)
            return Response(json.dumps({"job_id": jid}), mimetype="application/json")

        elif job_type == "report":
            eval_json = args.workdir / "pre_post_eval.json"
            cluster_meta = args.workdir / "failure_mining" / "cluster_metadata.json"
            recovery_meta = args.workdir / "recovery_metadata.json"
            stress_prof = args.workdir / "stress_profile.json"
            cmd = [
                "lerobot-flywheel-report",
                "--eval-json", str(eval_json),
                "--cluster-metadata", str(cluster_meta),
                "--recovery-metadata", str(recovery_meta),
                "--stress-profile", str(stress_prof),
                "--output-json", str(args.workdir / "flywheel_report.json"),
                "--output-md", str(args.workdir / "flywheel_report.md"),
            ]
            jid = jobs.start("report", cmd, cwd)
            return Response(json.dumps({"job_id": jid}), mimetype="application/json")

        return Response(json.dumps({"error": f"Unknown job type: {job_type}"}), mimetype="application/json", status=400)

    if not args.no_browser:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()

    print(f"Dashboard at http://{args.host}:{args.port}")
    print(f"  workdir  = {args.workdir}")
    print(f"  device   = {args.device}")
    print(f"  auto-refresh every 10s")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
