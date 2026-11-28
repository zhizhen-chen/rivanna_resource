"""Queries about the current user's own jobs and scheduling priority.

Shared by the web app (app.py: the Jobs tab and the Fairshare panel) and the
command line (rres.py: `rres jobs --since`, `rres share`), so that both report
the same numbers.  Every function returns plain dicts and lists.  Like the rest
of rres this needs only Python 3.6+ and the Slurm client commands:

    sacct     job history (finished jobs, exit codes, steps, peak memory)
    squeue    live state of pending and running jobs (reason, start estimate)
    scontrol  details of live jobs (command, stdout/stderr paths), priority weights
    sshare    fairshare factor and usage
    sprio     priority breakdown of pending jobs

Without accounting (no sacct / slurmdbd) the history falls back to squeue,
i.e. pending and running jobs only.
"""

import os
import re
import json
import stat
import time
import shlex
import shutil
import getpass
import tempfile
import threading
import subprocess
from collections import Counter
from datetime import datetime, timedelta

from slurm_gpustat import _oneline_fields, lru_cache_time, parse_node_names, parse_size

# Field separator for sacct/squeue output: a control character no job name,
# path or TRES string contains (job names may well contain "|").
SEP = "\x1f"

# Base job states (sacct and squeue spell them the same), grouped as the Jobs
# tab shows them.  Anything not listed here has ended.
RUNNING_STATES = {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "STOPPED",
                  "SIGNALING", "STAGE_OUT", "RESIZING"}
PENDING_STATES = {"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED",
                  "RESV_DEL_HOLD", "SPECIAL_EXIT"}

_JOB_ID = re.compile(r"^\d+(_\d+)?$")
_TIME = "%Y-%m-%dT%H:%M:%S"


class QueryError(RuntimeError):
    """A Slurm command failed or is missing; the message says which and why."""


def _run(cmd, timeout=60, env=None) -> str:
    if not shutil.which(cmd[0]):
        raise QueryError(f"{cmd[0]} not found")
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise QueryError(f"{cmd[0]} timed out after {timeout}s")
    if proc.returncode != 0:
        msg = proc.stderr.strip().replace(f"{cmd[0]}: error: ", "")
        raise QueryError(f"{cmd[0]} failed: {msg or 'exit status %d' % proc.returncode}")
    return proc.stdout


def _records(cmd, fields, sep=SEP) -> list:
    """Run a command printing one `sep`-separated line per record, as dicts."""
    rows = []
    for line in _run(cmd).splitlines():
        if not line.strip():
            continue
        values = line.split(sep)
        values += [""] * (len(fields) - len(values))
        rows.append({f: v.strip() for f, v in zip(fields, values)})
    return rows


def _sacct(args, fields) -> list:
    return _records(["sacct", "-P", "-n", "--delimiter", SEP, "-o", ",".join(fields)] + args,
                    fields)


# Field name -> squeue -o code.  %A is the job's own id (for an array task the
# raw id, e.g. 7006990), %i the display id (7005762_9, 7005762_[10-29]).
_SQUEUE_CODES = [("raw_id", "%A"), ("id", "%i"), ("array_job_id", "%F"),
                 ("array_task", "%K"), ("priority", "%Q"), ("start", "%S"),
                 ("reason", "%r"), ("state", "%T"), ("sched_nodes", "%Y"),
                 ("partition", "%P"), ("submit", "%V"), ("time_used", "%M"),
                 ("time_limit", "%l"), ("nodes", "%N"), ("name", "%j"),
                 ("account", "%a"), ("qos", "%q"), ("features", "%f"),
                 ("cpus", "%C"), ("min_mem", "%m"), ("gres", "%b")]


def _squeue(args) -> list:
    fields = [f for f, _ in _SQUEUE_CODES]
    fmt = SEP.join(c for _, c in _SQUEUE_CODES)
    return _records(["squeue", "-a", "-h", "-o", fmt] + args, fields)


# ------------------------------------------------------------------- parsing

def _clean(value):
    """Slurm's placeholders for "no value" -> None."""
    if value is None:
        return None
    value = value.strip()
    if value in ("", "Unknown", "None", "NONE", "N/A", "(null)", "None assigned", "INVALID"):
        return None
    return value


def _epoch(stamp):
    """Slurm local timestamp ("2026-11-26T12:04:06") -> Unix time, or None."""
    stamp = _clean(stamp)
    if not stamp:
        return None
    try:
        return int(time.mktime(time.strptime(stamp, _TIME)))
    except ValueError:
        return None


def duration_seconds(value):
    """Slurm duration ([D-][HH:]MM:SS[.mmm], or minutes) -> seconds (float), or None."""
    value = _clean(value)
    if not value or value.upper() in ("UNLIMITED", "INFINITE"):
        return None
    days = 0
    if "-" in value:
        d, value = value.split("-", 1)
        days = int(d)
        parts = value.split(":") + ["0", "0"]  # D-HH[:MM[:SS]]
        parts = parts[:3]
    else:
        parts = value.split(":")
        if len(parts) == 1:  # bare minutes
            parts = ["0", parts[0], "0"]
        elif len(parts) == 2:
            parts = ["0"] + parts
    try:
        h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
    except ValueError:
        return None
    return ((days * 24 + h) * 60 + m) * 60 + s


def fmt_duration(seconds):
    """Seconds -> D-HH:MM:SS (the way Slurm prints durations)."""
    if seconds is None:
        return None
    seconds = int(round(seconds))
    days, rest = divmod(seconds, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return f"{days}-{h:02d}:{m:02d}:{s:02d}" if days else f"{h:02d}:{m:02d}:{s:02d}"


def _tres(value) -> dict:
    """"cpu=8,mem=64G,gres/gpu:a100=2,gres/gpu=2" -> {key: value}."""
    out = {}
    for part in (_clean(value) or "").split(","):
        key, sep, val = part.partition("=")
        if sep:
            out[key.strip()] = val.strip()
    return out


def _resources(tres: dict, constraint=None) -> dict:
    gpu_type = next((k.split(":", 1)[1] for k in tres if k.startswith("gres/gpu:")), None)
    gpus = tres.get("gres/gpu")
    return {
        "cpus": int(tres["cpu"]) if tres.get("cpu", "").isdigit() else None,
        "mem": tres.get("mem"),
        "gpus": int(gpus) if gpus and gpus.isdigit() else 0,
        "gpu_type": gpu_type or _clean(constraint),
        "nodes_count": int(tres["node"]) if tres.get("node", "").isdigit() else None,
    }


def _gres_gpus(gres) -> int:
    """squeue %b ("gres/gpu:2", "gres:gpu:a40:1", "N/A") -> number of GPUs."""
    match = re.search(r"gpu(?::[^:,=]+)?[:=](\d+)", gres or "")
    return int(match.group(1)) if match else 0


def array_task_count(spec) -> int:
    """Number of tasks in an array record's task spec, 1 for a plain job.

    Pending tasks that have not started share one record whose spec lists them
    all: "0-49", "[1,3,5-7]", "0-99:2", "0-49%5" (%5 caps how many run at once
    and does not change the count).
    """
    spec = (spec or "").strip().strip("[]").split("%")[0]
    if not spec:
        return 1
    total = 0
    for part in spec.split(","):
        rng, _, step = part.partition(":")
        lo, _, hi = rng.partition("-")
        try:
            lo, hi, step = int(lo), int(hi or lo), int(step or 1)
        except ValueError:
            return max(total, 1)
        total += len(range(lo, hi + 1, max(step, 1)))
    return max(total, 1)


def section_of(state) -> str:
    base = (state or "").split()[0] if state else ""
    if base in RUNNING_STATES:
        return "running"
    if base in PENDING_STATES:
        return "pending"
    return "ended"


def _base_state(state) -> str:
    """"CANCELLED by 15745712" -> "CANCELLED"."""
    return (state or "UNKNOWN").split()[0].rstrip("+")


def _bytes(value):
    value = _clean(value)
    if not value:
        return None
    try:
        return parse_size(re.sub(r"[nc]$", "", value), binary=True)  # old ReqMem: 16Gn
    except Exception:
        return None


def fmt_bytes(n):
    if n is None:
        return None
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024 or unit == "T":
            return f"{n:.0f}{unit}" if unit in ("B", "K") else f"{n:.1f}{unit}"
        n /= 1024.0


# ------------------------------------------------------------------- history

HISTORY_FIELDS = ["JobID", "JobIDRaw", "JobName", "Partition", "Account", "QOS", "State",
                  "ExitCode", "ElapsedRaw", "TimelimitRaw", "Timelimit", "Submit", "Start",
                  "End", "NodeList", "AllocTRES", "ReqTRES", "Reason", "Constraints",
                  "WorkDir", "Priority"]


def _job_from_sacct(r: dict) -> dict:
    job_id = r["JobID"]
    base, _, task = job_id.partition("_")
    state = r["State"]
    alloc, req = _tres(r["AllocTRES"]), _tres(r["ReqTRES"])
    res = _resources(alloc or req, r["Constraints"])
    limit_min = r["TimelimitRaw"]
    return dict(res, **{
        "id": job_id,
        "raw_id": r["JobIDRaw"],
        "array_job_id": base if task else None,
        "array_task": task or None,
        "name": r["JobName"],
        "partition": r["Partition"],
        "account": r["Account"],
        "qos": r["QOS"],
        "state": _base_state(state),
        "state_detail": state,
        "section": section_of(state),
        "exit_code": _clean(r["ExitCode"]),
        "elapsed_s": int(r["ElapsedRaw"]) if r["ElapsedRaw"].isdigit() else None,
        "time_limit": _clean(r["Timelimit"]),
        "time_limit_s": int(limit_min) * 60 if limit_min.isdigit() else None,
        "submit": _clean(r["Submit"]),
        "start": _clean(r["Start"]),
        "end": _clean(r["End"]),
        "nodes": _clean(r["NodeList"]),
        "reason": _clean(r["Reason"]),
        "workdir": _clean(r["WorkDir"]),
        "priority": int(r["Priority"]) if r["Priority"].isdigit() else None,
        "est_start": None,
        "sched_nodes": None,
        "ahead": None,
    })


def _job_from_squeue(q: dict) -> dict:
    limit_s = duration_seconds(q["time_limit"])
    used_s = duration_seconds(q["time_used"])
    task = _clean(q["array_task"])
    return {
        "id": q["id"],
        "raw_id": q["raw_id"],
        "array_job_id": q["array_job_id"] if task else None,
        "array_task": task,
        "name": q["name"],
        "partition": q["partition"],
        "account": q["account"],
        "qos": q["qos"],
        "state": _base_state(q["state"]),
        "state_detail": q["state"],
        "section": section_of(q["state"]),
        "exit_code": None,
        "elapsed_s": int(used_s) if used_s is not None else None,
        "time_limit": _clean(q["time_limit"]),
        "time_limit_s": int(limit_s) if limit_s is not None else None,
        "submit": _clean(q["submit"]),
        "start": None,
        "end": None,
        "nodes": _clean(q["nodes"]),
        "reason": None,
        "workdir": None,
        "priority": None,
        "est_start": None,
        "sched_nodes": None,
        "ahead": None,
        "cpus": int(q["cpus"]) if q["cpus"].isdigit() else None,
        "mem": _clean(q["min_mem"]),
        "gpus": _gres_gpus(q["gres"]),
        "gpu_type": _clean(q["features"]),
        "nodes_count": None,
    }


def _apply_live(job: dict, q: dict) -> None:
    """Overwrite a job's fields with squeue's live view of it."""
    job["state"] = _base_state(q["state"])
    job["state_detail"] = q["state"]
    job["section"] = section_of(q["state"])
    if q["priority"].isdigit():
        job["priority"] = int(q["priority"])
    job["reason"] = _clean(q["reason"])
    if job["section"] == "pending":
        job["est_start"] = _clean(q["start"])
        job["sched_nodes"] = _clean(q["sched_nodes"])
    else:
        job["start"] = _clean(q["start"]) or job["start"]
        job["nodes"] = _clean(q["nodes"]) or job["nodes"]
        used = duration_seconds(q["time_used"])
        if used is not None:
            job["elapsed_s"] = int(used)


def _queue_positions(jobs: list) -> None:
    """Set each pending job's `ahead`: pending jobs with a higher priority that
    could use the same partition.  A rough guide only, as it ignores what the
    jobs request (GPU types, node counts) and backfill."""
    mine = [j for j in jobs if j["section"] == "pending" and j["priority"] is not None]
    if not mine:
        return
    try:
        queue = _records(["squeue", "-a", "-h", "-r", "-t", "PD", "-o", SEP.join(["%i", "%P", "%Q"])],
                         ["id", "partition", "priority"])
    except QueryError:
        return
    by_part = {}
    for q in queue:
        if not q["priority"].isdigit():
            continue
        for p in q["partition"].split(","):
            # %i, not %A: under -r the tasks of an array that have not
            # started yet all share the array's %A.
            by_part.setdefault(p, []).append((int(q["priority"]), q["id"]))
    for j in mine:
        ahead = set()
        for p in (j["partition"] or "").split(","):
            ahead.update(rid for prio, rid in by_part.get(p, []) if prio > j["priority"])
        j["ahead"] = len(ahead)


def _sort_key(job):
    order = {"running": 0, "pending": 1, "ended": 2}[job["section"]]
    if job["section"] == "running":
        stamp = -(_epoch(job["start"]) or 0)
    elif job["section"] == "pending":
        stamp = -(job["priority"] or 0)
    else:
        stamp = -(_epoch(job["end"]) or 0)
    return (order, stamp, job["id"])


def job_history(user=None, days=1.0) -> dict:
    """The user's pending and running jobs, plus those that ended in the last `days` days.

    sacct supplies history and exit codes; squeue the live view of pending and
    running jobs (pending reason, start estimate, priority), which also covers
    jobs submitted a moment ago that slurmdbd has not recorded yet.

    Returns:
        {"user", "since", "now", "source", "warning", "jobs": [job dicts]}, with
        `since`/`now` in Unix time and the jobs ordered running, pending, ended.
    """
    user = user or getpass.getuser()
    since = datetime.now() - timedelta(days=days)
    jobs, warning, source = {}, None, "sacct+squeue"
    try:
        for r in _sacct(["-X", "-u", user, "-S", since.strftime(_TIME), "-E", "now"],
                        HISTORY_FIELDS):
            job = _job_from_sacct(r)
            jobs[job["raw_id"]] = job
    except QueryError as e:
        warning, source = f"{e}; showing only pending and running jobs (squeue)", "squeue"

    for q in _squeue(["-u", user]):
        job = jobs.get(q["raw_id"])
        if job is None:
            job = jobs[q["raw_id"]] = _job_from_squeue(q)
        _apply_live(job, q)

    remember_log_patterns(user)

    # Jobs sacct still calls pending or running but squeue no longer lists ended
    # a moment ago (slurmdbd lags behind slurmctld).  Leave them as recorded.
    result = sorted(jobs.values(), key=_sort_key)
    _queue_positions(result)
    for j in result:
        j["tasks"] = array_task_count(j["array_task"])
        if j["section"] != "ended":
            j["exit_code"] = None  # sacct reports 0:0 until the job ends
        for key in ("submit", "start", "end", "est_start"):
            j[key + "_ts"] = _epoch(j[key])
    return {"user": user, "since": int(time.mktime(since.timetuple())),
            "now": int(time.time()), "source": source, "warning": warning,
            "jobs": result}


def state_counts(jobs: list) -> list:
    """[(state, number of jobs)] in a fixed, readable order; an array record
    counts once per task it stands for."""
    counts = Counter()
    for j in jobs:
        counts[j["state"]] += j.get("tasks", 1)
    first = ["RUNNING", "PENDING", "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY",
             "CANCELLED"]
    return ([(s, counts[s]) for s in first if counts[s]]
            + sorted((s, n) for s, n in counts.items() if s not in first))


# -------------------------------------------------------------------- detail

DETAIL_FIELDS = ["JobID", "JobIDRaw", "JobName", "User", "State", "ExitCode",
                 "ElapsedRaw", "AllocCPUS", "TotalCPU", "MaxRSS", "ReqMem", "AllocTRES",
                 "ReqTRES", "TRESUsageInMax", "NodeList", "Submit", "Start", "End",
                 "Timelimit", "Partition", "Account", "QOS", "Reason", "Constraints",
                 "WorkDir", "SubmitLine", "Priority"]

SPRIO_CODES = [("job", "%i"), ("partition", "%r"), ("priority", "%Y"), ("age", "%A"),
               ("fairshare", "%F"), ("job_size", "%J"), ("partition_factor", "%P"),
               ("qos", "%Q"), ("nice", "%N"), ("tres", "%T")]


class NotYourJob(QueryError):
    """Logs and GPU checks are only offered for the current user's own jobs."""


def _sprio(args) -> list:
    fields = [f for f, _ in SPRIO_CODES]
    rows = _records(["sprio", "-h", "-o", SEP.join(c for _, c in SPRIO_CODES)] + args, fields)
    for r in rows:
        for k in fields[2:-1]:
            try:
                r[k] = int(float(r[k]))
            except ValueError:
                r[k] = None
        r["tres"] = _clean(r["tres"])
    return rows


class _Job(object):
    """One job as sacct (record + steps) and scontrol (while slurmctld holds it) see it."""

    def __init__(self, job_id):
        if not _JOB_ID.match(job_id or ""):
            raise ValueError(f"not a job id: {job_id!r}")
        self.query_id = job_id

        def ours(r):
            return (r["JobIDRaw"].split(".")[0] == job_id
                    or r["JobID"].split(".")[0] == job_id)

        rows, errors = [], []
        try:
            rows = [r for r in _sacct(["-j", job_id], DETAIL_FIELDS) if ours(r)]
        except QueryError as e:
            errors.append(str(e))
        live = {}
        try:
            lines = [_oneline_fields(l) for l in _run(["scontrol", "show", "job", "-o", job_id],
                                                      timeout=30).splitlines() if l.strip()]
            live = next((f for f in lines if f.get("JobId") == job_id), None) \
                or (lines[0] if len(lines) == 1 else {})
        except QueryError:
            pass  # finished longer ago than MinJobAge: slurmctld has forgotten it
        if not rows and not live:
            raise QueryError(f"job {job_id} not found" + (f" ({errors[0]})" if errors else ""))
        self.main = next((r for r in rows if "." not in r["JobID"]), rows[0] if rows else {})
        self.steps = [r for r in rows if "." in r["JobID"]]
        self.live = live

    def get(self, sacct_key, live_key=None):
        """A field, from scontrol if it knows it (fresher), else from sacct."""
        value = _clean(self.main.get(sacct_key)) if self.main else None
        if live_key and _clean(self.live.get(live_key)):
            value = _clean(self.live.get(live_key))
        return value

    @property
    def state(self):
        return self.get("State", "JobState") or "UNKNOWN"

    @property
    def section(self):
        return section_of(self.state)

    @property
    def raw_id(self):
        return self.main.get("JobIDRaw") or self.live.get("JobId") or self.query_id

    @property
    def owner(self):
        user = _clean(self.main.get("User"))
        if not user and self.live.get("UserId"):
            user = self.live["UserId"].split("(")[0]
        return user

    def check_owner(self):
        me = getpass.getuser()
        if self.owner != me:
            raise NotYourJob(f"job {self.query_id} belongs to {self.owner or 'someone else'}; "
                             "only your own jobs are shown here")

    def pattern_fields(self) -> dict:
        """What Slurm's filename patterns (%j, %A, %a, %x, ...) expand to for this job."""
        job_id = self.main.get("JobID") or ""
        base, _, task = job_id.partition("_")
        array_id = (base if task else None) or _clean(self.live.get("ArrayJobId"))
        task = (task if task and task.isdigit() else None) or _clean(self.live.get("ArrayTaskId"))
        nodes = self.get("NodeList", "NodeList") or self.get(None, "BatchHost")
        first = None
        if nodes:
            try:
                first = parse_node_names(nodes)[0]
            except Exception:
                first = nodes.split(",")[0]
        return {"raw_id": self.raw_id, "array_job_id": array_id,
                "array_task": task if task and task.isdigit() else None,
                "name": self.get("JobName", "JobName") or "", "user": self.owner or "",
                "node": first or "", "workdir": self.get("WorkDir", "WorkDir")}


# ---------------------------------------------------------------- log files
#
# Slurm knows a job's stdout/stderr paths only while slurmctld holds the job
# (pending, running, and MinJobAge after it ends); accounting does not store
# them here (AccountingStoreFlags has no job_script).  So the paths of the
# user's live jobs are recorded whenever the job list is fetched, and for jobs
# never seen live they are worked out from the submit line and the script.

LOG_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "rivanna_resource", "log_paths.json")
_LOG_CACHE_DAYS = 120
_cache_lock = threading.Lock()
_FILE_PATTERN = re.compile(r"%(\d*)([%AaJjNnstuxb])")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
NO_VAL = "4294967294"  # what %a becomes outside an array, or before a task is chosen


def expand_log_pattern(pattern, job: dict):
    """Expand Slurm's filename pattern for a job's batch step (see `man sbatch`,
    "filename pattern"); relative paths are taken from the job's work dir."""
    if not pattern:
        return None
    task = job.get("array_task")
    values = {
        "%": "%",
        "A": job.get("array_job_id") or job["raw_id"],
        "a": task or NO_VAL,
        "b": str(int(task) % 10) if task else "0",
        "J": job["raw_id"],
        "j": job["raw_id"],
        "N": job.get("node") or "",
        "n": "0", "t": "0", "s": "batch",
        "u": job.get("user") or "",
        "x": job.get("name") or "",
    }

    def sub(m):
        width, value = m.group(1), values[m.group(2)]
        return value.zfill(int(width)) if width and value.isdigit() else value

    path = _FILE_PATTERN.sub(sub, pattern)
    if not os.path.isabs(path) and job.get("workdir"):
        path = os.path.join(job["workdir"], path)
    return os.path.normpath(path)


def _read_log_cache() -> dict:
    try:
        with open(LOG_CACHE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remember_log_patterns(user) -> None:
    """Record the stdout/stderr patterns of the user's queued and running jobs.

    squeue prints them unexpanded (e.g. "logs/%x_%A_%a.log"); they are expanded
    when needed, with the node and task id the job ended up with.
    """
    try:
        out = _run(["squeue", "-a", "-h", "-u", user, "-O", "JobID:30,STDOUT:2000,STDERR:2000"])
    except QueryError:
        return
    now = int(time.time())
    with _cache_lock:
        cache = _read_log_cache()
        changed = False
        for line in out.splitlines():
            raw, so, se = line[:30].strip(), line[30:2030].strip(), line[2030:].strip()
            if not raw.isdigit() or not _clean(so):
                continue
            old = cache.get(raw) or {}
            entry = {"stdout": so, "stderr": _clean(se) or so, "seen": now}
            if (old.get("stdout"), old.get("stderr")) != (entry["stdout"], entry["stderr"]) \
                    or now - old.get("seen", 0) > 86400:
                cache[raw] = entry
                changed = True
        cutoff = now - _LOG_CACHE_DAYS * 86400
        for key in [k for k, v in cache.items() if v.get("seen", 0) < cutoff]:
            del cache[key]
            changed = True
        if not changed:
            return
        try:
            os.makedirs(os.path.dirname(LOG_CACHE), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(LOG_CACHE), suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(cache, f)
            os.replace(tmp, LOG_CACHE)
        except OSError:
            pass  # a lost cache entry only means a guessed path later


_OUT_OPTS = {"-o": "stdout", "--output": "stdout", "-e": "stderr", "--error": "stderr"}
_VALUE_OPTS = {"-i", "--input", "--export-file"} | set(_OUT_OPTS)


def _sbatch_outputs(tokens) -> dict:
    """{"stdout"/"stderr": pattern} from sbatch arguments (-o x, -ox, --output=x)."""
    found = {}
    for i, tok in enumerate(tokens):
        for opt, stream in _OUT_OPTS.items():
            if tok == opt and i + 1 < len(tokens):
                found[stream] = tokens[i + 1]
            elif opt.startswith("--") and tok.startswith(opt + "="):
                found[stream] = tok.split("=", 1)[1]
            elif not opt.startswith("--") and tok.startswith(opt) and len(tok) > 2:
                found[stream] = tok[2:]
    return found


def _guess_log_patterns(job: _Job):
    """Work out the -o/-e patterns from the submit line and the batch script.

    Returns ({"stdout", "stderr"} patterns, note) or (None, reason).  The
    script is read as it is now, so the guess is wrong if it changed since.
    """
    line = job.get("SubmitLine")
    workdir = job.get("WorkDir", "WorkDir")
    if not line or not workdir:
        return None, "Slurm no longer holds this job and its submit line is unknown"
    try:
        tokens = shlex.split(line)
    except ValueError:
        return None, "cannot parse the submit line"
    if tokens and os.path.basename(tokens[0]) == "sbatch":
        tokens = tokens[1:]
    found = _sbatch_outputs(tokens)
    script, script_found = None, {}
    if not any(t == "--wrap" or t.startswith("--wrap=") for t in tokens):
        for i, tok in enumerate(tokens):
            if tok.startswith("-") or (i and tokens[i - 1] in _VALUE_OPTS):
                continue
            path = tok if os.path.isabs(tok) else os.path.join(workdir, tok)
            if os.path.isfile(path):
                script = path
                break
        if script is None:
            if "stdout" not in found:
                return None, "the batch script named in the submit line no longer exists"
        else:
            try:
                with open(script, errors="replace") as f:
                    for text in f:
                        text = text.strip()
                        if not text or (text.startswith("#") and not text.startswith("#SBATCH")):
                            continue
                        if not text.startswith("#SBATCH"):
                            break  # sbatch stops reading options at the first command
                        try:
                            args = shlex.split(text[len("#SBATCH"):], comments=True)
                        except ValueError:
                            continue
                        script_found.update(_sbatch_outputs(args))
            except OSError:
                pass
    merged = dict(script_found, **found)  # the command line overrides the script
    array = job.pattern_fields()["array_job_id"]
    default = "slurm-%A_%a.out" if array else "slurm-%j.out"
    stdout = merged.get("stdout", default)
    patterns = {"stdout": stdout, "stderr": merged.get("stderr", stdout)}
    if script:
        note = (f"worked out from {script} as it is now (Slurm no longer holds the job); "
                "wrong if the script's #SBATCH lines changed since")
    else:
        note = "worked out from the submit line (Slurm no longer holds the job)"
    return patterns, note


def log_paths(job: _Job) -> dict:
    """{"stdout"/"stderr": {"path", "source", "note", "size"}} for a job's batch
    output; `size` (bytes, from stat, the file is not read) is None if missing."""
    out = _resolve_log_paths(job)
    for info in out.values():
        info["size"] = None
        if info["path"]:
            try:
                st = os.stat(info["path"])
                if stat.S_ISREG(st.st_mode):
                    info["size"] = st.st_size
            except OSError:
                pass
    return out


def _resolve_log_paths(job: _Job) -> dict:
    fields = job.pattern_fields()
    out = {}
    if _clean(job.live.get("StdOut")):
        for stream, key in (("stdout", "StdOut"), ("stderr", "StdErr")):
            path = _clean(job.live.get(key)) or _clean(job.live.get("StdOut"))
            out[stream] = {"path": path, "source": "slurm", "note": None}
        return out
    cache = _read_log_cache()
    entry = cache.get(fields["raw_id"]) or cache.get(fields["array_job_id"] or "")
    if entry:
        for stream in ("stdout", "stderr"):
            out[stream] = {"path": expand_log_pattern(entry[stream], fields),
                           "source": "recorded",
                           "note": "recorded while the job was queued or running"}
        return out
    patterns, note = _guess_log_patterns(job)
    for stream in ("stdout", "stderr"):
        out[stream] = {"path": expand_log_pattern(patterns[stream], fields) if patterns else None,
                       "source": "guessed" if patterns else None, "note": note}
    return out


def _tidy_log(text: str) -> str:
    """Drop colour codes, and keep only the last state of \r-redrawn lines
    (progress bars), as a terminal would show them."""
    text = _ANSI.sub("", text)
    lines = []
    for line in text.split("\n"):
        if "\r" in line:
            parts = [p for p in line.split("\r") if p]
            line = parts[-1] if parts else ""
        lines.append(line)
    return "\n".join(lines)


def job_log(job_id: str, stream: str = "stdout", max_bytes: int = 256 * 1024) -> dict:
    """The end of a job's stdout or stderr file (at most `max_bytes`).

    Only the current user's own jobs; the path comes from Slurm's record of the
    job, never from the caller.

    Returns:
        {"stream", "path", "source", "note", "same_as_stdout", "missing", "size",
         "mtime", "truncated", "text", "error"}
    """
    if stream not in ("stdout", "stderr"):
        raise ValueError("stream must be stdout or stderr")
    job = _Job(job_id)
    job.check_owner()
    paths = log_paths(job)
    info = paths[stream]
    out = dict(info, stream=stream, missing=False, size=None, mtime=None, truncated=False,
               text="", error=None,
               same_as_stdout=stream == "stderr" and info["path"] == paths["stdout"]["path"])
    path = info["path"]
    if not path:
        out.update(missing=True, error=info["note"] or "the log path is unknown")
        return out
    try:
        st = os.stat(path)
    except FileNotFoundError:
        out["missing"] = True
        return out
    except OSError as e:
        out["error"] = f"cannot read {path}: {e.strerror}"
        return out
    if not stat.S_ISREG(st.st_mode):
        out["error"] = f"{path} is not a regular file"
        return out
    start = max(st.st_size - max_bytes, 0)
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(max_bytes)
    except OSError as e:
        out["error"] = f"cannot read {path}: {e.strerror}"
        return out
    if start and b"\n" in data:
        data = data[data.index(b"\n") + 1:]  # begin at a whole line
    out.update(size=st.st_size, mtime=int(st.st_mtime), truncated=start > 0,
               text=_tidy_log(data.decode("utf-8", "replace")))
    return out


# --------------------------------------------------------------- GPU usage

def _gpu_peaks(tres_strings, gpus) -> dict:
    """Highest gres/gpuutil and gres/gpumem over a job's steps (Slurm samples
    them every JobAcctGatherFrequency seconds through NVML)."""
    util, mem = None, None
    for value in tres_strings:
        t = _tres(value)
        u = t.get("gres/gpuutil", "")
        if u.isdigit():
            util = max(util or 0, int(u))
        m = _bytes(t.get("gres/gpumem"))
        if m:
            mem = max(mem or 0, m)
    if util is None and mem is None:
        return None
    return {"gpus": gpus, "util_peak": util, "mem_peak": fmt_bytes(mem)}


def _sstat_max(raw_id) -> list:
    """TRESUsageInMax of each running step of a job (sstat)."""
    try:
        rows = _records(["sstat", "-a", "-n", "-P", "-j", raw_id, "-o", "JobID,TRESUsageInMax"],
                        ["step", "tres"], sep="|")
    except QueryError:
        return []
    return [r["tres"] for r in rows]


_SMI_FIELDS = ["index", "name", "utilization.gpu", "utilization.memory", "memory.used",
               "memory.total", "temperature.gpu", "power.draw"]


def gpu_snapshot(job_id: str) -> dict:
    """Run nvidia-smi inside one of the user's running jobs, right now.

    Uses `srun --jobid=<id> --overlap`, which starts a short step in the job's
    own allocation (it shows up among the job's steps as "gpu-check") and sees
    exactly the job's GPUs.  Only the first node of a multi-node job.
    """
    job = _Job(job_id)
    job.check_owner()
    if _base_state(job.state) != "RUNNING":
        raise ValueError(f"job {job_id} is {job.state}, not running")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    cmd = ["srun", f"--jobid={job.raw_id}", "--overlap", "-N1", "-n1", "-t", "1",
           "-J", "gpu-check", "nvidia-smi", "--query-gpu=" + ",".join(_SMI_FIELDS),
           "--format=csv,noheader,nounits"]
    out = _run(cmd, timeout=45, env=env)
    gpus = []
    for line in out.splitlines():
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(_SMI_FIELDS):
            continue
        row = {}
        for key, value in zip(_SMI_FIELDS, values):
            try:
                row[key] = float(value) if key != "name" else value
            except ValueError:
                row[key] = None  # "[N/A]", "[Not Supported]"
        gpus.append(row)
    if not gpus:
        raise QueryError("nvidia-smi printed nothing: " + (out.strip()[:200] or "no output"))
    return {"job": job_id, "node": job.pattern_fields()["node"], "at": int(time.time()),
            "gpus": gpus}


# ------------------------------------------------------------------ detail

def job_detail(job_id: str) -> dict:
    """Everything known about one job: sacct record and steps, scontrol's live
    view (command), where its output goes, efficiency, GPU usage, and the
    priority breakdown while it is pending.

    Args:
        job_id: the raw id (7006990) or the array form (7005762_9).

    Raises:
        ValueError: for a malformed id, QueryError if no source knows the job.
    """
    job = _Job(job_id)
    main, steps, live = job.main, job.steps, job.live
    get = job.get
    state, section = job.state, job.section
    alloc = _tres(main.get("AllocTRES")) or _tres(live.get("AllocTRES"))
    req = _tres(main.get("ReqTRES")) or _tres(live.get("ReqTRES"))
    gpus = _resources(alloc or req)["gpus"]
    req_mem = _bytes(main.get("ReqMem")) or _bytes(req.get("mem"))

    efficiency, gpu = None, None
    elapsed = int(main["ElapsedRaw"]) if main.get("ElapsedRaw", "").isdigit() else None
    if main and section == "ended" and elapsed:
        cpus = int(main["AllocCPUS"]) if main["AllocCPUS"].isdigit() else 0
        total_cpu = duration_seconds(main.get("TotalCPU"))
        peaks = [b for b in (_bytes(s.get("MaxRSS")) for s in steps + [main]) if b]
        peak = max(peaks) if peaks else None
        efficiency = {
            "cpu_time": fmt_duration(total_cpu),
            "cpu_pct": round(100.0 * total_cpu / (elapsed * cpus), 1)
            if total_cpu is not None and cpus else None,
            "mem_peak": fmt_bytes(peak),
            "mem_req": fmt_bytes(req_mem),
            "mem_pct": round(100.0 * peak / req_mem, 1) if peak and req_mem else None,
            "live": False,
        }
        if gpus:
            gpu = _gpu_peaks([s.get("TRESUsageInMax") for s in steps], gpus)
    elif section == "running":
        # sacct has a step's usage only once the step ends; sstat has it live.
        usage = _sstat_max(job.raw_id)
        mems = [b for b in (_bytes(_tres(u).get("mem")) for u in usage) if b]
        if mems:
            peak = max(mems)
            efficiency = {"cpu_time": None, "cpu_pct": None, "mem_peak": fmt_bytes(peak),
                          "mem_req": fmt_bytes(req_mem),
                          "mem_pct": round(100.0 * peak / req_mem, 1) if req_mem else None,
                          "live": True}
        if gpus:
            gpu = _gpu_peaks(usage, gpus)
    if gpu is not None:
        gpu["live"] = section == "running"

    priority = None
    if section == "pending":
        try:
            priority = _sprio(["-j", job_id])
        except QueryError:
            priority = None

    logs = None
    if job.owner == getpass.getuser():
        logs = log_paths(job)
        logs["same"] = logs["stdout"]["path"] == logs["stderr"]["path"]

    started = get("Start", "StartTime") if section != "pending" else None
    # An array task has two ids: 7005762_10 (array id) and its own job id
    # (7007060), which srun --jobid, sstat and scancel of one task need.
    shown_id = main.get("JobID") or (f"{live['ArrayJobId']}_{live['ArrayTaskId']}"
                                     if _clean(live.get("ArrayTaskId")) else live.get("JobId"))
    is_array = "_" in (shown_id or "")
    fields = [
        ("Array task", shown_id if is_array else None),
        ("Job ID", job.raw_id if is_array else shown_id),
        ("Name", get("JobName", "JobName")),
        ("User", job.owner if job.owner != getpass.getuser() else None),
        ("State", state),
        ("Reason", get("Reason", "Reason")),
        ("Exit code", get("ExitCode") if section == "ended" else None),
        ("Account / QOS", " / ".join(x for x in (get("Account", "Account"), get("QOS", "QOS")) if x)),
        ("Partition", get("Partition", "Partition")),
        ("Constraint", get("Constraints", "Features")),
        ("Requested", ",".join(f"{k}={v}" for k, v in req.items() if k != "billing")),
        ("Allocated", ",".join(f"{k}={v}" for k, v in alloc.items() if k != "billing")),
        ("Nodes", get("NodeList", "NodeList")),
        ("Planned nodes", _clean(live.get("SchedNodeList")) if section == "pending" else None),
        ("Dependency", _clean(live.get("Dependency"))),
        ("Submitted", get("Submit", "SubmitTime")),
        ("Expected start" if section == "pending" else "Started",
         _clean(live.get("StartTime")) if section == "pending" else started),
        ("Ended", get("End") if section == "ended" else None),
        ("Time limit", get("Timelimit", "TimeLimit")),
        ("Elapsed", None if section == "pending" else
         fmt_duration(elapsed) if elapsed is not None else _clean(live.get("RunTime"))),
        ("Work dir", get("WorkDir", "WorkDir")),
        ("Command", _clean(live.get("Command"))),
        ("Submit line", get("SubmitLine")),
    ]
    return {
        "id": main.get("JobID") or live.get("JobId"),
        "raw_id": job.raw_id,
        "state": _base_state(state),
        "section": section,
        "fields": [[k, v] for k, v in fields if v],
        "efficiency": efficiency,
        "gpu": gpu,
        "gpus": gpus,
        "logs": logs,
        "steps": [{
            "id": s["JobID"],
            "name": s["JobName"],
            "state": _base_state(s["State"]),
            "elapsed": fmt_duration(int(s["ElapsedRaw"])) if s["ElapsedRaw"].isdigit() else None,
            "cpu_time": fmt_duration(duration_seconds(s["TotalCPU"])),
            "max_rss": fmt_bytes(_bytes(s["MaxRSS"])),
            "gpu_util": _tres(s.get("TRESUsageInMax")).get("gres/gpuutil"),
            "gpu_mem": fmt_bytes(_bytes(_tres(s.get("TRESUsageInMax")).get("gres/gpumem"))),
            "exit_code": _clean(s["ExitCode"]),
        } for s in steps],
        "priority": priority,
        "live": bool(live),
    }


# ----------------------------------------------------------------- fairshare

@lru_cache_time(300)
def priority_config() -> dict:
    """How slurmctld computes job priorities (`scontrol show config`)."""
    cfg = {}
    for line in _run(["scontrol", "show", "config"], timeout=30).splitlines():
        key, sep, value = line.partition("=")
        if sep:
            cfg[key.strip()] = value.strip()
    weights = {}
    for name in ("Age", "Assoc", "FairShare", "JobSize", "Partition", "QOS"):
        value = cfg.get("PriorityWeight" + name, "")
        if value.isdigit() and int(value):
            weights[name] = int(value)
    tres = {k: v for k, v in (_tres(cfg.get("PriorityWeightTRES")) or {}).items()
            if v not in ("0", "")}
    flags = cfg.get("PriorityFlags", "")
    return {
        "type": cfg.get("PriorityType"),
        "multifactor": cfg.get("PriorityType") == "priority/multifactor",
        "algorithm": ("classic" if re.search(r"NO_FAIR_TREE|DEPTH_OBLIVIOUS", flags)
                      else "fair tree"),
        "flags": flags or None,
        "weights": weights,
        "tres_weights": tres,
        "decay_half_life": _clean(cfg.get("PriorityDecayHalfLife")),
        "max_age": _clean(cfg.get("PriorityMaxAge")),
        "usage_reset": _clean(cfg.get("PriorityUsageResetPeriod")),
        "calc_period": _clean(cfg.get("PriorityCalcPeriod")),
    }


_SSHARE_FIELDS = ["Account", "User", "RawShares", "NormShares", "RawUsage", "NormUsage",
                  "EffectvUsage", "FairShare", "LevelFS"]


def _num(value):
    value = _clean(value)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None if value.lower() != "inf" else float("inf")


@lru_cache_time(120)
def _all_fairshares() -> list:
    """(fairshare, raw usage) of every user association on the cluster."""
    out = []
    for r in _records(["sshare", "-a", "-P", "-n", "-o", "Account,User,RawUsage,FairShare"],
                      ["account", "user", "raw_usage", "fairshare"], sep="|"):
        fs = _num(r["fairshare"])
        if r["user"] and fs is not None:
            out.append((fs, _num(r["raw_usage"]) or 0))
    return out


def fairshare(user=None) -> dict:
    """The user's fairshare per account, where it ranks, and what it is worth.

    With the multifactor plugin a pending job's priority is the weighted sum
    of its factors (each 0..1): weight_FairShare x FairShare + weight_Age x
    (time pending / PriorityMaxAge, capped at 1) + ...  Under Fair Tree the
    FairShare factor is the user's rank among all users by usage relative to
    their shares (1.0 = least usage), so `rank` says how many compete above.

    Returns:
        {"user", "accounts": [...], "config": priority_config(), "pending": sprio rows}
    """
    user = user or getpass.getuser()
    rows = _records(["sshare", "-P", "-n", "-U", "-u", user, "-o", ",".join(_SSHARE_FIELDS)],
                    _SSHARE_FIELDS, sep="|")
    try:
        everyone = _all_fairshares()
    except QueryError:
        everyone = []
    accounts = []
    for r in rows:
        if r["User"] != user:
            continue
        fs = _num(r["FairShare"])
        rank = None
        if fs is not None and everyone:
            active = [f for f, usage in everyone if usage > 0]
            rank = {
                "above": sum(1 for f, _ in everyone if f > fs),
                "users": len(everyone),
                "active_above": sum(1 for f in active if f > fs),
                "active_users": len(active),
            }
        accounts.append({
            "account": r["Account"],
            "raw_shares": _num(r["RawShares"]),
            "norm_shares": _num(r["NormShares"]),
            "raw_usage": _num(r["RawUsage"]),
            "norm_usage": _num(r["NormUsage"]),
            "effective_usage": _num(r["EffectvUsage"]),
            "fairshare": fs,
            "level_fs": _num(r["LevelFS"]),
            "rank": rank,
        })
    try:
        pending = _sprio(["-u", user])
    except QueryError:
        pending = []
    return {"user": user, "accounts": accounts, "config": priority_config(),
            "pending": pending}
