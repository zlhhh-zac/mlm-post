#!/usr/bin/env python3
"""ChartQA V4 queue: resumable one-job-per-GPU scheduler for the six distillation groups.

Design notes
------------
* Every training stage starts again from the frozen H3 adapter; the queue never
  chains checkpoints between stages.
* ``smoke10`` trains on the shared first 32 rows of
  ``experiments/v4/shared/train.jsonl`` (materialised once and re-validated
  against the head of the training file), so all six groups see exactly the same
  sample order in the 10-update smoke.
* A job runs in its own session (process group) with a unique output directory
  ``experiments/v4/<group>/<stage>/run[.rN]``; retries never overwrite an earlier
  attempt.
* A GPU is usable only when it is not excluded (index 2 and 5 by default), has
  ``min_free_mib + margin_mib`` free and stays below ``max_utilization``; the
  check is repeated immediately before every launch. One job per device.
* After a stage ends successfully the original ``python -m chartqa.evaluate`` is
  run on the first 128 dev rows (A/B/C in full after the full epoch) with the
  absolute adapter path. Its artifacts stay where the pinned evaluator writes
  them (``experiments/v3``) and are referenced from
  ``experiments/v4/<group>/<stage>/eval/<tag>``.
* ``state.json`` plus ``manifest.jsonl`` make the queue resumable: finished jobs
  are skipped, a job whose process disappeared is retried, a job that is still
  alive aborts the restart instead of racing it.

Owned files: this script and ``configs/experiments/v4/``.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

TRAIN_STAGES = ("smoke10", "short100", "full")
EVAL_TAGS = ("dev128", "A", "B", "C")
EVAL_RANK = {"dev128": 0, "A": 1, "B": 2, "C": 3}


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path, default=None):
    try:
        with open(path, encoding="utf8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def append_jsonl(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def count_lines(path):
    total = 0
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                total += 1
    return total


def query_devices():
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.used,"
               "utilization.gpu,memory.total", "--format=csv,noheader,nounits"]
    rows = []
    for line in subprocess.check_output(command, text=True).splitlines():
        if not line.strip():
            continue
        index, uuid, free, used, util, total = [part.strip() for part in line.split(",")]
        rows.append(dict(index=int(index), uuid=uuid, free_mib=int(free), used_mib=int(used),
                         util=int(util), total_mib=int(total)))
    return rows


def query_apps():
    command = ["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid",
               "--format=csv,noheader,nounits"]
    finished = subprocess.run(command, capture_output=True, text=True)
    rows = []
    for line in finished.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            rows.append(dict(pid=int(parts[0]), used_mib=int(parts[1]), uuid=parts[2]))
        except ValueError:
            continue
    return rows


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Queue:
    def __init__(self, root, config, experiments, options):
        self.root = Path(root).resolve()
        self.config = config
        self.experiments = experiments
        self.options = options
        self.out_root = self.root / config["out_root"]
        self.state_path = self.out_root / "state.json"
        self.manifest = self.out_root / "manifest.jsonl"
        state = read_json(self.state_path, None) or {"jobs": {}, "queue": {}}
        state.setdefault("jobs", {})
        self.state = state
        self.jobs = {}
        self.order = []
        self.stop = False
        self.started = stamp()

    # ---------------------------------------------------------------- planning
    def shared_path(self, key):
        return self.root / self.config["shared"][key]

    def eval_spec(self, tag):
        return dict(self.config["eval"]["tags"][tag])

    def stage_spec(self, stage):
        return dict(self.config["stages"][stage])

    def build_plan(self):
        jobs = {}
        order = []
        eval_cfg = self.config["eval"]
        for teacher in self.config.get("teachers", []):
            job_id = "teacher." + teacher["name"]
            adapter = teacher.get("adapter")
            jobs[job_id] = dict(
                id=job_id, kind="eval", exp="TEACHER", stage="teacher", tag="dev128",
                deps=[], out=self.out_root / "teacher" / teacher["name"] / "eval" / "dev128",
                min_free_mib=int(teacher.get("min_free_mib", eval_cfg["min_free_mib"])),
                config=self.root / teacher.get("config", eval_cfg["config"]),
                split="dev", limit=int(teacher.get("limit", eval_cfg["dev_limit"])),
                adapter=(self.root / adapter) if adapter else None,
                fixed_adapter=(self.root / adapter) if adapter else None,
                blocked=None if adapter else "chartqa.evaluate requires an adapter: no no-LoRA path yet",
                label="dev%d" % int(teacher.get("limit", eval_cfg["dev_limit"])),
                note=teacher.get("note", ""))
            order.append(job_id)
        for group in self.config["groups"]:
            if group not in self.experiments["groups"]:
                raise SystemExit("Unknown group %s in queue.yaml" % group)
            previous = None
            for stage in TRAIN_STAGES:
                spec = self.stage_spec(stage)
                job_id = "%s.%s" % (group, stage)
                data_key = spec["data"]
                jobs[job_id] = dict(
                    id=job_id, kind="train", exp=group, stage=stage, tag="",
                    deps=[previous] if previous else [],
                    out=self.out_root / group / stage,
                    min_free_mib=int(spec["min_free_mib"]),
                    steps=int(spec["steps"]), data=self.shared_path(data_key),
                    blocked=None, label="%s steps" % spec["steps"],
                    note=self.experiments["groups"][group]["name"])
                order.append(job_id)
                for tag in spec.get("evals", []):
                    eval_id = "%s.%s.eval.%s" % (group, stage, tag)
                    jobs[eval_id] = dict(
                        id=eval_id, kind="eval", exp=group, stage=stage, tag=tag,
                        deps=[job_id],
                        out=self.out_root / group / stage / "eval" / tag,
                        min_free_mib=int(eval_cfg["min_free_mib"]),
                        config=self.root / eval_cfg["config"],
                        split=self.eval_spec(tag)["split"],
                        limit=self.eval_spec(tag).get("limit"),
                        adapter=None, fixed_adapter=None,
                        blocked=None, label=tag, note=spec.get("label", ""))
                    order.append(eval_id)
                previous = job_id
        rank = dict((stage, position) for position, stage in enumerate(TRAIN_STAGES))
        group_rank = dict((group, position) for position, group in enumerate(self.config["groups"]))
        order.sort(key=lambda key: (rank[jobs[key]["stage"]],
                                    0 if jobs[key]["kind"] == "train" else 1 + EVAL_RANK[jobs[key]["tag"]],
                                    group_rank.get(jobs[key]["exp"], 99)))
        self.jobs = jobs
        self.order = order
        return jobs, order    # ------------------------------------------------------------- persistence
    def save(self):
        self.state["queue"] = dict(pid=os.getpid(), started=self.started,
                                   updated=stamp(), host=os.uname().nodename)
        write_json(self.state_path, self.state)

    def remember(self, job, **fields):
        row = self.state["jobs"].setdefault(job["id"], {})
        row.update(fields)
        row["updated"] = stamp()
        self.save()

    def event(self, job, kind, **fields):
        append_jsonl(self.manifest, dict(at=stamp(), job=job["id"], kind=kind,
                                         exp=job["exp"], stage=job["stage"],
                                         tag=job["tag"], **fields))

    def attempts(self, job):
        return int(self.state["jobs"].get(job["id"], {}).get("attempt", 0))

    def run_dir(self, job, attempt):
        return job["out"] / ("run" if attempt <= 1 else "run.r%d" % attempt)

    # ------------------------------------------------------------- guard rails
    def allowed_uuids(self, devices):
        excluded = set(int(i) for i in self.config["gpu"].get("exclude_indices", []))
        banned = set(self.config["gpu"].get("exclude_uuids", []))
        allowed = {}
        for device in devices:
            if device["index"] in excluded or device["uuid"] in banned:
                continue
            allowed[device["uuid"]] = device
        return allowed

    def eligible(self, device, job, margin, max_util):
        return (device["free_mib"] >= job["min_free_mib"] + margin
                and device["util"] <= max_util)

    def pick_device(self, allowed, busy, job):
        margin = int(self.config["gpu"]["margin_mib"])
        max_util = int(self.config["gpu"]["max_utilization"])
        free = [d for uid, d in allowed.items() if uid not in busy and self.eligible(d, job, margin, max_util)]
        if not free:
            return None
        free.sort(key=lambda d: (d["util"] // 10, -d["free_mib"]))
        return free[0]["uuid"]

    # ---------------------------------------------------------------- preflight
    def preflight(self, write=False):
        problems, notes = [], []
        shared_train = self.shared_path("train")
        if not shared_train.is_file() or shared_train.stat().st_size == 0:
            problems.append("missing training manifest %s" % shared_train)
        init = self.root / self.config["student"]["init"] / "adapter_model.safetensors"
        if not init.is_file():
            problems.append("missing H3 adapter %s" % init)
        smoke_path = self.shared_path("smoke")
        if smoke_path.is_file():
            rows = count_lines(smoke_path)
            if rows != int(self.config["shared"]["smoke_samples"]):
                problems.append("smoke subset has %d rows, expected %d" % (
                    rows, int(self.config["shared"]["smoke_samples"])))
        for tag, spec in self.config["eval"]["tags"].items():
            if spec["split"] not in ("dev", "A", "B", "C"):
                problems.append("unknown eval split %s" % spec["split"])
        free_gib = shutil.disk_usage(self.root).free / float(2 ** 30)
        need = int(self.config["queue"]["min_disk_gib"])
        if free_gib < need:
            problems.append("only %.1f GiB free, queue requires %d GiB" % (free_gib, need))
        devices = query_devices()
        allowed = self.allowed_uuids(devices)
        if not allowed:
            problems.append("no allowed GPU: every card is excluded")
        if len(allowed) < 1:
            problems.append("cannot schedule")
        for uid, device in sorted(allowed.items(), key=lambda item: item[1]["index"]):
            notes.append("gpu%d %s free=%dMiB used=%dMiB util=%d%%" %
                         (device["index"], uid, device["free_mib"], device["used_mib"], device["util"]))
        if write:
            self.out_root.mkdir(parents=True, exist_ok=True)
        return problems, notes, devices

    def worker_present(self):
        script = ("set -e; cd %s; source scripts/env.sh; python -c "
                  "'import importlib; importlib.import_module(\"chartqa.training.gkd.worker\")'"
                  % shlex.quote(str(self.root)))
        finished = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True)
        return finished.returncode == 0, (finished.stdout + finished.stderr).strip()[-400:]

    # ------------------------------------------------------- shared smoke rows
    def smoke_digest(self):
        source = self.shared_path("train")
        keep = int(self.config["shared"]["smoke_samples"])
        chunk, kept = [], 0
        with open(source, "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                chunk.append(line)
                kept += 1
                if kept == keep:
                    break
        if kept != keep:
            raise SystemExit("training manifest has %d rows, smoke needs %d" % (kept, keep))
        body = b"".join(chunk)
        for line in chunk:
            json.loads(line)
        return body, hashlib.sha256(body).hexdigest()

    def ensure_smoke(self):
        body, digest = self.smoke_digest()
        target = self.shared_path("smoke")
        target.parent.mkdir(parents=True, exist_ok=True)
        current = sha256(target) if target.is_file() else None
        if current != digest:
            temporary = target.with_name(target.name + ".tmp")
            with open(temporary, "wb") as handle:
                handle.write(body)
            os.replace(temporary, target)
            append_jsonl(self.manifest, dict(at=stamp(), job="shared", kind="smoke-written",
                                             path=str(target.relative_to(self.root)),
                                             rows=int(self.config["shared"]["smoke_samples"]),
                                             sha256=digest))
        write_json(target.parent / "smoke32.json", dict(
            at=stamp(), rows=int(self.config["shared"]["smoke_samples"]), sha256=digest,
            source=str(self.shared_path("train").relative_to(self.root)),
            source_sha256=sha256(self.shared_path("train")),
            source_rows=count_lines(self.shared_path("train")),
            policy="first rows of the shared training manifest, identical for all groups"))
        return digest

    # ------------------------------------------------------------------ launch
    def train_script(self, job, gpu, run_dir):
        return "\n".join([
            "set -euo pipefail",
            "cd %s" % shlex.quote(str(self.root)),
            "source scripts/env.sh",
            "export TMPDIR=%s" % shlex.quote(str(job["out"] / "tmp")),
            "mkdir -p \"$TMPDIR\"",
            "export CHARTQA_GPU=%s CUDA_VISIBLE_DEVICES=%s PYTHONUNBUFFERED=1" % (gpu, gpu),
            "exec python -m chartqa.training.gkd.worker --exp %s --data %s --out %s --steps %d" % (
                job["exp"], shlex.quote(str(job["data"])), shlex.quote(str(run_dir)), job["steps"]),
        ])

    def eval_script(self, job, gpu):
        limit = "" if job["limit"] is None else " --limit %d" % int(job["limit"])
        return "\n".join([
            "set -euo pipefail",
            "cd %s" % shlex.quote(str(self.root)),
            "source scripts/env.sh",
            "export TMPDIR=%s" % shlex.quote(str(job["out"] / "tmp")),
            "mkdir -p \"$TMPDIR\"",
            "export CHARTQA_GPU=%s PYTHONUNBUFFERED=1" % gpu,
            "exec python -m chartqa.evaluate --config %s --adapter %s --split %s%s --execute" % (
                shlex.quote(str(job["config"])), shlex.quote(str(job["adapter"])),
                job["split"], limit),
        ])    # --------------------------------------------------------------- scheduler
    def prepare(self):
        self.out_root.mkdir(parents=True, exist_ok=True)
        (self.out_root / "shared").mkdir(exist_ok=True)
        for job in self.jobs.values():
            if job.get("blocked"):
                self.remember(job, state="blocked", reason=job["blocked"])
                self.event(job, "blocked", reason=job["blocked"])
        self.save()
        digest = self.ensure_smoke()
        print("smoke subset sha256=%s" % digest)

    def job_state(self, job_id):
        return self.state["jobs"].get(job_id, {}).get("state", "pending")

    def done(self, job_id):
        return self.job_state(job_id) == "done"

    def deps_done(self, job):
        return all(self.done(dep) for dep in job["deps"] if dep in self.jobs)

    def retryable(self, job):
        attempt = self.attempts(job)
        limit = int(self.config["queue"]["max_attempts"])
        if attempt >= limit:
            return False
        state = self.job_state(job["id"])
        if state == "failed":
            return bool(self.options.retry_failed)
        return state in ("pending", "interrupted")

    def claimable(self, job):
        state = self.job_state(job["id"])
        if state in ("done", "blocked", "running"):
            return False
        if state == "failed":
            return bool(self.options.retry_failed)
        return self.retryable(job) or state == "pending"

    def snapshot_eval_root(self):
        base = self.root / "experiments/v3"
        if not base.is_dir():
            return set()
        return set(path.name for path in base.iterdir() if path.is_dir())

    def start(self, job, gpu, active, before):
        attempt = self.attempts(job) + 1
        out = job["out"]
        out.mkdir(parents=True, exist_ok=True)
        if job["kind"] == "train":
            run_dir = self.run_dir(job, attempt)
            if run_dir.exists():
                raise SystemExit("refusing to reuse existing output %s" % run_dir)
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            log_path = out / ("run.log" if attempt == 1 else "run.r%d.log" % attempt)
            script = self.train_script(job, gpu, run_dir)
        else:
            run_dir = out
            log_path = out / "run.log"
            script = self.eval_script(job, gpu)
            before = self.snapshot_eval_root()
        log = open(log_path, "a", encoding="utf8")
        log.write("\n===== %s attempt %d gpu %s =====\n" % (stamp(), attempt, gpu))
        log.flush()
        process = subprocess.Popen(["/bin/bash", "-c", script], cwd=str(self.root),
                                   env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        log.close()
        write_json(out / "status.json", dict(job=job["id"], exp=job["exp"], stage=job["stage"],
                                             tag=job["tag"], state="running", attempt=attempt,
                                             exit=None, gpu=gpu, pid=process.pid,
                                             command=script, started=stamp(), finished=None,
                                             problems=[], note=job.get("note", "")))
        self.remember(job, state="running", attempt=attempt, gpu=gpu, pid=process.pid,
                      started=stamp(), exit=None)
        self.event(job, "start", attempt=attempt, gpu=gpu, pid=process.pid,
                   output=str(out.relative_to(self.root)))
        active[job["id"]] = dict(proc=process, job=job, gpu=gpu, attempt=attempt,
                                 started=time.time(), peak_mib=0, before=before)
        print("[%s] start %-26s gpu=%s attempt=%d" % (time.strftime("%H:%M:%S"), job["id"], gpu, attempt))

    def peak_for(self, rows, pgid):
        total = 0
        for row in rows:
            try:
                if os.getpgid(row["pid"]) == pgid:
                    total += row["used_mib"]
            except (ProcessLookupError, PermissionError):
                continue
        return total

    def verify_train(self, job, run_dir):
        problems, detail = [], {}
        adapter = run_dir / "adapter" / "adapter_model.safetensors"
        if not adapter.is_file() or adapter.stat().st_size == 0:
            problems.append("worker did not write adapter/adapter_model.safetensors")
            detail["adapter"] = None
        else:
            detail["adapter"] = str(adapter)
            detail["adapter_sha256"] = sha256(adapter)
            detail["adapter_bytes"] = adapter.stat().st_size
        metrics = run_dir / "metrics.jsonl"
        rows = count_lines(metrics) if metrics.is_file() else 0
        detail["metrics_rows"] = rows
        if rows == 0:
            problems.append("worker did not write metrics.jsonl")
        elif job["steps"] > 0 and rows != job["steps"]:
            problems.append("metrics.jsonl holds %d updates, expected %d" % (rows, job["steps"]))
        return problems, detail

    def match_eval_dir(self, job, before):
        base = self.root / "experiments/v3"
        if not base.is_dir():
            return None
        fresh = [base / name for name in set(path.name for path in base.iterdir())
                 if name not in before]
        hits = []
        for candidate in fresh:
            config = read_json(candidate / "config.json", {}) or {}
            experiment = config.get("experiment", {})
            result = read_json(candidate / "result.json", None)
            if (str(experiment.get("adapter")) == str(job["adapter"])
                    and experiment.get("split") == job["split"]
                    and experiment.get("limit") == job["limit"]
                    and isinstance(result, dict) and result.get("exit_code") == 0):
                hits.append(candidate)
        if len(hits) != 1:
            if hits:
                self.event(job, "ambiguous-eval", candidates=[str(path) for path in hits])
            return None
        return hits[0]

    def finalize_eval(self, job, entry, code):
        problems, detail = [], {}
        if code != 0:
            problems.append("evaluate exited %s" % code)
        source = self.match_eval_dir(job, entry["before"])
        if source is None:
            problems.append("no new experiments/v3 evaluation directory matched this adapter")
        else:
            metrics = read_json(source / "metrics.json", None)
            performance = read_json(source / "performance.json", None)
            detail["source"] = str(source.relative_to(self.root))
            if metrics is None:
                problems.append("evaluation wrote no metrics.json")
            else:
                detail["metrics"] = metrics
                calculator = metrics.get("calculator", {})
                detail["answer_accuracy"] = calculator.get("accuracy", calculator.get("answer_accuracy"))
                detail["pair_accuracy"] = calculator.get("pair_accuracy")
            if performance:
                detail["seconds"] = round(performance.get("seconds", 0), 1)
                detail["requests"] = performance.get("requests")
            for name in ("metrics.json", "performance.json", "config.json"):
                if (source / name).is_file():
                    shutil.copy2(source / name, job["out"] / name)
            write_json(job["out"] / "source.json",
                       dict(source=str(source), split=job["split"], limit=job["limit"],
                            adapter=str(job["adapter"]), matched_at=stamp()))
        return problems, detail

    def finalize(self, job_id, active, code):
        entry = active.pop(job_id)
        job, seconds = entry["job"], time.time() - entry["started"]
        out = job["out"]
        if job["kind"] == "train":
            run_dir = self.run_dir(job, entry["attempt"])
            if code == 0:
                problems, detail = self.verify_train(job, run_dir)
            else:
                problems, detail = ["worker exited %s" % code], {}
        else:
            problems, detail = self.finalize_eval(job, entry, code)
        state = "done" if code == 0 and not problems else "failed"
        payload = dict(job=job_id, exp=job["exp"], stage=job["stage"], tag=job["tag"],
                       state=state, attempt=entry["attempt"], exit=code, gpu=entry["gpu"],
                       pid=entry["proc"].pid, started=stamp(), finished=stamp(),
                       seconds=round(seconds, 1), peak_mib=entry["peak_mib"],
                       problems=problems, note=job.get("note", ""))
        payload.update({key: value for key, value in detail.items() if key != "metrics"})
        write_json(out / "status.json", payload)
        write_json(out / "result.json", dict(payload, detail=detail))
        self.remember(job, state=state, exit=code, gpu=entry["gpu"], finished=stamp(),
                      seconds=payload["seconds"], peak_mib=entry["peak_mib"], problems=problems)
        self.event(job, state, exit=code, gpu=entry["gpu"], seconds=payload["seconds"],
                   peak_mib=entry["peak_mib"], problems=problems,
                   output=str(out.relative_to(self.root)))
        print("[%s] %-7s %-26s exit=%s %.0fs peak=%dMiB %s" % (
            time.strftime("%H:%M:%S"), state, job_id, code, seconds, entry["peak_mib"],
            "; ".join(problems)))

    def sweep(self, active):
        rows = query_apps()
        for job_id in list(active):
            entry = active[job_id]
            entry["peak_mib"] = max(entry["peak_mib"], self.peak_for(rows, entry["proc"].pid))
            code = entry["proc"].poll()
            if code is not None:
                self.finalize(job_id, active, code)

    def training_adapter(self, job):
        if job["kind"] != "eval" or job.get("fixed_adapter") is not None:
            return job.get("fixed_adapter")
        train_id = "%s.%s" % (job["exp"], job["stage"])
        if train_id not in self.jobs:
            return None
        if not self.done(train_id):
            return None
        return self.run_dir(self.jobs[train_id], self.attempts(self.jobs[train_id])) / "adapter"

    def assign(self, active):
        devices = query_devices()
        allowed = self.allowed_uuids(devices)
        busy = set(entry["gpu"] for entry in active.values())
        capacity = int(self.config["queue"]["max_parallel"]) - len(active)
        for job_id in self.order:
            if capacity <= 0 or self.stop:
                break
            if job_id in active:
                continue
            job = self.jobs[job_id]
            if job.get("blocked"):
                continue
            if not self.claimable(job) or not self.deps_done(job):
                continue
            if job["kind"] == "eval":
                job["adapter"] = job.get("fixed_adapter") or self.training_adapter(job)
                if job["adapter"] is None:
                    continue
            gpu = self.pick_device(allowed, busy, job)
            if gpu is None:
                continue
            before = set()
            self.start(job, gpu, active, before)
            busy.add(gpu)
            capacity -= 1    # ------------------------------------------------------------------ modes
    def apply_filters(self):
        stages = set(self.options.stages or [])
        groups = set(self.options.groups or [])
        ids = set(self.options.jobs or [])
        keep = []
        for order_id in self.order:
            job = self.jobs[order_id]
            if ids and order_id not in ids:
                continue
            if stages and job["stage"] not in stages:
                continue
            if groups and job["exp"] not in groups:
                continue
            keep.append(order_id)
        selected = dict((key, self.jobs[key]) for key in keep)
        for job in selected.values():
            job["deps"] = [dep for dep in job["deps"] if dep in selected]
        self.jobs = selected
        self.order = keep
        if self.options.max_parallel:
            self.config["queue"]["max_parallel"] = int(self.options.max_parallel)

    def pending(self):
        return [job_id for job_id, job in self.jobs.items()
                if not job.get("blocked") and self.claimable(job) and self.deps_done(job)]

    def recover(self):
        for job_id, row in list(self.state["jobs"].items()):
            if row.get("state") != "running":
                continue
            pid = row.get("pid")
            if alive(pid):
                raise SystemExit("job %s is still running (pid %s); stop it first or wait" % (job_id, pid))
            row.update(state="interrupted", updated=stamp())
            if job_id in self.jobs:
                self.event(self.jobs[job_id], "interrupted", pid=pid)
            else:
                self.event(dict(id=job_id, exp="?", stage="?", tag=""), "interrupted", pid=pid)
        self.save()

    def warn_hidden(self):
        for job_id, row in sorted(self.state["jobs"].items()):
            state = row.get("state")
            if state in ("failed", "interrupted") and job_id not in self.jobs:
                print("WARNING: %s is %s but is outside the current filter; "
                      "rerun without filters to clear it" % (job_id, state))

    def install_handlers(self):
        def handler(signum, frame):
            self.stop = True
            print("\nReceived signal %d: stopping after this poll; children are terminated next." % signum)
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def shutdown(self, active):
        for job_id, entry in list(active.items()):
            process = entry["proc"]
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.time() + 20
            while process.poll() is None and time.time() < deadline:
                time.sleep(0.5)
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            self.remember(entry["job"], state="interrupted", exit=process.returncode,
                          finished=stamp())
            self.event(entry["job"], "interrupted", exit=process.returncode)

    def rows(self):
        table = []
        for order_id in self.order:
            job = self.jobs[order_id]
            status = read_json(job["out"] / "result.json", None) or {}
            imported = read_json(job["out"] / "import.json", None)
            if imported is not None and self.job_state(order_id) == "done":
                status = imported
            table.append(dict(
                job=order_id, stage=job["stage"], exp=job["exp"], tag=job["tag"],
                state=self.job_state(order_id), gpu=status.get("gpu"),
                seconds=status.get("seconds"), peak_mib=status.get("peak_mib"),
                exit=status.get("exit"), answer_accuracy=status.get("answer_accuracy"),
                pair_accuracy=status.get("pair_accuracy"),
                adapter_sha256=status.get("adapter_sha256"),
                metrics_rows=status.get("metrics_rows"),
                problems=status.get("problems", [])))
        return table

    def summarize(self):
        table = self.rows()
        report = self.out_root / "report"
        write_json(report / "summary.json",
                   dict(generated=stamp(), host=os.uname().nodename,
                        config=dict(out_root=self.config["out_root"],
                                    groups=self.config["groups"],
                                    max_parallel=self.config["queue"]["max_parallel"],
                                    exclude=self.config["gpu"]["exclude_indices"]),
                        jobs=table))
        lines = ["# ChartQA V4 queue report", "", "generated %s" % stamp(), "",
                 "| job | state | gpu | s | peak MiB | acc | pair | problems |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for row in table:
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                row["job"], row["state"], row["gpu"] or "-", row["seconds"] or "-",
                row["peak_mib"] or "-", row["answer_accuracy"], row["pair_accuracy"],
                "; ".join(row["problems"]) or "-"))
        (report / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        print("summary: %d done, %d failed, %d pending -> %s" % (
            sum(1 for row in table if row["state"] == "done"),
            sum(1 for row in table if row["state"] == "failed"),
            sum(1 for row in table if row["state"] == "pending"),
            report / "summary.json"))
        return table

    def unresolved(self, table):
        bad = [row for row in table if row["state"] != "done"]
        if not bad:
            return 0
        for row in bad:
            print("UNRESOLVED %-28s %-9s %s" % (row["job"], row["state"],
                                                "; ".join(row["problems"])))
        return 1

    def print_plan(self, devices):
        allowed = self.allowed_uuids(devices)
        margin = int(self.config["gpu"]["margin_mib"])
        max_util = int(self.config["gpu"]["max_utilization"])
        print("plan: %d jobs, out_root=%s" % (len(self.order), self.out_root))
        for order_id in self.order:
            job = self.jobs[order_id]
            fits = sum(1 for device in allowed.values() if self.eligible(device, job, margin, max_util))
            if job["kind"] == "train":
                body = "steps=%d data=%s" % (job["steps"], job["data"].name)
            else:
                body = "split=%s limit=%s adapter=%s" % (job["split"], job["limit"],
                                                         (str(job.get("adapter")) if job.get("adapter") else "stage-run"))
            flag = " BLOCKED" if job.get("blocked") else ""
            print("  %-28s %-8s %-7s need=%dMiB cards=%d deps=%s%s\n      %s" % (
                order_id, job["kind"], job["stage"], job["min_free_mib"], fits,
                ",".join(job["deps"]) or "-", flag, body))
        for device in sorted(allowed.values(), key=lambda item: item["index"]):
            print("  gpu%d free=%dMiB used=%dMiB util=%d%%" % (
                device["index"], device["free_mib"], device["used_mib"], device["util"]))

    def dry_run(self):
        self.build_plan()
        self.apply_filters()
        problems, notes, devices = self.preflight(write=False)
        print("dry-run: nothing is launched, no file is written")
        train_path = self.shared_path("train")
        if train_path.is_file():
            print("root=%s train=%s rows=%d" % (self.root, train_path, count_lines(train_path)))
            body, digest = self.smoke_digest()
            print("smoke subset: %d rows from the head of the training file, sha256=%s" % (
                int(self.config["shared"]["smoke_samples"]), digest))
        else:
            print("root=%s train=%s MISSING (data staging pending)" % (self.root, train_path))
        accum = int(self.experiments["invariants"]["optim"]["grad_accum"])
        for stage in TRAIN_STAGES:
            spec = self.stage_spec(stage)
            rows = int(self.config["shared"]["smoke_samples"]) if spec["data"] == "smoke" else (
                count_lines(train_path) if train_path.is_file() else 0)
            updates = spec["steps"]
            if updates == -1:
                updates = -(-rows // accum)
            print("%s: %d updates x %d samples = %d draws over %d rows (%.1f passes)" % (
                stage, updates, accum, updates * accum, rows,
                (updates * accum) / float(rows) if rows else 0.0))
        print("H3 init=%s" % (self.root / self.config["student"]["init"]))
        self.print_plan(devices)
        present, message = self.worker_present()
        print("worker import: %s%s" % ("ok" if present else "MISSING", "" if present else " (%s)" % message))
        for problem in problems:
            print("PREFLIGHT: %s" % problem)
        for note in notes:
            print("gpu %s" % note)
        return 0 if not problems else 1

    def status(self):
        self.build_plan()
        self.apply_filters()
        for row in self.rows():
            print("%-28s %-9s gpu=%-38s %6ss peak=%6s acc=%-8s pair=%-8s %s" % (
                row["job"], row["state"], row["gpu"] or "-", row["seconds"] or "-",
                row["peak_mib"] or "-", row["answer_accuracy"], row["pair_accuracy"],
                "; ".join(row["problems"])))
        return 0

    def import_rescore(self, job_id, replay_dir):
        """Audit an independent scoring replay and let the queue accept its metrics.

        The original failed event stays in manifest.jsonl.  This only appends new
        events and marks the job resolved_by=rescore-import after re-verifying the
        replay evidence against the trained adapter and the untouched predictions.
        """
        if not replay_dir:
            raise SystemExit("--from DIR is required with --import-rescore")
        self.build_plan()
        if job_id not in self.jobs:
            raise SystemExit("unknown job id %s" % job_id)
        job = self.jobs[job_id]
        if job["kind"] != "eval":
            raise SystemExit("only evaluation jobs can import a rescore")
        self.out_root.mkdir(parents=True, exist_ok=True)
        lock = (self.out_root / "queue.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("queue is running (%s is held); stop it before importing" % lock.name)
        row = self.state["jobs"].get(job_id, {})
        if row.get("state") != "failed":
            raise SystemExit("job %s state is %r; import only applies to failed jobs" % (job_id, row.get("state")))
        if row.get("resolved_by"):
            raise SystemExit("job %s is already resolved by %s" % (job_id, row.get("resolved_by")))
        replay_dir = Path(replay_dir)
        if not replay_dir.is_absolute():
            replay_dir = self.root / replay_dir
        replay_dir = replay_dir.resolve()
        evidence = read_json(replay_dir / "replay.json", None)
        if not isinstance(evidence, dict):
            raise SystemExit("no replay.json in %s" % replay_dir)
        train_id = "%s.%s" % (job["exp"], job["stage"])
        if self.state["jobs"].get(train_id, {}).get("state") != "done":
            raise SystemExit("training job %s is not done" % train_id)
        adapter = self.training_adapter(job)
        adapter_file = adapter / "adapter_model.safetensors"
        source_text = str(evidence.get("source", ""))
        source = self.root / source_text

        def check(condition, message):
            if not condition:
                raise SystemExit("import refused: " + message)

        check(evidence.get("job") == job_id, "replay job id mismatch")
        check(evidence.get("split") == job["split"] and evidence.get("limit") == job["limit"], "replay split/limit mismatch")
        check(adapter_file.is_file(), "adapter missing")
        check(Path(evidence.get("adapter", "")).resolve() == adapter.resolve(), "replay adapter path differs from the training run")
        check(evidence.get("adapter_sha256") == sha256(adapter_file), "adapter sha256 mismatch")
        check(source_text.startswith("experiments/v3/transformers-") and source.is_dir(), "source must be the failed experiments/v3 evaluation directory")
        predictions = source / "predictions.jsonl"
        check(predictions.is_file(), "source predictions missing")
        check(evidence.get("predictions_sha256") == sha256(predictions), "predictions sha256 changed")
        check((read_json(source / "result.json", {}) or {}).get("exit_code") == evidence.get("source_failed_exit") not in (0, None), "source failure evidence mismatch")
        metrics = read_json(replay_dir / "metrics.json", None)
        check(isinstance(metrics, dict) and evidence.get("metrics_sha256") == sha256(replay_dir / "metrics.json"), "metrics sha256 mismatch")
        total = int(evidence.get("rows", -1))
        check(total == evidence.get("inputs") == evidence.get("predictions_rows") == count_lines(predictions), "row counts disagree")
        check(metrics["raw"]["overall"]["total"] == total and metrics["calculator"]["overall"]["total"] == total, "metric denominators differ from rows")
        check(metrics["paired"]["text_identical"]["rows"] == total and metrics["paired"]["official_score"]["denominator"] == total, "paired denominators differ from rows")
        check(count_lines(replay_dir / "raw.jsonl") == total and count_lines(replay_dir / "calculator.jsonl") == total, "replay row views incomplete")
        check(row.get("exit") not in (0, None), "original job did not record a failing exit")
        imported = dict(job=job_id, exp=job["exp"], stage=job["stage"], tag=job["tag"], state="done",
                        resolved_by="rescore-import", original_state=row.get("state"), original_exit=row.get("exit"),
                        gpu=row.get("gpu"), seconds=evidence.get("score_seconds"), peak_mib=row.get("peak_mib", 0),
                        exit=row.get("exit"), answer_accuracy=evidence.get("calculator_accuracy"),
                        pair_accuracy=None, adapter_sha256=evidence.get("adapter_sha256"),
                        metrics_rows=total, denominator=total, source=source_text,
                        replay=str(replay_dir.relative_to(self.root)) if replay_dir.is_relative_to(self.root) else str(replay_dir),
                        predictions_sha256=evidence.get("predictions_sha256"), metrics_sha256=evidence.get("metrics_sha256"),
                        command=evidence.get("command"), original_problems=row.get("problems", []), problems=[],
                        note=job.get("note", ""), imported=stamp())
        write_json(job["out"] / "import.json", imported)
        self.event(job, "rescore-import", replay=imported["replay"], source=imported["source"],
                   command=imported["command"], predictions_sha256=imported["predictions_sha256"],
                   metrics_sha256=imported["metrics_sha256"], adapter_sha256=imported["adapter_sha256"],
                   denominator=total, raw_accuracy=evidence.get("raw_accuracy"),
                   calculator_accuracy=evidence.get("calculator_accuracy"),
                   original_exit=row.get("exit"), original_problems=row.get("problems", []))
        self.event(job, "done", resolved_by="rescore-import", replay=imported["replay"], exit=row.get("exit"), problems=[])
        self.remember(job, state="done", resolved_by="rescore-import",
                      rescore=dict(replay=imported["replay"], metrics_sha256=imported["metrics_sha256"],
                                   predictions_sha256=imported["predictions_sha256"], denominator=total,
                                   imported=imported["imported"], command=imported["command"]))
        print("imported rescore for %s: rows=%d raw=%.6f calculator=%.6f replay=%s" % (
            job_id, total, evidence["raw_accuracy"], evidence["calculator_accuracy"], imported["replay"]))
        return 0

    def execute(self):
        self.out_root.mkdir(parents=True, exist_ok=True)
        lock = (self.out_root / "queue.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another queue instance already holds %s" % lock.name)
        self.install_handlers()
        self.build_plan()
        self.apply_filters()
        self.prepare()
        problems, notes, devices = self.preflight(write=True)
        for note in notes:
            print("gpu  " + note)
        if problems:
            for problem in problems:
                print("PREFLIGHT: " + problem)
            raise SystemExit(1)
        present, message = self.worker_present()
        if not present:
            raise SystemExit("worker import failed: %s" % message)
        self.recover()
        self.warn_hidden()
        active = {}
        while True:
            self.sweep(active)
            if self.stop:
                self.shutdown(active)
                raise SystemExit(130)
            self.assign(active)
            if not active and not self.pending():
                break
            time.sleep(float(self.config["queue"]["poll_seconds"]))
        return self.unresolved(self.summarize())


def load_config(path):
    with open(path, encoding="utf8") as handle:
        return yaml.safe_load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ChartQA V4 resumable GPU queue")
    parser.add_argument("--root", help="project root (default: queue.yaml root)")
    parser.add_argument("--config", default="configs/experiments/v4/queue.yaml")
    parser.add_argument("--execute", action="store_true", help="really launch jobs")
    parser.add_argument("--prepare", action="store_true", help="create dirs and the shared smoke subset")
    parser.add_argument("--status", action="store_true", help="print job states only")
    parser.add_argument("--report", action="store_true", help="rebuild experiments/v4/report")
    parser.add_argument("--retry-failed", action="store_true", help="retry failed jobs once more")
    parser.add_argument("--stage", action="append", dest="stages",
                        choices=list(TRAIN_STAGES), help="repeatable")
    parser.add_argument("--exp", action="append", dest="groups", help="E2..E7, repeatable")
    parser.add_argument("--jobs", action="append", help="exact job ids, repeatable")
    parser.add_argument("--max-parallel", type=int)
    parser.add_argument("--import-rescore", dest="import_rescore", metavar="JOB",
                        help="import a verified scoring replay for one failed eval job (CPU only)")
    parser.add_argument("--from", dest="replay_dir", metavar="DIR", help="replay output directory for --import-rescore")
    options = parser.parse_args(argv)
    config_path = Path(options.config)
    if not config_path.is_absolute():
        base = Path(options.root).resolve() if options.root else Path.cwd()
        config_path = base / config_path
    config = load_config(config_path)
    root = Path(options.root or config["root"])
    experiments = load_config(root / "configs/experiments/v4/experiments.yaml")
    queue = Queue(root, config, experiments, options)
    if options.import_rescore:
        return queue.import_rescore(options.import_rescore, options.replay_dir)
    if options.status:
        return queue.status()
    if options.report:
        queue.build_plan()
        queue.apply_filters()
        queue.summarize()
        return 0
    if options.prepare and not options.execute:
        queue.build_plan()
        queue.apply_filters()
        queue.prepare()
        return 0
    if not options.execute:
        return queue.dry_run()
    return queue.execute()


if __name__ == "__main__":
    sys.exit(main())