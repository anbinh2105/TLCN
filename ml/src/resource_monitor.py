"""Resource observations only; resource limits/retry decisions stay in trainer.

Stdlib-only and import-time inert. Optional dependencies let the trainer keep
its legacy Path/JSON/stdout patch points without an import back to the trainer.
"""
import builtins
import json
from pathlib import Path as _Path


def gate_memory_observation(*, limit_bytes=2147483648, path_factory=None):
    Path = _Path if path_factory is None else path_factory
    events = {key: int(value) for key, value in
              (line.split() for line in Path("/sys/fs/cgroup/memory.events").read_text().splitlines())}
    return dict(peak_bytes=int(Path("/sys/fs/cgroup/memory.peak").read_text()), limit_bytes=limit_bytes,
                source="cgroup_v2_including_JVM_and_cache", events=events)


def memory_checkpoint(stage, spark=None, *, path_factory=None, serializer=None, printer=None):
    """Best-effort small /proc/cgroup reads; never a model/control-flow input."""
    Path = _Path if path_factory is None else path_factory
    _json = (lambda value: json.dumps(value, sort_keys=True, allow_nan=False)) if serializer is None else serializer
    print = builtins.print if printer is None else printer
    def read(path):
        try:
            return Path(path).read_text()
        except (OSError, ValueError):
            return None
    def rss(path):
        contents = read(path)
        if contents is not None:
            for line in contents.splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        return None
    try:
        observation = dict(stage=stage, python_rss_bytes=rss("/proc/self/status"), jvm_rss_bytes=None)
        for name in ("current", "peak", "max"):
            value = read("/sys/fs/cgroup/memory." + name)
            key = "limit_bytes" if name == "max" else name + "_bytes"
            observation[key] = int(value.strip()) if value and value.strip().isdigit() else None
        events = read("/sys/fs/cgroup/memory.events")
        observation["events"] = {key: int(value) for key, value in
                                 (line.split() for line in events.splitlines())} if events else None
        if spark is not None:
            gateway = spark.sparkContext._gateway
            process = getattr(gateway, "proc", None)
            pid = getattr(process, "pid", None)
            if type(pid) is int and pid > 0:
                observation["jvm_pid"] = pid
                observation["jvm_rss_bytes"] = rss(f"/proc/{pid}/status")
        print("MEMORY_CHECKPOINT " + _json(observation), flush=True)
        return observation
    except Exception:
        # Missing cgroup files/JVM handles/stdout must not mask a source/model error.
        return {"stage": stage, "diagnostic_status": "unavailable"}
