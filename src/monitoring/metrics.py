from collections import defaultdict
from time import time


_metrics = defaultdict(int)


def increment(name: str) -> None:
    _metrics[name] += 1


def record_latency(start_time: float) -> float:
    latency = round(time() - start_time, 4)
    _metrics["last_latency_seconds"] = latency
    return latency


def get_metrics() -> dict:
    return dict(_metrics)