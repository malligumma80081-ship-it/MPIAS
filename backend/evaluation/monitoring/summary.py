import json
from collections import defaultdict
from pathlib import Path

LOG_FILE = Path("logs/mpiass_metrics.jsonl")


def get_monitoring_summary():

    if not LOG_FILE.exists():
        return {
            "total_runs": 0,
            "success_count": 0,
            "failure_count": 0,
            "success_rate": 0.0,
            "average_latency_seconds": 0.0,
            "components": {}
        }

    records = []

    with LOG_FILE.open("r", encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    component_stats = defaultdict(
        lambda: {
            "total": 0,
            "success": 0,
            "failure": 0,
            "latencies": []
        }
    )

    for record in records:
        component = record["component"]
        stats = component_stats[component]

        stats["total"] += 1

        if record["status"] == "success":
            stats["success"] += 1
        else:
            stats["failure"] += 1

        stats["latencies"].append(
            record["latency_seconds"]
        )

    total = len(records)
    success = sum(
        record["status"] == "success"
        for record in records
    )

    components = {}

    for name, stats in component_stats.items():
        components[name] = {
            "total": stats["total"],
            "success": stats["success"],
            "failure": stats["failure"],
            "average_latency_seconds": (
                sum(stats["latencies"]) / len(stats["latencies"])
                if stats["latencies"] else 0.0
            )
        }

    return {
        "total_runs": total,
        "success_count": success,
        "failure_count": total - success,
        "success_rate": success / total if total else 0.0,
        "average_latency_seconds": (
            sum(r["latency_seconds"] for r in records) / total
            if total else 0.0
        ),
        "components": components
    }