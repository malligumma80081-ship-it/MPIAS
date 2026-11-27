def evaluate_agent_run(
    expected_agents: list[str],
    selected_agents: list[str],
    successful_calls: int,
    total_calls: int,
    latency_seconds: float
) -> dict:

    expected = set(expected_agents)
    selected = set(selected_agents)

    correct = len(expected & selected)

    selection_precision = (
        correct / len(selected) if selected else 0.0
    )

    selection_recall = (
        correct / len(expected) if expected else 0.0
    )

    execution_success_rate = (
        successful_calls / total_calls
        if total_calls > 0 else 0.0
    )

    return {
        "expected_agents": sorted(expected),
        "selected_agents": sorted(selected),
        "selection_precision": selection_precision,
        "selection_recall": selection_recall,
        "execution_success_rate": execution_success_rate,
        "failure_rate": 1.0 - execution_success_rate,
        "latency_seconds": float(latency_seconds)
    }