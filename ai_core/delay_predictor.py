
import math

def predict_delay(
    assignee_workload_percent: float,
    historical_delay_rate: float = 0.0
) -> str:
    """
    Predicts delivery delay risk using workload and historical behavior.
    Backward-compatible and future-proof.
    """

    try:
        if assignee_workload_percent is None:
            assignee_workload_percent = 0.0
        if historical_delay_rate is None:
            historical_delay_rate = 0.0

        # Simple logistic-style risk estimation
        score = (assignee_workload_percent * 0.08) + (historical_delay_rate * 2)

        if score >= 6:
            return "High"
        elif score >= 3:
            return "Medium"
        return "Low"

    except Exception:
        return "Medium"
