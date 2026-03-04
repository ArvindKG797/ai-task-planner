
def calculate_final_score(skill_score: float, workload_percent: float) -> float:
    '''
    Weighted deterministic scoring.
    '''
    return round(
        (skill_score * 0.65) +
        ((1 - workload_percent / 100) * 0.35),
        3
    )
