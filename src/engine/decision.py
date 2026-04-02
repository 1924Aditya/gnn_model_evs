def make_decision(score):
    """
    Convert fraud score into business decision
    """

    if score > 0.6:
        return "BLOCK", "High fraud probability"

    elif score > 0.35:
        return "MONITOR", "Suspicious transaction"

    else:
        return "ALLOW", "Normal transaction"