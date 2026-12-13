
def calculate_priority(
    detections,
    traffic="Medium",
    severity="Medium"
):

    score = 0

    # Damage type contribution
    damage_weights = {
        "pothole": 40,
        "crack": 20,
        "manhole": 15
    }

    for item in detections:
        damage = item["class"].lower()
        score += damage_weights.get(damage, 10)

    # Traffic contribution
    traffic_weights = {
        "Low": 5,
        "Medium": 15,
        "High": 25
    }

    score += traffic_weights.get(traffic, 15)

    # Severity contribution
    severity_weights = {
        "Low": 5,
        "Medium": 15,
        "High": 25
    }

    score += severity_weights.get(severity, 15)

    if score >= 60:
        priority = "High"
    elif score >= 30:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "score": score,
        "priority": priority
    }