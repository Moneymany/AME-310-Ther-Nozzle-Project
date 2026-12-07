"""
scoring.py
----------
Scoring helpers. Every score is computed from an engineering error or ratio
(target error, efficiency, specific impulse, stability margin, ...). There are no
arbitrary game points: each criterion states the physical quantity it is based on.
"""


def linear_score(error, full_tol, zero_tol):
    """
    Fraction of a criterion's points earned for a relative error:
    1.0 when |error| <= full_tol, falling linearly to 0.0 at |error| >= zero_tol.
    """
    e = abs(error)
    if e <= full_tol:
        return 1.0
    if e >= zero_tol:
        return 0.0
    return 1.0 - (e - full_tol) / (zero_tol - full_tol)


def grade(score):
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 60:
        return "Acceptable"
    return "Needs work"


def criterion(name, basis, value, target, frac, points):
    """One row of a score card."""
    return {"Criterion": name, "Engineering basis": basis, "Your value": value, "Target": target,
            "Points": round(frac * points, 1), "Max": points}
