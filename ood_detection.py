# ood_detection.py

class OODDetector:
    """
    Flags an image as OOD (Out Of Distribution) when confidence is low.
    This prevents invalid images such as humans, houses, random objects, etc.
    """

    def __init__(self, threshold: float = 0.70):
        # STRICT threshold — anything below 70% = reject
        self.THRESHOLD = threshold

    def check(self, part_conf: float, status_conf: float):
        """
        Returns:
            (True, reason)  → If out-of-distribution
            (False, "OK")   → If valid
        """

        if part_conf < self.THRESHOLD:
            return True, f"Low part confidence ({part_conf:.2f})"

        if status_conf < self.THRESHOLD:
            return True, f"Low status confidence ({status_conf:.2f})"

        return False, "OK"
