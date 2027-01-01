import math


class Policy:
    def __init__(self, threshold, minimum_ms):
        if not 0 < threshold <= 1 or not 1 <= minimum_ms <= 10000:
            raise ValueError("Threshold must be in (0,1], minimum duration 1–10000 ms")
        self.threshold = threshold
        self.required = math.ceil(minimum_ms / 32)
        self.count = 0

    def update(self, probability):
        self.count = self.count + 1 if probability >= self.threshold else 0
        return self.count >= self.required
