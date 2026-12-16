class Vector:
    """Only new, uncommitted directions are scaled by the selection algorithm."""
    def __init__(self, data):
        self.data = data

    def scaled(self, alpha):
        return Vector(self.data.mul_(alpha))


class SelectorMap:
    def __init__(self, theta):
        self.theta = theta

    def apply(self, v):
        return self.theta(v.data)


