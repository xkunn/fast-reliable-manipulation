"""ACT-style ensembling of overlapping relative-pose predictions for LIBERO."""
import numpy as np


class PoseChunkEnsemble:
    def __init__(self):
        self.pending = []

    def update(self, chunk, execute):
        """Combine predictions for the same control tick, then advance by execute."""
        if not 0 < execute <= len(chunk) or chunk.ndim != 2 or chunk.shape[1] != 7:
            raise ValueError("Expected a LIBERO action chunk [H, 7] and 0 < execute <= H")
        self.pending.append(chunk)
        actions = chunk[:execute].copy()
        for tick in range(execute):
            poses = [plan[tick, :6] for plan in self.pending if tick < len(plan)]
            # The ACT reference gives slightly more weight to older predictions.
            weights = np.exp(-0.01 * np.arange(len(poses)))
            actions[tick, :6] = np.average(poses, axis=0, weights=weights)
        # The gripper is a discrete command. Keep the newest chunk's decision.
        self.pending = [plan[execute:] for plan in self.pending if len(plan) > execute]
        return actions
