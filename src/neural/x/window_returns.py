import numpy as np


def window_returns(camps, turns, mover_leads, window, final0):
    camps = np.asarray(camps, dtype=np.int64)
    turns = np.asarray(turns, dtype=np.int64)
    mover_leads = np.asarray(mover_leads, dtype=np.float64)
    signs = np.where(camps == 0, 1.0, -1.0)
    absolute = signs * mover_leads
    boundaries = 2 * turns + camps
    target = np.searchsorted(boundaries, 2 * (turns + window) + camps)
    future = np.full(len(turns), final0, dtype=np.float64)
    present = target < len(turns)
    future[present] = absolute[target[present]]
    return signs * (future - absolute) / 40.0
