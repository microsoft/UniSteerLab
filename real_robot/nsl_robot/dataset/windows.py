"""Decision-window indices. Padding repeats boundaries; masks preserve validity."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from nsl_robot.dataset.ownership import control_spans


def _window(indices, size, num_steps, decision_stride):
    indices = sliding_window_view(indices, size, 0)
    mask = (indices < num_steps) & (indices >= 0)
    indices = np.clip(indices, 0, num_steps - 1)
    if decision_stride > 1:
        return indices[::decision_stride], mask[::decision_stride]
    return indices, mask


def action_window_indices(
    num_steps, *, action_future_size, min_valid_state, min_valid_action, decision_stride
):
    indices = np.arange(min_valid_state - 1, num_steps + action_future_size - min_valid_action)
    return _window(indices, action_future_size, num_steps, decision_stride)


def build_window_indices(
    num_steps,
    *,
    state_hist_size,
    action_future_size,
    min_valid_state,
    min_valid_action,
    decision_stride,
):
    state, state_mask = _window(
        np.arange(min_valid_state - state_hist_size, num_steps - min_valid_action + 1),
        state_hist_size,
        num_steps,
        decision_stride,
    )
    action, action_mask = action_window_indices(
        num_steps,
        action_future_size=action_future_size,
        min_valid_state=min_valid_state,
        min_valid_action=min_valid_action,
        decision_stride=decision_stride,
    )
    assert state.shape[0] == action.shape[0]
    return dict(
        state_indices=state, state_mask=state_mask, action_indices=action, action_mask=action_mask
    )


def demonstration_windows(num_steps, ownership, *, min_valid_action, **kwargs):
    """Keep history, targets and boundary padding inside one demonstration."""
    if ownership is None:
        return build_window_indices(num_steps, min_valid_action=min_valid_action, **kwargs)

    windows = []
    for human, start, end in control_spans(ownership):
        if not human:
            continue
        length = end - start
        segment = build_window_indices(
            length, min_valid_action=min(length, min_valid_action), **kwargs
        )
        for key in ("state_indices", "action_indices"):
            segment[key] += start
        windows.append(segment)
    if not windows:
        raise ValueError("No human-controlled actions for supervised training")
    return {k: np.concatenate([segment[k] for segment in windows]) for k in windows[0]}
