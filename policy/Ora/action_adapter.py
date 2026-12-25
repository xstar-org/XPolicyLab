"""ARX X5 env-relative world, scalar-first quaternions <-> Ora measured-anchor EEF20."""

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("left", "right")
CAMERAS = {
    "base_0_rgb": "cam_head",
    "left_wrist_0_rgb": "cam_left_wrist",
    "right_wrist_0_rgb": "cam_right_wrist",
}


# Align base midpoints and table normals (dual_x5.yml and yam_mink_minimal.xml).
# Dojo forward is +Y, YAM forward is +X. The X5 link6 grasp point
# is 145 mm along its +X axis. YAM grasp_site approaches along +Z.
WORLD = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SHIFT = np.array([0.2525, 0.0, 0.75]) - WORLD @ np.array([0.0, -0.45, 0.765])
TCP = np.array([0.145, 0.0, 0.0])
# Align closing axes and put the wrist camera above the tool.
TOOL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-7:
        raise ValueError("invalid rotation")
    return v / n


def matrix(v):
    a, b = v[:3], v[3:]
    x = unit(a)
    y = unit(b - x * (x @ b))
    return np.stack((x, y, np.cross(x, y)), axis=1)


def columns(r):
    return r[:, :2].T.reshape(6)


def encode(state):
    out = []
    for arm in ARMS:
        pose = np.asarray(state[arm + "_ee_pose"], float).reshape(7)
        grip = float(np.asarray(state[arm + "_ee_joint_state"]).reshape(1)[0])
        if not -1e-5 <= grip <= 1.00001 or not np.isfinite(pose).all():
            raise ValueError("invalid observation")
        r = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        grasp = WORLD @ (pose[:3] + r @ TCP) + SHIFT
        out.extend([*grasp, *columns(WORLD @ r @ TOOL), 1 - np.clip(grip, 0, 1)])
    return np.asarray(out, np.float32)


def targets(anchor, future):
    """Encode absolute future EEF20 states as five Ora training targets."""
    rows = []
    for state in np.asarray(future).reshape(5, 2, 10):
        step = []
        for a, b in zip(np.asarray(anchor).reshape(2, 10), state):
            step.extend(
                [*(b[:3] - a[:3]), *columns(matrix(b[3:9]) @ matrix(a[3:9]).T), b[9]]
            )
        rows.append(step)
    return np.asarray(rows, np.float32)


def decode(anchor, actions):
    """Actions are denormalized. Every step uses the same measured pose."""
    actions = np.asarray(actions)
    if actions.shape != (5, 20) or not np.isfinite(actions).all():
        raise ValueError("invalid action chunk")
    result = []
    for row in actions.reshape(5, 2, 10):
        cmd = {}
        for arm, a, d in zip(ARMS, np.asarray(anchor).reshape(2, 10), row):
            r = matrix(d[3:9]) @ matrix(a[3:9])
            link = WORLD.T @ r @ TOOL.T
            xyz = WORLD.T @ (a[:3] + d[:3] - SHIFT) - link @ TCP
            quat = np.roll(Rotation.from_matrix(link).as_quat(), 1)
            cmd[arm + "_ee_pose"] = np.r_[xyz, quat].astype(np.float32)
            cmd[arm + "_ee_joint_state"] = np.array(
                [1 - np.clip(d[9], 0, 1)], np.float32
            )
        result.append(cmd)
    return result
