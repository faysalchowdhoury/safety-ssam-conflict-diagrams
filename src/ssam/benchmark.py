"""Seeded SYNTHETIC benchmark: a four-leg signalised intersection in NGSIM format.

Not field data. Vehicles follow lane paths with an IDM car-following law, a
two-phase signal, permissive left turns and mid-block lane changes; conflicts
emerge from imperfect behaviour (slow reactions, short accepted gaps,
red-light running, sudden braking). Units follow NGSIM: feet, 10 Hz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DT = 0.1
LANE = 12.0  # ft
STOP = 56.0  # ft, stop bar distance from centre
START = 560.0  # ft, entry distance from centre
EXIT = 300.0
CYCLE, GREEN, YELLOW, ALLRED = 60.0, 25.0, 3.5, 1.5
# unit vector of travel for each approach, NGSIM Direction codes 1=EB 2=NB 3=WB 4=SB
HEADING = {"NB": (0, 1), "SB": (0, -1), "EB": (1, 0), "WB": (-1, 0)}
DIRCODE = {"EB": 1, "NB": 2, "WB": 3, "SB": 4}
MOVE = {"T": 1, "L": 2, "R": 3}


def _right(h):
    return np.array([h[1], -h[0]], float)


def make_path(approach: str, lane: int, movement: str):
    """Polyline (ft) and cumulative length; returns also the arc length of the stop bar."""
    h = np.array(HEADING[approach], float)
    offset = (lane - 0.5) * LANE
    start = -h * START + _right(h) * offset
    enter = -h * STOP + _right(h) * offset
    if movement == "T":
        out_h, out_off = h, offset
    elif movement == "L":
        out_h, out_off = -_right(h), 1.5 * LANE
    else:
        out_h, out_off = _right(h), 2.5 * LANE
    leave = out_h * STOP + _right(out_h) * out_off
    if movement == "T":
        curve = np.array([enter, leave])
    else:  # quadratic Bezier through the corner of the two lane lines
        corner = enter + h * np.dot(leave - enter, h)
        s = np.linspace(0, 1, 24)[:, None]
        curve = (1 - s) ** 2 * enter + 2 * s * (1 - s) * corner + s**2 * leave
    pts = np.vstack([start, curve, out_h * EXIT + _right(out_h) * out_off])
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return pts, cum, START - STOP, cum[-2], (approach if movement == "T" else None), out_h, out_off


def signal(approach: str, t: float) -> tuple[str, float]:
    """(state, seconds since state began)."""
    phase = (t + (0 if approach in ("NB", "SB") else CYCLE / 2)) % CYCLE
    if phase < GREEN:
        return "G", phase
    if phase < GREEN + YELLOW:
        return "Y", phase - GREEN
    return "R", phase - GREEN - YELLOW


def idm(v, v0, gap, dv, T, amax=9.0, b=10.0, s0=7.0):
    sstar = s0 + max(0.0, v * T + v * dv / (2 * np.sqrt(amax * b)))
    return amax * (1 - (v / v0) ** 4 - (sstar / max(gap, 0.5)) ** 2)


def simulate(seed: int = 7, duration: float = 1800.0, flow: float = 440.0) -> pd.DataFrame:
    """Return NGSIM-format rows. `flow` = vehicles/hour per lane."""
    rng = np.random.default_rng(seed)
    OPP = {"NB": "SB", "SB": "NB", "EB": "WB", "WB": "EB"}
    active: list[dict] = []
    rows: list[tuple] = []
    next_id = 1
    for step in range(int(duration / DT)):
        t = step * DT
        for ap in HEADING:
            for lane in (1, 2, 3):
                rate = flow * (0.25 if lane == 1 else 1.0) / 3600 * DT
                if rng.random() >= rate:
                    continue
                if any(c["ap"] == ap and c["lane"] == lane and c["s"] < 60 for c in active):
                    continue
                mv = "L" if lane == 1 else ("R" if lane == 3 and rng.random() < 0.25 else "T")
                v0 = rng.normal(52, 6)
                truck = rng.random() < 0.06
                lc_at = rng.uniform(120, 420) if lane > 1 and rng.random() < 0.22 else None
                active.append(dict(
                    id=next_id, ap=ap, lane=lane, mv=mv, path=make_path(ap, lane, mv),
                    s=0.0, v=v0 * 0.85, v0=v0, a=0.0, hist=[],
                    length=rng.uniform(28, 38) if truck else rng.uniform(14, 18),
                    width=8.0 if truck else rng.uniform(5.8, 6.6),
                    T=max(0.6, rng.normal(1.3, 0.35)),
                    react=rng.uniform(0.8, 1.7) if rng.random() < 0.18 else 0.2,
                    gap=rng.uniform(3.2, 4.2) if rng.random() < 0.2 else rng.normal(6.0, 0.5),
                    runner=rng.random() < 0.05, lc_at=lc_at, lc_t=None, off=0.0,
                    brake_until=-1.0, committed=False,
                    pos=(*make_path(ap, lane, mv)[0][0], *HEADING[ap])))
                next_id += 1

        # leaders can only share the approach lane or the exit lane
        by_lane, by_exit = {}, {}
        for o in active:
            by_lane.setdefault((o["ap"], o["lane"]), []).append(o)
            by_exit.setdefault((tuple(o["path"][5]), o["path"][6]), []).append(o)
        for c in active:
            stop_s = c["path"][2]
            front = c["s"]
            # leader: same approach lane before the box, same exit lane after it
            lead_gap, lead_v = 1e9, c["v"]
            key_out = (tuple(c["path"][5]), c["path"][6])
            near = by_lane.get((c["ap"], c["lane"]), []) if c["s"] < stop_s else by_exit.get(key_out, [])
            for o in near:
                if o is c:
                    continue
                if c["s"] < stop_s and o["s"] > c["s"]:
                    d = o["s"] - o["length"] - front
                elif c["s"] >= stop_s and o["s"] >= o["path"][2]:
                    rem_c, rem_o = c["path"][1][-1] - c["s"], o["path"][1][-1] - o["s"]
                    if rem_o >= rem_c:
                        continue
                    d = rem_c - rem_o - o["length"]
                else:
                    continue
                if d < lead_gap:
                    past = o["hist"][-int(c["react"] / DT)] if len(o["hist"]) >= int(c["react"] / DT) else (d, o["v"])
                    lead_gap, lead_v = d, past[1]
            gap_seen = lead_gap + (c["v"] - lead_v) * min(c["react"], 1.0) * 0.5
            a = idm(c["v"], c["v0"], gap_seen, c["v"] - lead_v, c["T"]) if lead_gap < 1e8 else idm(
                c["v"], c["v0"], 1e6, 0, c["T"])

            # signal and left-turn yielding at the stop bar
            dist = stop_s - front
            if dist > -1.0 and not c["committed"]:
                state, since = signal(c["ap"], t)
                must_stop = False
                if state == "R":
                    must_stop = not (c["runner"] and since < ALLRED + 1.0)
                elif state == "Y":
                    must_stop = dist > c["v"] * 2.0
                # a left-turner waiting at the bar clears on yellow / all-red
                if c["mv"] == "L" and dist < 12 and c["v"] < 8 and (state == "Y" or (state == "R" and since < ALLRED)):
                    must_stop = False
                if not must_stop and c["mv"] == "L" and dist < 40:
                    for o in active:
                        if o["ap"] == OPP[c["ap"]] and o["mv"] != "L" and o["s"] < o["path"][2] + 110:
                            d_o = o["path"][2] + 40 - o["s"]
                            stopped_at_red = o["v"] < 3 and signal(o["ap"], t)[0] != "G"
                            # arrival time, allowing for vehicles still accelerating
                            eta = min(d_o / max(o["v"], 0.1), np.sqrt(max(d_o, 0) / 3.0))
                            if d_o > -15 and not stopped_at_red and eta < c["gap"]:
                                must_stop = True
                                break
                if must_stop:
                    a = min(a, idm(c["v"], c["v0"], dist + 6.0, c["v"], c["T"]))
                elif dist < 8:
                    c["committed"] = True
            # evasive braking for a crossing vehicle already in this driver's path
            if -5 < c["s"] - stop_s + 40 and c["s"] < stop_s + 2 * STOP:
                px, py, dx, dy = c["pos"]
                for o in active:
                    if o is c or o["ap"] == c["ap"]:
                        continue
                    rx, ry = o["pos"][0] - px, o["pos"][1] - py
                    ahead, side = rx * dx + ry * dy, abs(rx * dy - ry * dx)
                    if 0 < ahead < 15 + c["v"] * 1.6 and side < 10 and abs(o["pos"][0]) < STOP and abs(o["pos"][1]) < STOP:
                        # if each sees the other ahead, the earlier arrival proceeds
                        mutual = -rx * o["pos"][2] - ry * o["pos"][3] > 0
                        if mutual and c["id"] < o["id"]:
                            continue
                        c["seen"] = c.get("seen", 0.0) + DT
                        if c["seen"] >= c["react"]:
                            a = min(a, -c["v"] ** 2 / (2 * max(ahead - 12, 2.0)))
                        break
                else:
                    c["seen"] = 0.0
            if c["mv"] != "T" and -40 < dist < 90 and c["v"] > 22:
                a = min(a, -6.0)

            # occasional abrupt braking (driveway friction, phone, pedestrian)
            if t > c["brake_until"] and c["s"] < stop_s - 60 and c["v"] > 25 and rng.random() < 0.0004:
                c["brake_until"] = t + rng.uniform(1.0, 2.0)
            if t <= c["brake_until"]:
                a = min(a, -15.0)

            # lane change between lanes 2 and 3, accepting short gaps
            if c["lc_at"] is not None and c["s"] >= c["lc_at"] and c["lc_t"] is None and c["s"] < stop_s - 60:
                target = 5 - c["lane"]
                clear = all(
                    not (o["ap"] == c["ap"] and o["lane"] == target
                         and -(o["length"] + 4) < c["s"] - o["s"] < c["length"] + 4)
                    for o in active)
                if clear:
                    shift = (c["lane"] - target) * LANE  # start offset relative to new lane
                    c["lane"], c["off"], c["lc_t"], c["lc_shift"] = target, shift, t, shift
                    if c["mv"] == "R" and target != 3:
                        c["mv"] = "T"
                    c["path"] = make_path(c["ap"], target, c["mv"])
            c["a"] = max(-26.0, min(9.0, a))

        for c in active:
            c["v"] = max(0.0, c["v"] + c["a"] * DT)
            c["s"] += c["v"] * DT
            c["hist"].append((0.0, c["v"]))
            if len(c["hist"]) > 20:
                c["hist"].pop(0)
            pts, cum = c["path"][0], c["path"][1]
            x = np.interp(c["s"], cum, pts[:, 0])
            y = np.interp(c["s"], cum, pts[:, 1])
            if c["lc_t"] is not None:
                p = min(1.0, (t - c["lc_t"]) / 2.8)
                off = c["lc_shift"] * (1 - p * p * (3 - 2 * p))
                r = _right(HEADING[c["ap"]])
                x, y = x + r[0] * off, y + r[1] * off
            px, py = c["pos"][:2]
            step_len = np.hypot(x - px, y - py)
            heading = ((x - px) / step_len, (y - py) / step_len) if step_len > 0.05 else c["pos"][2:]
            c["pos"] = (x, y, *heading)
            inbox = abs(x) < STOP and abs(y) < STOP
            rows.append((c["id"], step + 1, 1_700_000_000_000 + step * 100, round(x, 3), round(y, 3),
                         round(c["length"], 1), round(c["width"], 1), round(c["v"], 2), round(c["a"], 2),
                         0 if inbox else c["lane"], DIRCODE[c["ap"]], MOVE[c["mv"]]))
        active = [c for c in active if c["s"] < c["path"][1][-1]]

    return pd.DataFrame(rows, columns=[
        "Vehicle_ID", "Frame_ID", "Global_Time", "Local_X", "Local_Y", "v_Length", "v_Width",
        "v_Vel", "v_Acc", "Lane_ID", "Direction", "Movement"])
