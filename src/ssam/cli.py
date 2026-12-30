"""Run the whole pipeline: python -m ssam.cli [--input file.csv]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import simulate
from .classify import TYPES
from .figures import fig_countermeasures, fig_hotspots, fig_ttc_pet
from .hotspots import grid_bins, prioritise
from .io import load_conflicts, load_ngsim
from .surrogate import Thresholds, detect_conflicts


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", help="NGSIM-format trajectory CSV (default: synthetic benchmark)")
    ap.add_argument("--conflicts", help="pre-computed conflict records CSV instead of trajectories")
    ap.add_argument("--location", help="NGSIM location filter, e.g. lankershim")
    ap.add_argument("--smooth", type=int, default=0, help="position smoothing window in frames")
    ap.add_argument("--center", nargs=2, type=float, metavar=("X_FT", "Y_FT"), default=(0.0, 0.0),
                    help="intersection centre in Local_X/Local_Y feet")
    ap.add_argument("--radius", type=float, help="keep only positions within this distance (m) of --center")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--duration", type=float, default=1800.0)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--assets", default="assets")
    args = ap.parse_args(argv)
    out, assets = Path(args.out), Path(args.assets)
    out.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    synthetic = not (args.input or args.conflicts)
    label = (f"Synthetic NGSIM-format benchmark (seed {args.seed}) - not field data"
             if synthetic else f"Source: {Path(args.input or args.conflicts).name}")
    summary: dict = {"data": label}

    background = None
    if args.conflicts:
        background = np.empty((0, 2))
        events = load_conflicts(args.conflicts)
        events["is_conflict"] = (events["ttc"] <= 1.5) & (events["pet"] <= 5.0)
    else:
        if synthetic:
            path = Path("data") / "synthetic_intersection_ngsim.csv"
            path.parent.mkdir(exist_ok=True)
            simulate(args.seed, args.duration).to_csv(path, index=False)
        else:
            path = args.input
        traj = load_ngsim(path, location=args.location, smooth=args.smooth)
        traj["x"] -= args.center[0] * 0.3048
        traj["y"] -= args.center[1] * 0.3048
        if args.radius:
            traj = traj[np.hypot(traj["x"], traj["y"]) <= args.radius].reset_index(drop=True)
        if not synthetic:
            background = traj[["x", "y"]].to_numpy()
        events = detect_conflicts(traj, Thresholds())
        summary.update(vehicles=traj.attrs.get("n_tracks", int(traj["track"].nunique())),
                       rows=len(traj),
                       overlap_encounters_excluded=events.attrs["n_overlap_excluded"])

    conflicts = events[events["is_conflict"]].reset_index(drop=True)
    events.to_csv(out / "encounters.csv", index=False)
    conflicts.to_csv(out / "conflicts.csv", index=False)
    summary.update(encounters=len(events), conflicts=len(conflicts),
                   by_type={t: int((conflicts["conflict_type"] == t).sum()) for t in TYPES},
                   ttc_below_1s=int((conflicts["ttc"] < 1.0).sum()),
                   median_ttc=round(float(conflicts["ttc"].median()), 2) if len(conflicts) else None,
                   median_pet=round(float(conflicts["pet"].median()), 2) if len(conflicts) else None)

    if len(conflicts):
        ranking = prioritise(conflicts)
        ranking.to_csv(out / "countermeasure_ranking.csv", index=False)
        grid_bins(conflicts).to_csv(out / "hotspot_grid.csv", index=False)
        fig_hotspots(conflicts, assets / "fig1_conflict_hotspot_diagram.png", label, background)
        fig_ttc_pet(events, assets / "fig2_ttc_pet_distribution.png", label)
        fig_countermeasures(ranking, assets / "fig3_countermeasure_impact.png", label)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
