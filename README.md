# safety-ssam-conflict-diagrams

Surrogate safety analysis in Python: from vehicle trajectories to **TTC, PET, conflict type,
hot spots and a ranked list of treatments**, following the logic of FHWA's Surrogate Safety
Assessment Model (SSAM, FHWA-HRT-08-051). This is an independent implementation, not FHWA software.

> **About the data.** Every figure and number on this page comes from a **seeded synthetic
> intersection** written in NGSIM column format. It demonstrates the method. It describes no
> real location and must not be used for a safety decision.

![Intersection conflict diagram](assets/fig1_conflict_hotspot_diagram.png)

## Why surrogate safety

Crash-based screening needs years of crash history and reacts after people are hurt.
Near-misses happen far more often and can be measured from video tracking, drone footage,
connected-vehicle traces or microsimulation, including for designs not yet built.

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python -m ssam.cli          # builds the benchmark, analyses it, writes assets/ and outputs/
pytest
```

Python 3.10+. Figures use Times New Roman where installed and fall back to a serif font otherwise.

## Method

| Step | Rule |
|---|---|
| **TTC** | Both vehicles are oriented rectangles held at constant velocity. A swept separating-axis test gives the exact time of first overlap. |
| **PET** | Footprints are rasterised (0.6 m cells). PET is the shortest time between one vehicle leaving a cell and the other entering it, near the projected impact point. |
| **Conflict** | TTC ≤ 1.5 s **and** PET ≤ 5 s (SSAM default thresholds). A same-lane rear-end event whose PET is never observed (the follower stops short) is kept. |
| **Type** | Lane information first (lane change, same lane), then heading difference: < 30° rear-end, > 85° crossing, otherwise lane-change. |
| **Overlaps** | Encounters with overlapping footprints (TTC = 0) are excluded and counted. |
| **Severity score** | 1 per conflict, +1 if TTC < 1.0 s, +1 more if TTC < 0.5 s. |
| **Hot spots** | 5 m square bins, plus named zones (each leg's stop-bar area and upstream, four box quadrants). |

Other outputs per encounter: maximum speed and a Delta-V estimate that assumes equal vehicle masses.

## Benchmark results (synthetic, seed 7, 30 simulated minutes)

| Metric | Value |
|---|---|
| Vehicles / trajectory rows | 1,636 / 693,830 |
| Encounters with TTC ≤ 4 s | 3,042 |
| Conflicts | 145 (115 rear-end, 15 lane-change, 15 crossing) |
| Conflicts with TTC < 1.0 s | 27 |
| Median TTC / median observed PET | 1.27 s / 1.70 s |
| Overlapping encounters excluded | 23 |

![TTC vs PET](assets/fig2_ttc_pet_distribution.png)

TTC says how soon a collision *would* have happened had nobody reacted. PET says how closely two
road users *actually* missed each other in time. The lower-left region is where both are small.

## Countermeasure prioritisation

![Ranked locations and treatment estimate](assets/fig3_countermeasure_impact.png)

Each zone gets one candidate treatment from its dominant conflict type. Over all zones the rules
remove about 26 of 145 conflicts, about 21 of them using factors read from FHWA material.

| Treatment | Factor used | Status |
|---|---|---|
| Retroreflective signal backplates | 15% | FHWA Proven Safety Countermeasures: total crashes |
| Yellow change interval retiming | 11% | FHWA PSC: 8-14% total crashes, midpoint |
| Speed management (mobile enforcement) | 20% | FHWA PSC: *up to* 20% fatal and injury crashes, urban principal arterials |
| Protected-only left-turn phasing | 56% | **Unverified.** CMF 0.44 taken from a search summary of the CMF Clearinghouse |
| Advance lane-use signs and solid lane lines | 15% | **Unverified.** Planning placeholder |

Source for the first three:
[FHWA Proven Safety Countermeasures](https://highways.dot.gov/safety/proven-safety-countermeasures).

**Read these as screening estimates.** They are crash reduction factors applied to conflicts,
and no published equivalence supports that step. The zone rules are simple and do not check
whether a treatment already exists. Confirm with a CMF Clearinghouse review, an engineering
study and, ideally, before/after simulation. Edit `COUNTERMEASURES` and `recommend()` in
[`src/ssam/hotspots.py`](src/ssam/hotspots.py) to use your agency's values.

## Using real data

### NGSIM trajectories (US DOT / FHWA)

Dataset: [NGSIM Vehicle Trajectories and Supporting Data](https://data.transportation.gov/d/8ect-6jqj)
(licence CC BY-SA 3.0; not redistributed here). Export a CSV and run:

```bash
python -m ssam.cli --input ngsim.csv --location lankershim \
    --smooth 5 --center 9 403 --radius 80 --out outputs_lank --assets assets_lank
```

| Column | Use | Required |
|---|---|---|
| `Vehicle_ID`, `Global_Time` (ms) or `Frame_ID` (10 Hz) | tracks | yes |
| `Local_X`, `Local_Y` (ft, front-centre) | position | yes |
| `v_Length`, `v_Width` (ft), `v_Vel` (ft/s) | footprint and speed | yes |
| `Lane_ID` | rear-end / lane-change rules | recommended |
| `Movement` (1 through, 2 left, 3 right) | left-turn treatment rule | optional |
| `location` | filtering multi-site files | with `--location` |

Column names are case-insensitive. `--center` is the intersection centre in `Local_X Local_Y`
feet and `--radius` (metres) clips a corridor to one intersection. Zone names assume +y is north.
For external data the diagram draws observed vehicle positions, not the synthetic road layout.

The loader was checked against a three-minute Lankershim Boulevard extract. It ran without
changes, but 78 overlapping encounters were excluded, against 79 conflicts retained. Raw NGSIM
positions are noisy, so clean or smooth them and validate against video before interpreting results.

### Other FHWA / state DOT trajectory files

Rename columns to the table above and convert to feet. 10 Hz is assumed when only `Frame_ID` exists.

### Pre-computed conflict records (SSAM export, video analytics)

```bash
python -m ssam.cli --conflicts conflicts.csv
```

Needs `ttc`, `pet` (s), `x`, `y` (metres from the intersection centre) and either
`conflict_type` (`rear-end`, `lane-change`, `crossing`) or `angle` (degrees).

## Municipal applications

- **Network screening** where crash counts are too sparse to rank locations.
- **Signal timing review:** locate crossing conflicts around permissive lefts and clearance intervals.
- **Traffic calming:** find approaches where rear-end conflicts build up before the queue.
- **Before/after studies:** compare conflicts weeks after a change instead of waiting years.

## Limitations

- Constant-velocity TTC can misjudge turning vehicles; the PET requirement removes some, not all, false positives.
- The benchmark simulator is deliberately simple and is **not calibrated**. Its conflict rates and type mix are not predictions.
- One seed is reported. Use `--seed` to check variability before comparing alternatives.
- Passenger-vehicle conflicts only: no pedestrians or cyclists.

## Layout

```
src/ssam/   io, surrogate (TTC/PET), classify, hotspots, figures, benchmark, cli
tests/      geometry, classification, loaders, end-to-end near-misses, reproducibility
assets/     the three figures (300 DPI)
outputs/    conflicts, hot-spot grid, ranking and summary from the benchmark run
```

MIT licence.
