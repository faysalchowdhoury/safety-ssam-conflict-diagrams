Where does an intersection almost crash?

Crash records answer that years late. Near-misses can answer it much sooner.

I built an open-source Python engine that turns vehicle trajectories into a conflict diagram:

🔵 rear-end  🔺 lane-change  ✖️ crossing

For each encounter it computes time-to-collision (TTC) and post-encroachment time (PET), classifies the conflict, finds the hot spots and ranks locations with candidate treatments.

The diagram comes from a synthetic test intersection, not a real street:
• 145 conflicts in 30 simulated minutes
• 115 rear-end, most of them on the approaches
• 15 crossing conflicts, mostly inside the intersection box
• 27 with TTC under 1 second

It reads NGSIM-format CSVs, so real trajectory data can go straight in (clean it first).

The treatment estimates are screening values borrowed from crash reduction factors, not forecasts.

Traffic and safety engineers: which surrogate threshold do you trust most in practice?

Code: https://github.com/faysalchowdhoury/safety-ssam-conflict-diagrams

#TrafficEngineering #RoadSafety #VisionZero #TransportationEngineering #Python #OpenSource

---
Attach: assets/fig1_conflict_hotspot_diagram.png
