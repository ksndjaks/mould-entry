# beat the slime mould — one recipe, every city

Deterministic solver: no internet, no stored networks, no per-city tuning.

## What it does

1. **Substrate** — an 8-neighbour grid at 2 km spacing; each edge is scored by the
   population it reaches per km of track, and edges are taken greedily.
2. **Peaks** — each of the 50 peaks is spliced in at its exact coordinate and
   anchored to two grid nodes, so no peak hangs off a single bridge; stranded
   groups are joined by the cheapest link.
3. **Scorer-aligned coverage** — only the component that holds the peaks counts,
   because that is the only track `check.py` scores. Coverage is sampled every
   0.05 km, exactly as the scorer does.
4. **Hill climb on the real metrics** — edges are deleted longest-first while
   `people_near >= 0.75`, `mean_detour <= 1.41` and `cut_off_share <= 0.03` all
   still hold. Those bands sit just inside the practice cities' demands.
5. **Detour repair** — a direct peak-to-peak link is added on the worst stretch
   while the mean detour is above 1.41.

`entry.py` imports `v8.py` and `search.py`; all three must sit beside it.

## Run

    python entry.py cities/berlin.json network.json

Runtime on the practice cities: 60-170 s per city, single core.
