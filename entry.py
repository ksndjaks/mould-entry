"""entry.py — one recipe, every city.

Build a dense 8-neighbour grid chosen by marginal population per km, splice the
50 peaks in with two anchors each, then hill-climb against the real metrics:
delete edges longest-first while the network keeps

    people_near >= 0.75, mean_detour <= 1.41, cut_off_share <= 0.03,

which sit just inside the bands the practice cities demand (worst coverage 0.734,
tightest detour 1.422, tightest cut 0.035).

Only the component holding the peaks is kept, because that is the only track the
scorer counts.  Deterministic, no internet, no stored networks.

python entry.py city.json network.json
"""
import json
import sys

import v8
import search


def design(people, peaks):
    net, _ = v8.design(people, peaks, target=0.95, cut_goal=0.02, alpha=0.06)
    net, _ = search.search(people, peaks, net, cov=0.75, det=1.41, cut=0.03)
    return net


def main():
    city = json.load(open(sys.argv[1]))
    json.dump(design(city["people"], city["peaks"]), open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
