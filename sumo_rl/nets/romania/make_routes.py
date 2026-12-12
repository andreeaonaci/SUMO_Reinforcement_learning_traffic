"""Generate demand for a Romanian test network: randomTrips with departures only in
[0, END) so the last minutes of the 3600 s episode are empty and vehicles can finish,
then drop routes that detour more than MAX_DETOUR x the straight-line distance (they
loop through the centre because side streets were removed; real drivers would not).

    python sumo_rl/nets/romania/make_routes.py <city> <period> [END=3000] [MAX_DETOUR=2.0] [SUFFIX]

SUFFIX (e.g. "_heavy") writes <city><SUFFIX>.rou.xml instead of <city>.rou.xml.
"""
import math, os, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
SUMO_HOME = os.environ.get("SUMO_HOME", "/usr/share/sumo")
sys.path.insert(0, os.path.join(SUMO_HOME, "tools")); import sumolib

city, period = sys.argv[1], sys.argv[2]
end = float(sys.argv[3]) if len(sys.argv) > 3 else 3000.0
max_detour = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
suffix = sys.argv[5] if len(sys.argv) > 5 else ""
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), city)
netf, rouf = os.path.join(d, f"{city}.net.xml"), os.path.join(d, f"{city}{suffix}.rou.xml")
with tempfile.TemporaryDirectory() as t:
    raw = os.path.join(t, "raw.rou.xml")
    subprocess.run([sys.executable, os.path.join(SUMO_HOME, "tools", "randomTrips.py"), "-n", netf,
                    "-r", raw, "-o", os.path.join(t, "trips.xml"), "-b", "0", "-e", str(end),
                    "-p", period, "--fringe-factor", "10", "--min-distance", "300", "--seed", "42",
                    "--validate", "--prefix", f"{city}_"], check=True, capture_output=True)
    net = sumolib.net.readNet(netf)
    tree = ET.parse(raw); root = tree.getroot(); kept = dropped = 0
    for v in list(root.findall("vehicle")):
        edges = [net.getEdge(e) for e in v.find("route").get("edges").split()]
        (x1, y1), (x2, y2) = edges[0].getFromNode().getCoord(), edges[-1].getToNode().getCoord()
        straight = max(math.hypot(x2 - x1, y2 - y1), 1.0)
        if sum(e.getLength() for e in edges) / straight > max_detour:
            root.remove(v); dropped += 1
        else:
            kept += 1
    tree.write(rouf)
print(f"{city}: period {period}, departures 0-{end:.0f}s, kept {kept}, dropped {dropped} "
      f"(detour > {max_detour}x) -> {rouf}")
