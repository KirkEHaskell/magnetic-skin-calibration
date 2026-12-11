"""Center probe skins with the magnet at a different depth (Dec 5 2026).

Same as probe5_C (skin I's structure, only the center cup has a pocket), but the magnet top sits
MAG_DEPTH below the contact surface instead of 0.8 mm. Purpose: measure how a magnet's response
changes with its depth (+-0.4 mm around 0.8; pocket edges on 0.2 mm layer lines), so the synthetic-skin generator can vary magnet depth (hand-placed magnets
sit at different heights; this is probably the biggest real copy-to-copy defect).

  probe5_C_d04: magnet top 0.4 mm below the surface (pause after the 1.6 mm layer)
  probe5_C_d12: magnet top 1.2 mm below the surface (pause after the 2.4 mm layer)

Print upside down (STL pre-flipped) with I's settings; same pole up as I. The puck (cup) height
follows the magnet, as it would in a real skin printed with a different MAG_DEPTH.
Run:  python cad/probe_depth_variants.py  -> cad/out/probe_skins/probe5_C_d04/_d12 .stl/.step/pngs
"""
from pathlib import Path

import probe_skins as ps
import soft_skins as ss

if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "probe_skins"
    out.mkdir(parents=True, exist_ok=True)
    for tag, depth in (("probe5_C_d04", 0.4), ("probe5_C_d12", 1.2)):
        ss.MAG_DEPTH = depth
        ps.build(tag, ps.SITES5, out, pocket_sites=["C"])
