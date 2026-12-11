"""Which MLX90393 address sits at which position on a sensor board? (Dec 6 2026, for the PCBWay ReSkin
boards: 0x0C + 0x10-0x13, positions unknown.) Opens ONLY the KB2040 (never the printer); no motion.

Needs firmware/skin_force_stream (Dec 6 version or newer) on the KB2040 and the board WITHOUT a skin.
Positions are the rig's usual ones, seen from above with the board's connector toward you:
            far
     lft    ctr    rgt
            near   (connector side)
You hold one magnet (a loose 2x1 mm or any small magnet) about 5 mm above each chip when asked;
the address whose field changes most is that position. Prints the POSITIONS line for the firmware.

  python host/board_map.py
"""
import sys, time
from pathlib import Path
import numpy as np
import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_fast import find_port, KB2040_VID  # noqa: E402  (defines only)

ORDER = ["ctr", "rgt", "lft", "far", "near"]
QUARTER = {"ctr": 1, "rgt": 1, "lft": 0, "far": 3, "near": 2}   # clone rotations (ReSkin layout)


def read(ser, secs):
    """mean |B| per chip label over secs; labels are whatever the firmware prints (ctr or 10 ...)."""
    acc, t0 = {}, time.time()
    while time.time() - t0 < secs:
        line = ser.readline().decode(errors="replace").strip()
        if not line or line.startswith("#"):
            if line:
                print("  " + line)
            continue
        v = {}
        for part in line.split(","):
            k, _, x = part.partition(":")
            try:
                v[k] = float(x)
            except ValueError:
                pass
        chips = sorted({k[2:] for k in v if k[:2] in ("X_", "Y_", "Z_")})
        for c in chips:
            if all(f"{a}_{c}" in v for a in "XYZ"):
                acc.setdefault(c, []).append([v[f"{a}_{c}"] for a in "XYZ"])
    return {c: np.mean(b, 0) for c, b in acc.items()}


def main():
    port = find_port(KB2040_VID, "KB2040")
    ser = serial.Serial(port, 115200, timeout=0.5)
    print(f"KB2040 on {port}. Startup info (replug the USB first if you swapped boards):")
    ser.dtr = True
    time.sleep(1.0)
    input("No magnet anywhere near the board. Press Enter to take the baseline (3 s)... ")
    base = read(ser, 3.0)
    if len(base) < 5:
        print(f"only {len(base)} chips streaming: {sorted(base)}")
    print("baseline chips: " + ", ".join(sorted(base)))
    found = {}
    import msvcrt
    for pos in ORDER:
        print(f"\n{pos.upper()}: touch the magnet to the board right on the {pos} chip (the small black "
              f"square). The line below updates live; when ONE chip is clearly biggest (marked <<), "
              f"press Enter.")
        while msvcrt.kbhit():
            msvcrt.getwch()
        while True:
            r = read(ser, 0.4)
            d = {c: float(np.linalg.norm(r[c] - base[c])) for c in r if c in base}
            rank = sorted(d, key=d.get, reverse=True)
            ratio = d[rank[0]] / max(d[rank[1]], 1e-6) if len(rank) > 1 else 99
            mark = "  << clear" if ratio > 3 and d[rank[0]] > 2 else ""
            print("\r  " + " | ".join(f"{c} {d[c]:5.2f}" for c in sorted(d)) + f"   top {rank[0]}{mark}      ",
                  end="", flush=True)
            if msvcrt.kbhit() and msvcrt.getwch() in "\r\n":
                break
        print(f"\n  -> {pos} = {rank[0]}" + ("" if mark else f"   (NOT clear: {ratio:.1f}x the next one)"))
        found[pos] = rank[0]
    if len(set(found.values())) < 5:
        print("\nTwo positions picked the same chip: run again with the magnet closer to each chip.")
    print("\nResult (position -> chip):")
    for pos in ORDER:
        print(f"  {pos:5s} {found[pos]}")
    ent = []
    for pos in ORDER:
        c = found[pos]
        if c in ORDER:
            continue                      # already mapped in the firmware
        ent.append(f'{{0x{c}, "{pos}", {QUARTER[pos]}}}')
    if ent:
        print("\nFirmware POSITIONS entries to add (rotations assumed = clone; checked later with a skin):")
        print("  , " + ", ".join(ent))
    ser.close()


if __name__ == "__main__":
    main()
