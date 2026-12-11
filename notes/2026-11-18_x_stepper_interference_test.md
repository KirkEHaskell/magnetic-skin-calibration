# X stepper motor interference test (2026-11-18)

**Question.** The Ender-3 V3 SE's X stepper motor is mounted on the frame at the left end of the
X gantry. Its rotor is a permanent magnet. Does it disturb the skin's magnetometer readings as the
print head (which carries the skin) moves toward or away from it?

**Answer.** No, not in any way that matters. Moving the skin from 160 mm away to right next to the
motor shifted the readings by at most **0.017 mT**. That is about **4 µm** worth of magnet motion,
a few hundred times smaller than a real press. The shift is nearly identical on all five chips, so a
baseline taken right before each press removes it. Whether the motor is powered or off makes no
measurable difference (0.0014 mT, below the 0.0019 mT noise).

## Setup

| Part | Details |
|---|---|
| Skin | eSkin-v1.0 board (ReSkin 5X clone): 5 × MLX90393 on one I2C bus, addresses 0x0C (center), 0x0D (right), 0x0E (left), 0x0F (far), 0x18 (near). TPU skin from `cad/tpu_skin.py` with one 2 × 1 mm magnet above each chip (the left magnet is inserted upside down, which is why its Bz has the opposite sign; it does not affect this test). |
| Readout | Adafruit KB2040, skin on the STEMMA QT port. Firmware `firmware/reskin5x_stream`: gain 5×, 17-bit resolution, digital filter 3, oversampling 2; readings rotated into the board frame and reported in mT, about 8 samples/s for all 5 chips. |
| Gantry | Ender-3 V3 SE, stock Creality Marlin 1.0.7, driven over USB from the laptop. Print head stripped (extruder, hotend, CR Touch and X limit switch removed; a 100 kΩ resistor stands in for the hotend thermistor). Skin mounted on the head. No indenter sheet on the bed. |
| Host | `host/stepper_field_test.py` (Python, pyserial) reading both USB ports at once. |

[TODO: add how the skin was attached to the head, and a photo.]

## Method

The head was pushed by hand to the far left end of X, against the motor side, with the printer
powered but idle (it believes X is at its minimum after power-on, so all moves were to the right).
The script then:

1. Recorded the skin with the motors unpowered (**start**).
2. Homed Y only (`G28 Y`; the bed moves, the head does not), then recorded again with the motors
   powered (**powered**).
3. Moved the head right, away from the motor, to 2, 5, 10, 15, 20, 30, 40, 60, 80, 120 and 160 mm,
   at 25 mm/s (`G91`, `G1 X..`, `M400` to wait for the move to finish), recording at each stop
   (**out**).
4. Returned to the start and recorded again (**back**).
5. Turned all motors off (`M18`) and recorded again (**motors_off**).

At each stop: wait 1.5 s to settle, then average 3 s of samples (24 to 25 samples per stop, 371
samples total). No Z moves and no X homing were used. Differences are taken against the farthest
position (160 mm), which has the least motor influence.

## Results

Noise: typical standard deviation per channel within one stop is **0.0019 mT**.

Change in field at each stop compared with X + 160 mm, as the magnitude of the 3-axis difference
per chip, in mT:

| Stop | Head X from left end (mm) | ctr | rgt | lft | far | near |
|---|---|---|---|---|---|---|
| start (motors off) | 0 | 0.017 | 0.012 | 0.015 | 0.017 | 0.018 |
| powered | 0 | 0.016 | 0.013 | 0.014 | 0.016 | 0.017 |
| out | 2 | 0.016 | 0.013 | 0.014 | 0.017 | 0.016 |
| out | 5 | 0.015 | 0.013 | 0.013 | 0.016 | 0.017 |
| out | 10 | 0.014 | 0.013 | 0.013 | 0.015 | 0.017 |
| out | 15 | 0.015 | 0.012 | 0.013 | 0.016 | 0.016 |
| out | 20 | 0.014 | 0.012 | 0.012 | 0.014 | 0.016 |
| out | 30 | 0.013 | 0.011 | 0.012 | 0.014 | 0.015 |
| out | 40 | 0.012 | 0.010 | 0.012 | 0.013 | 0.014 |
| out | 60 | 0.010 | 0.008 | 0.009 | 0.011 | 0.011 |
| out | 80 | 0.008 | 0.007 | 0.007 | 0.008 | 0.008 |
| out | 120 | 0.004 | 0.004 | 0.004 | 0.004 | 0.004 |
| out | 160 | 0 (reference) | 0 | 0 | 0 | 0 |
| back | 0 | 0.014 | 0.013 | 0.014 | 0.017 | 0.018 |
| motors_off | 0 | 0.016 | 0.013 | 0.014 | 0.016 | 0.017 |

Checks:

| Comparison | Largest single-channel change |
|---|---|
| Motor current: powered vs off, both at the start position (back vs motors_off) | 0.0014 mT |
| Drift and repeatability: start position before vs after the sweep (powered vs back) | 0.0022 mT |
| Start vs end, both unpowered (start vs motors_off) | 0.0044 mT |

Plot: `data/stepper_test/20261118_204421/delta_vs_x.png` (change in Bx, By, Bz per chip vs head X).

Observations from the plot:

- Most of the change is in **Bx**, along the direction of travel (up to about 0.012 to 0.016 mT
  near the motor). By changes by about 0.004 to 0.005 mT and Bz by under ±0.004 mT.
- **All five chips show the same shift.** The outer four chips are physically rotated 0, 90, 180
  and 270 degrees on the board, and the firmware rotates their readings into a shared board frame.
  Seeing the same Bx shift on every chip after that rotation is an independent check that the frame
  rotation in `reskin5x_stream` is correct.
- The decay with distance is **gradual, roughly linear over 160 mm**, not the steep 1/r³ falloff
  expected from the motor's magnet alone. The steel gantry and rail probably shape the background
  field as well. Not investigated further, since the size is negligible.

## How small is 0.017 mT?

Each chip sees about 6 mT from the magnet above it. Using the on-axis field of a cylindrical
magnet (2 mm diameter, 1 mm thick, center about 4 mm above the sensor, scaled to the measured 6 mT),
moving the magnet 0.1 mm closer changes Bz by about **0.4 mT**, i.e. about 4 mT per mm. So:

- 0.017 mT (worst case, right next to the motor) ≈ **4 µm** of magnet displacement.
- A 0.1 mm press already changes the reading about 25 times more than the motor does; real presses
  of 0.5 to 5 mm are hundreds of times larger or more.

This is an estimate from a simple dipole-style model, not a measurement, but it sets the scale.

## Conclusions

1. The X stepper motor's effect on the skin is **negligible**: at most 0.017 mT, equivalent to
   about 4 µm of magnet motion.
2. It is a **common-mode** shift (the same on all chips), which a per-press baseline removes. The
   rig plan already takes a baseline right before each press.
3. **Motor current does not matter** (powered vs off: 0.0014 mT, below noise). The small effect
   comes from the static field around the motor and frame, so it does not change while the rig
   runs.
4. The setup is **stable**: 0.0022 mT difference at the same position before and after the sweep.
5. In real use the indenters sit near the middle of the bed, 60 mm or more from the motor, where
   the effect is about half or less of the worst case.

## Limitations

- Only the X motor was tested. The Y motor (under the bed) and the Z motor were not; given this
  result they are expected to be similarly small, but that is untested.
- One skin, one run, one Y and Z position, no load on the skin.
- The 4 µm equivalent comes from a model, not a measured press.

## Files

- Script: `host/stepper_field_test.py`
- Skin firmware: `firmware/reskin5x_stream/reskin5x_stream.ino`
- Data: `data/stepper_test/20261118_204421/` (`samples.csv` all samples, `summary.csv` per-stop
  differences, `delta_vs_x.png` plot)
