# Calibrating cheap magnetic tactile skins in 5 presses

**A 3D-printed magnetic skin, a 3D-printer-turned-indentation-robot, and a physics simulator of manufacturing defects. A new hand-made copy of the skin is calibrated with five presses.**

<p align="center">
  <img src="docs/demo.gif" width="300" alt="Live demo: pressing the skin, the model's guess moves on screen">
  &nbsp;&nbsp;
  <img src="docs/rig.gif" width="300" alt="The indentation rig pressing a skin (8x speed)">
</p>

📄 **Paper:** [`paper.pdf`](paper.pdf) (LaTeX source in [`report/`](report/)) &nbsp;·&nbsp; 🎥 **Video:** *link coming* &nbsp;·&nbsp; 📦 **Dataset:** *link coming*

---

## What this is

Magnetic tactile skins sense touch by measuring how small magnets in a soft layer move when it is pressed.
They are cheap and robust, but **every hand-built copy is slightly different**. The magnets sit at different
heights and angles, have different strengths and sometimes opposite polarity, and the printed rubber varies in
stiffness. A model trained on one copy is off by about 1.6 mm on the next.

This project takes the position that it is cheaper to *calibrate* each copy than to *fabricate* it precisely:

1. **Skins:** 3D-printed TPU skins with five hand-placed 2×1 mm N52 magnets, read by a five-magnetometer
   (MLX90393) board.
2. **Rig:** a desktop 3D printer (Ender-3 V3 SE) converted into an indentation robot with a load cell. It has
   recorded about **27,000 labelled presses** across 20+ skins and 12 indenter-sheet designs.
3. **Probe skins:** copies with a single magnet. They show that a full skin behaves as the sum of its magnets
   (superposition). With dipole-model fitting they also measure how each magnet sinks and tilts under a press.
4. **Simulator:** turns those measurements into unlimited synthetic "virtual copies" with randomized
   manufacturing defects.
5. **Calibration model:** an attention-based meta-learning model that adapts to a new physical copy from its
   resting magnetic field and a few labelled presses.

<p align="center"><img src="docs/simulator.png" width="320" alt="Simulator: virtual copies with random defects">
&nbsp;&nbsp;<img src="docs/results.png" width="320" alt="Accuracy compared with ReSkin"></p>

## Results

| | Location error (RMS) | Within 1 mm | Force error |
|---|---|---|---|
| 5 physical copies never used in training, 5 calibration presses | **0.58 mm** | **93%** | 14 g |
| Same, two models averaged | 0.55 mm | | |
| Locked hold-out copy (recycled magnets), scored once at the end | 0.69 mm | 92% | |
| Same real data **without** the simulator | about 1 mm | | |

* With **zero** calibration presses, 93% of presses land within ReSkin's ±1 mm box metric, against 84% published
  for ReSkin on new skins with no adaptation. The test setups differ; see the paper for details.
* Two of the test copies run on a second sensor board from a different manufacturer.
* The whole setup cost under $500. One skin copy costs under $1 in material (an estimate; the board is extra).

## Repository layout

| Folder | Contents |
|---|---|
| `ml/` | Simulator (`skin_sim.py`, `style_sim.py`), calibration model (`style_all.py`), training jobs (`overnight.py`, `release.py`), evaluation (`report2.py`) and many experiments |
| `ml/out/night/`, `ml/out/bench/` | Trained model weights (`.pt`). `headlong_*` is the best model; `abl_*` are the ablations |
| `demo/` | Live browser demo: `live_skin.py` (server) and `live_skin.html` |
| `host/` | Data collection: drives the printer rig and logs the sensor board and load cell |
| `firmware/` | Arduino sketches for the KB2040 (5× MLX90393 stream, HX711 load cell, scanners) |
| `cad/` | CadQuery scripts for the skins, probe skins, indenter sheets, rig parts and sensor board |
| `sim/` | Magnet-field sweeps and sanity checks |
| `ElectronicSkinPCBattempt1/` | KiCad files for a first sensor-board attempt |
| `report/` | Paper source (`main.tex`), figures and figure scripts |
| `notes/` | Skin registry (`skins.json`) and resting-field reads |
| `data/collect/` | One example run (skin I75c), so the demo works out of the box. Full dataset: see above |

## Quick start

```bash
pip install -r requirements.txt

# Replay a recorded run through the demo (no hardware needed)
python demo/live_skin.py --replay I75c

# Live, with a KB2040 + 5x MLX90393 board running firmware/skin_force_stream
python demo/live_skin.py --skin I75c
```

Then open the printed `http://localhost:...` address in a browser.
The demo only connects to the sensor board (USB VID `0x239A`) and refuses the printer's serial port.

**Hardware warning:** the scripts in `host/` move a 3D printer. Read them before running them, keep a hand
on the power switch, and adapt the coordinates to your own machine. Never home Z with a skin or sheet on the bed.

## Reproducing the results

1. Download the dataset into `data/collect/`.
2. Train: `python ml/overnight.py` / `python ml/release.py train` (the model settings are in `ml/style_all.py`).
3. Evaluate and make tables: `python ml/report2.py`, then `python report/fill_tables.py`.
4. Figures: `python report/make_figures.py` and `python report/make_figures2.py`.


## Citation

```bibtex
@misc{magskin2026,
  title  = {Calibrate, Don't Fabricate: Few-Shot Calibration of Cheap Hand-Built Magnetic Tactile Skins with a Physics Simulator of Manufacturing Variation},
  author = {Haskell, Kirk},
  year   = {2026},
  howpublished = {\url{https://github.com/KirkEHaskell/magnetic-skin-calibration}}
}
```

## License

* **Code:** MIT ([`LICENSE`](LICENSE)).
* **Data, CAD, model weights, paper and figures:** CC BY 4.0 ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).

## Acknowledgements

The sensor board follows the open-source [ReSkin](https://reskin.dev) design (Bhirangi et al., 2021).
This work also builds on ideas from AnySkin and related magnetic-skin work, cited in the paper.
This is an independent self-directed project by Kirk Haskell (Tufts University), Oct to Dec 2026.
