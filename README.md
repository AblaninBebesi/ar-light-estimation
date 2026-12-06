# AR Light Estimation: panorama measurement and LightNet

A virtual object in AR looks fake when it is not lit like the real room. Its shadow falls the wrong way and its colour does not match. ARCore, ARKit and Unity AR Foundation estimate only one main light plus ambient light. This project tries to find **all** the light sources in a room, with their 3D position, type (lamp, window, sky), colour temperature and strength. It then uses them to light virtual armchairs in a WebXR app running on a Samsung Galaxy Tab A8.

It is a student project for two courses, and the light is estimated in two ways:

| | Method 1: measurement (computer vision) | Method 2: LightNet (neural network) |
|---|---|---|
| Input | 2–3 min capture, ~300 frames with ARCore poses | one 192×120 camera frame and the camera tilt |
| How | SIFT, RANSAC, bundle adjustment, HDR merging, spherical harmonics | MobileNetV3-Large CNN |
| Output | every source: position or direction, type, colour temperature, strength; 9 SH ambient; HDR reflection map | one main light (direction, strength) and 9 SH ambient (RGB) |
| Time | ~60 s processing on a laptop | 7–13 ms per frame on GPU, 2–3 updates per second in AR |

Method 1 also produces the training labels and the ground truth used to evaluate Method 2.

## Method 1: from a panorama to `lights.json`

The user turns in place with the tablet. WebXR (ARCore) records each frame's camera pose and intrinsics. The Python pipeline in `cv/pipeline` then:

1. **Refines frame orientations** (`refine.py`). ARCore resets and drift rotate whole parts of the capture by up to ~28°. Orientations are recovered from the images instead: SIFT features (Lowe 2004), ratio test, pure-rotation RANSAC on 2 matches, Kabsch, then robust bundle adjustment over rotations (Brown & Lowe 2007). Ray misalignment drops from 1.21° to 0.21°.
2. **Merges an HDR panorama** (`radiometry.py`). Exposure times are unknown, so the auto-exposure itself is used as a bracket, as in Debevec & Malik 1997. Per-frame RGB gains are solved by least squares with IRLS on overlaps, and pixels are merged with a hat weight. Pixels clipped in every frame get a lower bound.
3. **Detects light sources** (`detect.py`). Seeds above +3.5 EV over the median, regions above +2.5 EV, and the lamp core is the largest clipped blob near the peak. Any number of sources is found without a model.
4. **Locates them in 3D** (`locate.py`). A ray is intersected with the ceiling plane, or triangulated when a lamp is seen from several positions. Windows and sky stay direction-only.
5. **Computes parameters** (`params.py`). Colour temperature uses McCamy's formula, window irradiance is measured at the capture point, and lamp intensity comes from ARCore calibration with a clipped-core lower bound. The remaining light is inpainted and projected onto 9 spherical harmonics (Ramamoorthi & Hanrahan 2001), and everything is written to `lights.json`.
6. **Renders in AR** (`web/src/ar/viewer.js`). Lamps become three.js `PointLight`, windows `DirectionalLight`, the ambient is a `LightProbe` and reflections use PMREM. Exposure follows the live camera, and the heading is re-registered against the panorama.

On a synthetic HDR room, lamp directions are found within 0.15° and windows within 0.7°. In real rooms the AR markers sit on the real bulbs and windows.

## Method 2: LightNet

`nn/lightnet` trains a MobileNetV3-Large network (ImageNet weights) that maps one frame plus pitch/roll to 33 numbers: the main light direction and strength, and the ambient light as 9 SH × RGB. The training data is 14,496 simulated tablet frames cut from 302 Poly Haven indoor HDRIs. The camera simulation covers auto-exposure, a soft highlight shoulder, noise and JPEG. The split is by panorama, so test rooms are never seen during training.

| | Direction error (median) | Cube irradiance / shape error |
|---|---|---|
| Constant baseline, 30 test rooms | 73° | 1.58 EV |
| LightNet, 30 test rooms | 56° (29° when the source is in frame) | 1.11 EV |
| LightNet, 637 real tablet frames | 61° | 0.94 EV |
| ARCore, same real frames | 54° | 0.98 EV |

The main limitation is a light source outside the frame. The source is visible in only 8% of the test frames.

## Repository layout

```
cv/pipeline/        Method 1 (Python): refine, panorama, radiometry, detect, locate, params, run
cv/notebooks/       step-by-step notebooks for each stage
nn/lightnet/        Method 2: dataset generation, model, training, evaluation, inference server
nn/runs/mnv3_soft/  final LightNet weights (best.pt) and metrics
web/                Vite + three.js app: device check, capture, AR viewer, PC preview
docs/figures/, nn/figures/  figures used in the report
PLAN.md, nn/PLAN.md work logs with every decision and measurement (in Russian)
```

Code comments and the work logs are in Russian.

Not included: the capture sessions (`data/`, photos of a private home) and the HDRI dataset (`nn/data/`, 3.7 GB, downloadable with the script below).

## Running

Requirements: Node.js, Python 3.12 with `numpy`, `opencv-python` and `matplotlib` (`cv/requirements.txt`), and for the network also `torch` and `torchvision` with CUDA. You also need an Android device with ARCore and Chrome, and `adb`.

**Web app.** WebXR needs a secure context, so the tablet reaches the laptop's dev server as `localhost` over USB:

```
cd web
npm install
npm run dev            # runs `adb reverse tcp:5173 tcp:5173`, then Vite
```

Then open on the tablet:

| Page | Purpose |
|---|---|
| `http://localhost:5173/check.html` | report which WebXR features the device supports |
| `http://localhost:5173/ar.html` | capture → process on the laptop (~60 s) → place armchairs in the same AR session; also the live «neural network» mode |
| `http://localhost:5173/preview.html` | on the PC: armchairs over a captured HDR panorama with the measured light |

`npm run tablet` restores port forwarding after reconnecting the cable. `npm run tablet:wifi` switches adb to Wi-Fi.

**Pipeline by hand** (run from `cv/`; sessions are written to `data/sessions/<id>/` by the dev server):

```
python -m pipeline.run ../data/sessions/<id> --ceiling-height 2.7
python -m pipeline.synth ../data/sessions/synthetic --check     # synthetic test with known answers
```

**LightNet** (run from `nn/`):

```
python scripts/download_polyhaven.py --res 2k          # 302 indoor HDRIs, CC0, ~1.9 GB
python -m lightnet.make_dataset --per-pano 48
python -m lightnet.train --epochs 20                   # settings of the final model: nn/PLAN.md
python -m lightnet.evaluate --run runs/mnv3_soft
```

The dev server starts `python -m lightnet.serve --run runs/mnv3_soft` on the first AR request in network mode.

## Credits and references

- HDRIs and the ArmChair_01 model (by Kirill Sannikov): [Poly Haven](https://polyhaven.com), CC0.
- Rendering: [three.js](https://threejs.org).
- Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV 2004.
- Brown & Lowe, *Automatic Panoramic Image Stitching using Invariant Features*, IJCV 2007.
- Debevec & Malik, *Recovering High Dynamic Range Radiance Maps from Photographs*, SIGGRAPH 1997.
- Debevec, *Rendering Synthetic Objects into Real Scenes*, SIGGRAPH 1998.
- Ramamoorthi & Hanrahan, *An Efficient Representation for Irradiance Environment Maps*, SIGGRAPH 2001.
- Howard et al., *Searching for MobileNetV3*, ICCV 2019.

The software was developed with the AI assistant Claude (Anthropic). The team did the real captures, ran the tablet tests and checked the results.
