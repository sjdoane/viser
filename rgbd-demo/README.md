# Can an RGB-D camera still see the marker?

A blue cloth falls over a green marker on a box. At 155 ms you can still see about half the marker. Ten milliseconds later it's hidden. The bottom row shows what you can reconstruct from a single view, including the gaps where the camera couldn't see.

![Three stages of the cloth falling, with corresponding color, depth and point clouds seen from the side](cloth.png)

## Try it

This directory is a separate demo on the fork. The Viser change itself adds no dependencies. For a quick example without MuJoCo, run [the point cloud example](../examples/03_interaction/09_rgbd.py).

To reproduce the figure, start at the root of this branch with Python 3.12, Node 24 and uv. The script opens a local server and uses Chromium's software renderer.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e . -r rgbd-demo/requirements.txt
(cd src/viser/client && npm ci && npm run build)
python -m playwright install chromium
cd rgbd-demo
python capture.py
python figure.py
```

## What the numbers mean

[The script](capture.py) steps MuJoCo's 25 × 25 cloth grid and updates the vertices of a Viser mesh. At 16 times it asks for color and depth in one call. To check visibility, it compares each measured depth with the known depth of the marker at that pixel. A match within 0.5 mm means the marker is visible. The green channel gives a separate check.

For the reference, Embree traces rays through pixel centers against the same triangles and two boxes. The ground participates in the simulation but is absent from both renderers. The comparison omits a one-pixel band on each side of object boundaries. This removed 50,952 pixels across 16 frames. The percentages in the figure use the entire marker footprint.

In [this run](results.json) at 640 × 480, both visibility checks agreed with the reference on all 21,972 evaluated marker pixels. Across 542,051 evaluated surface pixels, the median absolute depth error was 0.008 mm and the 99th percentile was 0.278 mm.

There were 23 errors over 5 mm. The largest was 139 mm at a fold where two layers of the same cloth met in the image. Small differences in rasterization and ray intersections can put a pixel on opposite sides of a depth jump. These numbers describe this simulated scene and renderer. Browser and driver results can vary.

OpenAI Codex wrote and ran this demonstration.
