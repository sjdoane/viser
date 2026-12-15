"""Check a Viser RGB-D camera against independent ray intersections."""

import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import viser
import viser.transforms as tf
from playwright.sync_api import sync_playwright
from scipy.ndimage import maximum_filter, minimum_filter
from trimesh.ray.ray_pyembree import RayMeshIntersector

# Lengths in meters. The marker is a decal with a 1 mm thickness for rendering.
HEIGHT, WIDTH = 480, 640
FOV = np.deg2rad(50)
EYE = np.array([0.10, -0.50, 0.17])
MARK = np.array([0.0, -0.0605, 0.085])
TIMES_MS = (0, 70, 115, 130, 140, 145, 150, 155, 160, 165, 170, 180, 200, 260, 320, 410)

MODEL = """<mujoco>
  <option timestep=".001" solver="CG" tolerance="1e-7" integrator="discrete"/>
  <worldbody>
    <geom type="plane" size=".6 .6 .01" solref=".003 1"/>
    <geom type="box" size=".06 .06 .06" pos="0 0 .06" solref=".003 1" solimp=".97 .999 .0001"/>
    <flexcomp name="cloth" type="grid" dim="2" count="25 25 1"
              spacing=".015 .015 .015" radius=".004" mass=".08" pos="0 -.012 .23">
      <contact selfcollide="auto" solref=".003 1" solimp=".97 .999 .0001"/>
      <elasticity young="82000" poisson=".3" thickness=".001" damping=".005" elastic2d="both"/>
    </flexcomp>
  </worldbody>
</mujoco>"""


def camera():
    forward = MARK - EYE
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right, np.cross(forward, right), forward])
    f = HEIGHT / (2 * np.tan(FOV / 2))
    v, u = np.mgrid[:HEIGHT, :WIDTH]
    rays = np.stack(
        [(u + 0.5 - WIDTH / 2) / f, (v + 0.5 - HEIGHT / 2) / f, np.ones_like(u)], -1
    )
    return rotation, rays @ rotation.T


def first_surface(mesh, rays, forward):
    """Cast pixel-center rays with Embree and project each hit onto the camera axis."""
    origin = np.broadcast_to(EYE, (HEIGHT * WIDTH, 3))
    _, indices, xyz = RayMeshIntersector(mesh).intersects_id(
        origin,
        rays.reshape(-1, 3),
        multiple_hits=False,
        return_locations=True,
    )
    z = np.full(HEIGHT * WIDTH, np.inf)
    z[indices] = (xyz - EYE) @ forward
    return z.reshape(HEIGHT, WIDTH)


def run(client):
    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    faces = model.flex_elem.reshape(-1, 3)
    rotation, rays = camera()
    forward = rotation[:, 2]

    def box(name, size, position, color):
        client.scene.add_box(
            name, dimensions=size, position=position, material="unlit", color=color
        )
        obj = trimesh.creation.box(size).apply_translation(position)
        return first_surface(obj, rays, forward)

    block = box("/block", (0.12, 0.12, 0.12), (0, 0, 0.06), (231, 148, 70))
    marker = box("/marker", (0.04, 0.001, 0.03), MARK, (10, 240, 93))
    footprint = marker < block
    frames, errors, results = [], [], []
    cloth = None
    previous = 0
    for t in TIMES_MS:
        if t > previous:
            mujoco.mj_step(model, data, nstep=t - previous)
        previous = t
        mujoco.mj_forward(model, data)
        vertices = data.flexvert_xpos.astype(np.float32)
        if cloth is None:
            cloth = client.scene.add_mesh_simple(
                "/cloth",
                vertices,
                faces,
                side="double",
                color=(20, 100, 245),
                flat_shading=True,
                cast_shadow=False,
            )
        else:
            cloth.vertices = vertices

        rgba, depth = client.get_render(
            height=HEIGHT,
            width=WIDTH,
            wxyz=tf.SO3.from_matrix(rotation).wxyz,
            position=EYE,
            fov=FOV,
            transport_format="png",
            include_depth=True,
            timeout=30,
        )
        assert depth.shape == (HEIGHT, WIDTH) and depth.dtype == np.float32
        assert np.isfinite(depth).all() and (depth >= 0).all()
        frames.append((rgba, depth))

        # Trace the same triangles that Viser receives. MuJoCo's collision
        # padding is deliberately absent from the camera geometry.
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        surfaces = np.stack([block, marker, first_surface(mesh, rays, forward)])
        expected = surfaces.min(axis=0)
        label = np.where(np.isfinite(expected), surfaces.argmin(axis=0), -1)
        # One pixel on both sides of object boundaries. A fold can hide a
        # different part of the same cloth, so internal depth jumps remain.
        edge = maximum_filter(label, size=3) != minimum_filter(label, size=3)
        valid = (expected < 1.0) & ~edge
        error = abs(depth[valid] - expected[valid]) * 1000
        errors.append(error)

        # Visibility by depth alone. Green is a second, independent check.
        target = footprint & ~edge
        visible = label == 1
        by_depth = (depth > 0) & (abs(depth - marker) < 0.0005)
        by_color = rgba[:, :, 1] > np.maximum(rgba[:, :, 0], rgba[:, :, 2])
        results.append(
            dict(
                time_ms=t,
                marker_visible=float(by_depth[footprint].mean()),
                marker_pixels=int(target.sum()),
                depth_mismatches=int((by_depth != visible)[target].sum()),
                color_mismatches=int((by_color != visible)[target].sum()),
                excluded_edges=int(edge.sum()),
                background_nonzero=int(((depth != 0) & (label == -1) & ~edge).sum()),
                surface_pixels=int(valid.sum()),
                p99_mm=float(np.percentile(error, 99)),
                max_mm=float(error.max()),
            )
        )
    return frames, results, np.concatenate(errors)


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=swiftshader"])
        server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
        try:
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{server.get_port()}/")
            page.wait_for_function("() => window.__viserMutable?.scene != null")
            for _ in range(200):
                if server.get_clients():
                    break
                page.wait_for_timeout(50)
            (client,) = server.get_clients().values()
            frames, results, errors = run(client)
        finally:
            browser.close()
            server.stop()

    def total(key):
        return sum(row[key] for row in results)

    summary = dict(
        mujoco=mujoco.__version__,
        chromium=browser.version,
        frames=len(frames),
        size=[WIDTH, HEIGHT],
        surface_pixels=len(errors),
        excluded_edges=total("excluded_edges"),
        marker_pixels=total("marker_pixels"),
        depth_mismatches=total("depth_mismatches"),
        color_mismatches=total("color_mismatches"),
        background_nonzero=total("background_nonzero"),
        p50_mm=float(np.median(errors)),
        p99_mm=float(np.percentile(errors, 99)),
        max_mm=float(errors.max()),
        over_5mm=int((errors > 5).sum()),
    )
    print(json.dumps(summary, indent=2))
    Path("results.json").write_text(
        json.dumps(dict(summary=summary, frames=results), indent=2) + "\n"
    )
    rgba, depth = map(np.stack, zip(*frames))
    np.savez_compressed("frames.npz", rgba=rgba, depth=depth)
    assert summary["p99_mm"] < 0.5
    assert (
        max(summary["depth_mismatches"], summary["color_mismatches"])
        < 0.01 * summary["marker_pixels"]
    )
    assert results[0]["marker_visible"] > 0.99 and results[-1]["marker_visible"] < 0.01


if __name__ == "__main__":
    main()
