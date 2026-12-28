# TerraBEV — BEV Terrain Perception

ROS 2 package for building a persistent, co-registered set of physically meaningful bird's-eye-view terrain representations from a ZED stereo `PointCloud2` stream.

## Research Experiments and Dataset

This repository contains the ROS 2 implementation of the
TerraBEV multi-representation terrain-perception pipeline,
along with experimental notebooks exploring point-cloud
geometry, classical BEV processing and learning-based
terrain understanding.

The experimental progression includes:

- Direct point-cloud geometric baselines.
- Classical BEV segmentation.
- RGB, height and multi-BEV U-Net architectures.
- SqUNet-inspired multi-BEV experiments.
- Compact and fusion-based terrain-understanding approaches.

**Dataset:** [TerraBEV Dataset — Kaggle](https://www.kaggle.com/datasets/srivatsansed24b032/terrabev-dataset)

**Research notebooks:** See [Research Experiments](docs/research_experiments.md).

**Evaluation methodology:** See [Evaluation Protocol](docs/evaluation_protocol.md).

---

The package is intentionally structured for the research pipeline:

```text
ZED PointCloud2
      |
      v
persistent metric BEV accumulation
      |
      +--> /bev_height
      +--> /bev_density
      +--> /bev_height_std
      +--> /bev_confidence
      |
      +--> shared derivative engine
      |      +--> /bev_slope
      |      +--> /bev_normals
      |      +--> /bev_curvature
      |
      +--> /bev_roughness
      |
      +--> /bev_residual_height
```

Only final useful representations are published/saved. Internal derivatives, fitted planes, masks, contours, etc. are not saved as dataset channels.

---

## What changed from the earlier BEV nodes

### Correctness

- A point cloud is transformed into the persistent `target_frame` **exactly once**.
- The latest-TF workaround is retained as a parameter (`use_latest_tf: true`) for the current simulator setup.
- Shutdown checks `rclpy.ok()` before calling `rclpy.shutdown()`.
- Physical float maps are published directly; no per-frame min-max normalization is used.

### Performance

- `np.add.at` was replaced by `np.bincount` for per-cell count, `sum(z)`, and `sum(z^2)` accumulation.
- Incoming point clouds are still accumulated at full input rate; the complete BEV maps are regenerated at a lower configurable rate.
- Slope, normals, and curvature share **one** finite-difference pass.
- Roughness and residual height run at lower independent rates.
- `LatestMapSaver` no longer copies complete arrays when it only needs to retain the newest output reference.
- PNG preview generation is disabled by default.
- Point-cloud downsampling is intentionally **not enabled** yet; first benchmark the efficient full-cloud implementation so density and height statistics are preserved.

---

## Final representation topics

| Topic | Encoding | Meaning | Unit |
|---|---|---|---|
| `/bev_height` | `32FC1` | persistent mean terrain height | m |
| `/bev_density` | `32FC1` | cumulative point observations per area | points/m² |
| `/bev_height_std` | `32FC1` | within-cell cumulative height spread | m |
| `/bev_confidence` | `32FC1` | heuristic observation support × consistency | 0–1 |
| `/bev_residual_height` | `32FC1` | height relative to robust background plane | m |
| `/bev_slope` | `32FC1` | local surface inclination | degrees |
| `/bev_roughness` | `32FC1` | local RMS deviation from best-fit plane | m |
| `/bev_curvature` | `32FC1` | signed mean surface curvature | 1/m |
| `/bev_normals` | `32FC3` | unit normal `[nx, ny, nz]` | unitless |

These are the nine core representations used for later OpenCV/ML ablation. No extra gradient/aspect channel is added because slope and normals already contain that information. A local step-height representation can be tested later as a separate ablation if traversability experiments show a need.

---

## 1. Persistent accumulation

The height node stores three sufficient statistics for every BEV cell:

```text
N       = number of observed points
sum_z   = Σz
sum_z2  = Σz²
```

Mean height:

```text
H = sum_z / N
```

Height spread:

```text
sigma_z = sqrt(sum_z2/N - H²)
```

All clouds are first transformed into a fixed `target_frame` (`odom` by default), therefore terrain observed from different rover positions remains registered to the same grid.

### Why not `max(z)`?

A maximum-height accumulator can bias negative terrain upward when one noisy point lies above a crater floor. Mean + spread retains considerably more information and exposes the disagreement separately.

---

## 2. Fast point-cloud binning

For each valid transformed point, its flattened BEV index is

```text
cell = j * nx + i
```

`np.bincount` then produces the complete per-frame cell counts and weighted sums in C-level code:

```text
count(cell)
sum(z | cell)
sum(z² | cell)
```

These are added to the persistent statistics. This replaces repeated indexed `np.add.at` operations.

---

## 3. Shared derivative node

The height derivatives are calculated once:

```text
zx, zy, zxx, zyy, zxy
```

and reused for three outputs.

### Slope

```text
slope = atan(sqrt(zx² + zy²))
```

Published in degrees.

### Surface normal

```text
n = normalize([-zx, -zy, 1])
```

Published as `[nx, ny, nz]` in `32FC3`.

### Signed mean curvature

```text
K = ((1+zy²)zxx - 2*zx*zy*zxy + (1+zx²)zyy)
    / (2*(1+zx²+zy²)^(3/2))
```

This preserves concave/convex bending information useful around crater rims and bowls.

---

## 4. Roughness

For a symmetric local window, a plane

```text
z = ax + by + c
```

is fit using convolutional sums rather than one least-squares solve per pixel.

Roughness is

```text
R = sqrt(mean((z - z_plane)²))
```

so a smooth inclined surface remains low-roughness, while irregular terrain gives a larger response.

The current implementation requires a fully observed local window for the closed-form fit. Unknown boundary/sparse cells remain `NaN`.

---

## 5. Terrain-normalized residual height

A robust global terrain plane is estimated:

```text
z_ground = a*x + b*y + c
```

Deep negative residuals are progressively rejected while fitting so crater interiors do not drag the plane down.

The published map is

```text
H_residual = H - z_ground
```

so a crater remains negative even on a globally inclined test surface.

The metric x/y grid is cached instead of being rebuilt every residual-map update.

For strongly undulating real terrain this plane model should later be compared against a local/multiscale terrain model; the plane is intentionally retained as the interpretable simulation baseline.

---

## 6. Update rates

Default rates in `config/bev_terrain.yaml`:

| Processing | Rate |
|---|---:|
| Incoming PointCloud2 accumulation | sensor rate |
| Height / density / std / confidence | 10 Hz |
| Slope / normals / curvature | 5 Hz |
| Roughness | 3 Hz |
| Residual height | 3 Hz |

The nodes compute only when a newer height map is available.

This avoids recomputing every 400x400 derived map for every ~1M-point camera frame.

---

## 7. TF mode

The simulator configuration currently defaults to:

```yaml
use_latest_tf: true
```

This asks TF for the newest available transform instead of the transform at the point-cloud timestamp. It is useful when simulator timestamps and TF publication are not perfectly synchronized.

For physical-rover experiments, once timestamps are synchronized, prefer:

```yaml
use_latest_tf: false
```

because timestamp-correct transforms reduce motion-induced map registration error.

---

## 8. Saved output

Default output directory:

```text
~/bev_maps
```

For every final representation, the node can maintain one overwritten checkpoint:

```text
bev_height_latest.npy
bev_slope_latest.npy
...
```

There are **no timestamped intermediate dumps**.

On clean shutdown the newest available accumulated representation is written as:

```text
bev_height_final.npy
bev_density_final.npy
bev_height_std_final.npy
bev_confidence_final.npy
bev_residual_height_final.npy
bev_slope_final.npy
bev_roughness_final.npy
bev_curvature_final.npy
bev_normals_final.npy
```

`*_metadata.json` stores units, resolution, frame and timestamp information.

### PNG previews

`save_preview` defaults to `false` because PNGs are not quantitative inputs. Enable them only for debugging/visual inspection.

Never train directly on dynamically normalized preview PNGs. Use the raw `.npy` maps and apply one consistent dataset/model normalization policy later.

---

## 9. ROS 2 Package Layout

```text
bev_terrain_perception/
├── bev_terrain_perception/
│   ├── __init__.py
│   ├── bev_common.py
│   ├── bev_height_node.py
│   ├── bev_derivatives_node.py
│   ├── bev_roughness_node.py
│   └── bev_residual_height_node.py
├── config/
│   └── bev_terrain.yaml
├── launch/
│   └── bev_terrain.launch.py
├── resource/
│   └── bev_terrain_perception
├── package.xml
├── setup.cfg
├── setup.py
└── README.md
```

---

## 10. Build

Put the package inside the ROS 2 workspace source directory:

```bash
cd ~/ros2_ws/src
# place/unzip bev_terrain_perception here
cd ~/ros2_ws
colcon build --packages-select bev_terrain_perception --symlink-install
source install/setup.bash
```

Required Python/ROS dependencies include NumPy and OpenCV. On Ubuntu/ROS systems, `python3-opencv` should provide `cv2`.

---

## 11. Launch the entire stack

```bash
ros2 launch bev_terrain_perception bev_terrain.launch.py
```

Override the three most common run-specific values directly:

```bash
ros2 launch bev_terrain_perception bev_terrain.launch.py \
  pointcloud_topic:=/zed/zed_node/points \
  target_frame:=odom \
  save_dir:=/home/$USER/bev_maps/run_01
```

For geometry/rate/bounds changes, edit:

```text
config/bev_terrain.yaml
```

or launch with another parameter file:

```bash
ros2 launch bev_terrain_perception bev_terrain.launch.py \
  params_file:=/absolute/path/to/my_bev_params.yaml
```

---

## 12. Verify

```bash
ros2 topic list | grep bev
```

Expected topics:

```text
/bev_height
/bev_density
/bev_height_std
/bev_confidence
/bev_residual_height
/bev_slope
/bev_roughness
/bev_curvature
/bev_normals
```

Check the publisher rate:

```bash
ros2 topic hz /bev_height
ros2 topic hz /bev_slope
ros2 topic hz /bev_roughness
```

Check the saved maps:

```bash
ls -lh ~/bev_maps
```

Load one for OpenCV/ML work:

```python
import numpy as np

height = np.load('/home/<user>/bev_maps/bev_height_final.npy')
residual = np.load('/home/<user>/bev_maps/bev_residual_height_final.npy')
slope = np.load('/home/<user>/bev_maps/bev_slope_final.npy')

terrain_tensor = np.stack([height, residual, slope], axis=-1)
```

---

## 13. Recommended research ablation order

Do not immediately train on all channels. Compare progressively:

```text
H
H + H_residual
H_residual + slope
H_residual + slope + curvature
H_residual + slope + curvature + roughness
+ normals
+ density + height_std + confidence
```

This directly tests the research question: **which physically meaningful BEV representations actually contribute additional geometric information for crater detection, depth estimation and volume reconstruction?**
