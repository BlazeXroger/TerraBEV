# TerraBEV: Terrain Reconstruction Using a Single Stereo Camera

**TerraBEV** is a geometry-aware terrain perception framework developed for autonomous lunar excavation rovers. It uses stereo-derived 3D point clouds to detect craters and other negative terrain obstacles, distinguish between different depression types and reconstruct observable crater geometry.

The project investigates how physically meaningful Bird's-Eye-View (BEV) representations combined with reliability-aware feature fusion and lightweight neural networks can enable efficient terrain understanding using a single stereo camera.

The final architecture was developed through systematic experimentation involving direct point-cloud geometry, classical computer vision, conventional U-Net architectures, an adapted SqUNet-inspired network and lightweight geometric feature-fusion models.

**Final model:** TerraBEV (formerly TerraBEV-Fusion)

**Primary sensor:** ZED 2i stereo camera

**Development and evaluation:** Gazebo, ROS 2 and PyTorch

---

## 1. Problem Statement and Research Motivation

Autonomous excavation rovers operate in previously unmapped environments containing craters, trenches, potholes, erosion channels and uneven terrain. While conventional obstacle detection primarily focuses on positive obstacles, negative obstacles are more difficult to identify because their detection requires understanding surrounding terrain geometry rather than simply detecting the presence of an object.

A depression cannot be classified as a crater based on depth alone. Trenches, potholes and naturally sloping surfaces can produce similar geometric responses. Furthermore, stereo-camera self-occlusion frequently prevents the deepest portions of craters from being observed.

TerraBEV investigates whether multiple complementary geometric representations derived from a single stereo point cloud can provide sufficient information for:

- Crater detection and semantic segmentation.
- Discrimination between craters and other negative terrain obstacles.
- Recognition of partially observed and multiple-crater configurations.
- Estimation of crater position, equivalent diameter, observable depth and volume.
- Computationally efficient terrain perception suitable for autonomous robotic platforms.

The central research question is:

**Can physically meaningful terrain representations combined with lightweight learned feature fusion provide reliable crater perception and metric geometry reconstruction from a single stereo camera?**

## 2. System Architecture

The complete perception framework transforms stereo-derived point clouds into structured geometric representations, performs learned terrain interpretation and reconstructs crater properties using measured terrain geometry.

```text
          ZED 2i Stereo Camera
                    |
                    v
           XYZ Point Cloud
                    |
                    v
       Gravity-Aligned Point Cloud
                    |
                    v
          Metric BEV Rasterization
              120 x 120
               5 cm/cell
                    |
                    v
       Reference Surface Estimation
                    |
                    v
       Seven Geometric Representations
                    |
                    v
          TerraBEV-Fusion Network
                    |
             Feature Fusion
                    |
          +---------+---------+
          |                   |
          v                   v
    Crater Segmentation   Other Negative
                          Obstacle Segmentation
          |                   |
          +---------+---------+
                    |
                    v
       Connected-Component Extraction
                    |
                    v
       Metric Geometry Reconstruction
                    |
                    v
       Centre | Diameter | Depth | Volume
                    |
                    v
          Crater-Aware Hazard Map
```

The framework combines two complementary approaches:

- **Learned perception:** Identifies and distinguishes crater regions using geometric features.
- **Mathematical reconstruction:** Estimates physical crater dimensions directly from measured terrain geometry.

This separation allows the network to focus on semantic interpretation while retaining physically interpretable geometric measurements.

## 3. Stereo Point-Cloud Processing and Geometric Representations

### Stereo Point-Cloud Processing

Terrain measurements are obtained using a single ZED 2i stereo camera. The resulting XYZ point cloud is transformed into a gravity-aligned rover-centric coordinate frame to maintain consistent metric elevation information.

The point cloud is filtered and rasterized over a local region of interest.

| Parameter | Configuration |
|---|---|
| Sensor | ZED 2i stereo camera |
| Input | XYZ PointCloud2 |
| Local region | 6 m × 6 m |
| BEV dimensions | 120 × 120 |
| Spatial resolution | 5 cm per cell |
| Classification input | Geometric BEV representations |

A restricted local reference surface is estimated from the observed terrain to account for surrounding ground inclination. Performing reference estimation after metric rasterization reduces the computational cost compared with processing neighbourhoods directly in the original point cloud.

### Geometric BEV Representations

Seven complementary representations are used by the final learned architecture.

| Representation | Geometric information |
|---|---|
| Height | Metric terrain elevation |
| Residual | Elevation relative to the estimated surrounding terrain |
| Slope | Local surface inclination and crater steepness |
| Roughness | Local surface irregularity |
| Curvature | Local terrain bending and crater morphology |
| Confidence | Measurement reliability based on point support and elevation consistency |
| Validity | Presence or absence of measured terrain information |

All seven representations are derived from the same stereo point cloud. The final classifier does not rely on RGB appearance.

### Terrain-Relative Reference Estimation

An important challenge in negative-obstacle detection is distinguishing genuine depressions from naturally inclined terrain.

The terrain-relative residual is defined as:

\[
R(x,y)=H(x,y)-H_{\mathrm{ref}}(x,y)
\]

where \(H(x,y)\) is the measured elevation and \(H_{\mathrm{ref}}(x,y)\) is the estimated surrounding terrain surface.

Three approaches were investigated:

- **Global plane estimation:** Computationally simple but unable to account for significant local terrain variations.
- **Original local reference estimation:** Adapts to surrounding elevation but may be contaminated by depression points.
- **Restricted local reference estimation:** Reduces depression contamination while retaining local adaptation.

The experiments demonstrated that reference-surface estimation has a significant influence on the depth and visibility of detected negative terrain.

### Additional Geometric Representations

The ROS 2 processing package also generates additional representations such as point density, height standard deviation and surface normals.

These provide further information for geometric analysis and future ablation experiments. They are not additional inputs to the final seven-channel TerraBEV network.

## 4. Classical Geometric and Computer Vision Approaches

Before developing the final neural architecture, direct geometric methods and classical BEV processing were implemented and evaluated.

### E01: Direct Point-Cloud Geometric Detection

The first experiment investigated crater detection directly from stereo-derived XYZ measurements without initially converting the point cloud into a BEV representation.

The processing procedure consisted of:

1. Removing non-finite and out-of-range points.
2. Cropping the point cloud to a common 6 m × 6 m region.
3. Applying voxel downsampling.
4. Estimating the surrounding terrain using robust plane fitting and local reference estimation.
5. Identifying points below the estimated reference surface.
6. Clustering negative terrain points using DBSCAN.
7. Extracting geometric features including width, length, depth, circularity, elongation and radial depth profile.
8. Classifying candidates as craters or other negative terrain obstacles.

Global and restricted local reference estimation were investigated alongside variations in clustering parameters and geometric classification constraints.

A significant limitation was identified: stereo-camera self-occlusion frequently prevents complete crater geometry from being observed.

Of the 29 in-grid crater instances in the selected training subset, only 14 satisfied the minimum evaluation visibility criteria. Furthermore, 27 of the 29 instances had less than 50% visibility.

This motivated the investigation of partial-arc classification instead of relying exclusively on complete crater geometry.

The E01 geometric baseline was also tested on the physical rover and exhibited similar detection behaviour. This physical experiment applies to the E01 baseline and not to the final learned architecture.

### E02: Classical BEV-Based Detection

The second experiment investigated whether converting stereo measurements into structured BEV representations could simplify crater detection and improve computational efficiency.

The detection pipeline consisted of:

- Validity-aware smoothing.
- Terrain-relative residual depth calculation.
- Negative-depth thresholding.
- Morphological processing.
- Connected-component extraction.
- Geometric candidate classification.

Unlike E01, connected-component extraction operates on a regular BEV grid instead of clustering individual 3D points.

Rigid geometric rejection criteria were replaced with a weighted feature score incorporating candidate geometry and shape information. This allowed partially observed craters to remain eligible for classification when sufficient supporting evidence was present.

A total of 64 configurations were initially evaluated using training observations. Eight shortlisted configurations were subsequently evaluated on the complete validation dataset.

**Key findings:**

- Combining residual elevation with geometric shape information improved crater classification.
- Manually adding slope and curvature to the heuristic classification score reduced performance.
- Spatial arrangements of geometric features were more important than considering individual feature magnitudes independently.
- Connected-component extraction on a regular grid was considerably less expensive than point-cloud clustering.

The classical BEV detector was approximately 15 times faster than the direct point-cloud detector at the measured processing boundary.

These findings motivated the use of learned geometric feature fusion instead of relying entirely on manually designed classification rules.

## 5. Learned Geometric Representations and Network Experiments

The next phase investigated whether neural segmentation architectures could overcome the limitations of manually designed geometric classification.

U-Net was selected as the primary neural baseline because its encoder-decoder structure combines local spatial information with higher-level contextual features through skip connections.

### Experimental Progression

| Experiment | Architecture | Input representation | Objective |
|---|---|---|---|
| E03 | RGB U-Net | RGB | Supporting appearance-based comparison |
| E04 | Conventional U-Net | Voxel height, signed residual and validity | Learned geometric segmentation from point-cloud processing |
| E05 | Conventional U-Net | Height and validity | Evaluate a minimal geometric representation |
| E06 | Conventional U-Net | All seven BEV representations | Investigate complementary geometric features |
| E07 | Adapted SqUNet-inspired network | Seven BEV representations | Investigate multi-scale contextual feature extraction |
| E08 | TerraBEV Lite | Reduced geometric representation and lightweight processing | Investigate model efficiency |
| E09 | TerraBEV Fusion | Geometric features with reliability-aware fusion | Develop the final architecture |

E03 provides an additional RGB-based experimental baseline. The final TerraBEV architecture uses geometric representations rather than RGB appearance for classification.

The E04 implementation is described in the final report but its original notebook is not included in the current repository snapshot.

### Height-Based U-Net: E05

E05 investigated a minimal geometric representation consisting of height and validity.

This experiment established whether the terrain elevation map alone, together with information about missing measurements, could provide effective crater segmentation.

### Multi-BEV U-Net: E06

E06 extended the same conventional U-Net architecture using all seven geometric representations.

This experiment was designed to investigate the contribution of complementary terrain properties while keeping the primary network architecture unchanged.

The additional geometric inputs improved robustness to missing measurements but also revealed trench misclassification, indicating the need for better feature selection and fusion.

### SqUNet-Inspired Architecture: E07

E07 investigated an adapted architecture inspired by SqUNet.

SqUNet introduces smaller U-shaped feature-extraction structures within the main encoder-decoder network to capture contextual information at different spatial scales.

An adapted implementation was developed using the same seven-channel BEV representation as E06.

The experiment improved negative-obstacle differentiation but substantially increased computational complexity.

The implementation is SqUNet-inspired and is not claimed to be an exact reproduction of the published architecture.

### Training and Optimization Procedure

The learned architectures were implemented using PyTorch and trained with comparable optimization configurations.

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Learning rates investigated | 0.001 and 0.0003 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Maximum epochs | 40 |
| Early stopping patience | 8 epochs |
| Initialization seeds | 42, 43 and 44 |
| Training runs per architecture | 4 |
| Training precision | Mixed precision FP16 |
| Segmentation threshold search | 0.30 to 0.70 |

The training objective combined binary cross-entropy, Dice loss and auxiliary depth regression:

\[
L=L_{\mathrm{BCE}}+L_{\mathrm{Dice}}+\lambda_d L_{\mathrm{depth}}
\]

where:

\[
\lambda_d=0.5
\]

Each training run retained its best validation-performing checkpoint instead of automatically using the final training epoch.

### Architectural Decisions from Comparative Experiments

The results of the different experiments guided the final design:

- E04 demonstrated the effectiveness of reference-relative geometric information but required expensive point-cloud preprocessing.
- E05 established the effectiveness of simple geometric inputs.
- E06 demonstrated improved missing-input robustness through complementary geometric representations.
- E07 improved negative-obstacle differentiation but introduced substantial computational complexity.
- Learned segmentation enabled separate crater-instance extraction.
- Mathematical geometry reconstruction produced more accurate depth estimates than relying directly on learned depth regression.

These observations motivated a lightweight architecture with efficient preprocessing, reliability-aware feature fusion and separate mathematical geometry reconstruction.

## 6. Final Architecture: TerraBEV Fusion

Two lightweight architectures were developed during the final phase:

- **E08: TerraBEV Lite**
- **E09: TerraBEV Fusion**

TerraBEV-Fusion was selected based on validation performance, negative-obstacle differentiation, computational efficiency and robustness. It was subsequently renamed **TerraBEV** as the final architecture.

### Reliability-Aware Geometric Feature Fusion

The final network uses separate processing branches for complementary geometric information.

**Primary geometry branch**

Processes height and terrain-relative residual representations to extract the main terrain morphology and depression geometry.

**Complementary derivative branch**

Processes slope, roughness and curvature to capture local surface inclination, irregularity and terrain bending.

**Reliability-aware gating**

Confidence and validity information regulate the contribution of complementary derivative features.

This allows the model to adapt feature contributions according to available terrain observations instead of assigning fixed importance to every geometric channel.

### Lightweight Multi-Scale Encoder-Decoder

The fused features are processed through a compact three-stage U-Net-inspired encoder-decoder.

| Component | Configuration |
|---|---|
| Encoder stage 1 | 16 channels |
| Encoder stage 2 | 32 channels |
| Encoder stage 3 | 64 channels |
| Bottleneck | 128 channels |
| Spatial reconstruction | Skip connections |
| Context extraction | Depthwise dilated convolutions |

Depthwise dilated convolutions operate at different dilation rates to capture contextual information across multiple spatial scales.

Unlike the adapted SqUNet implementation, the final architecture avoids computationally expensive nested encoder-decoder structures.

**Total trainable parameters: 507,299.**

### Semantic Segmentation and Instance Extraction

The network generates separate semantic predictions for:

- Crater regions.
- Other negative terrain obstacles.

This distinction prevents every detected depression from being classified as a crater.

Connected-component analysis is subsequently used to extract individual crater instances.

Watershed-based instance separation was also investigated but was not retained because it did not improve the validation selection objective sufficiently.

### Metric Geometry Reconstruction

The final architecture separates semantic interpretation from physical geometry reconstruction.

Using predicted segmentation masks and measured terrain representations, the system estimates:

- Crater centre position.
- Equivalent diameter.
- Maximum observable depth.
- Observable volume deficit.

Experimental comparisons demonstrated that reconstructing depth using measured residual elevation produced more accurate estimates than relying directly on learned depth regression.

This hybrid approach combines learned terrain interpretation with mathematically derived physical dimensions.

## 7. Dataset and Experimental Evaluation

### Dataset Generation

A custom Gazebo simulation environment was developed to generate controlled terrain configurations and stereo observations.

Terrain geometry was procedurally generated using deterministic random seeds and mathematical height functions.

The environment supported:

- Circular and elliptical craters.
- Potholes and pits.
- Trenches and erosion channels.
- Step drops.
- Positive terrain distractors.
- Flat, sloped, undulating and rough background surfaces.
- Partially occluded crater configurations.

Generated height grids were converted into triangulated meshes with corresponding visual and collision geometry.

Ground-truth terrain labels and geometric measurements were derived from the same underlying mathematical terrain representation.

### Dataset Statistics

| Characteristic | Quantity |
|---|---:|
| Independently generated terrain scenes | 70 |
| Terrain categories | 14 |
| Stereo-derived observations | 770 |
| Final evaluation observations | 154 |
| Final evaluation terrain scenes | 14 |

The dataset contains point-cloud measurements, geometric BEV representations, semantic masks, instance identities and terrain geometry.

**Dataset:** [TerraBEV Dataset on Kaggle](https://www.kaggle.com/datasets/srivatsansed24b032/terrabev-dataset)

### Final Quantitative Results

The final architecture was evaluated using simulated observations with known geometric ground truth.

| Evaluation metric | Final result |
|---|---:|
| Crater segmentation IoU | **43.20%** |
| Crater Dice score | **60.33%** |
| Crater pixel precision | 69.60% |
| Individual crater detection F1 | 41.18% |
| Negative-obstacle false-positive rate | **2.15%** |
| Multiple-crater individual detection recall | 34.62% |
| Equivalent diameter estimation MAE | **3.50 cm** |
| Maximum depth estimation MAE | **2.02 cm** |
| Crater centre estimation MAE | 21.86 cm |
| Observable volume estimation MAE | 10.48 litres |
| Trainable network parameters | **507,299** |
| Raw point-cloud processing latency (p95) | **59.13 ms** |
| Median equivalent processing frequency | **18.13 Hz** |
| IoU retained under 25% prepared-input masking | **95.8%** |

Geometry-estimation errors were calculated over 21 successfully matched crater observations.

### Computational Efficiency

Compared with the conventional U-Net implementation, the final architecture achieved:

| Metric | Result |
|---|---:|
| Reduction in trainable parameters | **88.4%** |
| Retained segmentation IoU | Approximately 98.6% |
| Previous p95 processing latency | 374.94 ms |
| Final p95 processing latency | 59.13 ms |
| Processing latency improvement | Approximately 6.34× |

The final architecture demonstrates that a compact geometry-aware network can retain competitive segmentation performance while significantly reducing model complexity and processing latency.

### Missing-Measurement Robustness

Under 25% prepared-input masking, TerraBEV retained 95.8% of its reported segmentation IoU.

This demonstrates robustness to the evaluated missing-input condition. It does not establish equivalent performance under arbitrary real-world sensor failure or complete physical occlusion.

### Multiple-Crater Detection

A demonstrated multiple-crater observation successfully segmented two individual crater instances with individual IoUs exceeding 90%.

A third crater was not visible in the observed height representation and therefore could not be reliably established from the available measurements.

This highlights an important limitation of single-view stereo perception: terrain information that is not observed cannot be reconstructed reliably from the same observation.

## 8. ROS 2 Geometric Perception Implementation

The repository also contains a ROS 2 implementation for processing stereo point clouds into persistent metric BEV representations.

The package receives a ZED stereo `PointCloud2` stream and generates physically meaningful terrain maps.

### Published BEV Representations

| Topic | Representation | Unit |
|---|---|---|
| `/bev_height` | Mean terrain height | m |
| `/bev_density` | Cumulative point-observation density | points/m² |
| `/bev_height_std` | Within-cell height spread | m |
| `/bev_confidence` | Observation support and consistency | 0 to 1 |
| `/bev_residual_height` | Height relative to reference terrain | m |
| `/bev_slope` | Local terrain inclination | degrees |
| `/bev_roughness` | Local RMS terrain irregularity | m |
| `/bev_curvature` | Signed mean surface curvature | 1/m |
| `/bev_normals` | Surface normal vectors | unitless |

These nine published maps are distinct from the seven selected inputs to the final learned architecture.

### Persistent Point-Cloud Accumulation

The height-processing node maintains three sufficient statistics per BEV cell:

\[
N,\qquad \sum z,\qquad \sum z^2
\]

Mean height:

\[
H=\frac{\sum z}{N}
\]

Height spread:

\[
\sigma_z=\sqrt{\frac{\sum z^2}{N}-H^2}
\]

Incoming point clouds are transformed into a fixed target frame so that observations from different rover positions remain registered to the same grid.

### Efficient Geometric Processing

The ROS 2 implementation incorporates:

- `np.bincount` for efficient per-cell point accumulation.
- Shared finite-difference computation for slope, normals and curvature.
- Configurable independent processing rates.
- Separate update schedules for roughness and residual height.
- Direct publication of physical floating-point maps without per-frame min-max normalization.
- NumPy map checkpoints and metadata output.

### Default Processing Rates

| Processing stage | Default rate |
|---|---:|
| Incoming point-cloud accumulation | Sensor rate |
| Height, density, standard deviation and confidence | 10 Hz |
| Slope, normals and curvature | 5 Hz |
| Roughness | 3 Hz |
| Residual height | 3 Hz |

The processing pipeline avoids regenerating every derived map for every incoming camera frame.

### Build and Launch

Requirements include ROS 2 Humble, NumPy and OpenCV.

Build the package:

```bash
cd ~/ros2_ws
colcon build --packages-select bev_terrain_perception --symlink-install
source install/setup.bash
```

Launch the perception stack:

```bash
ros2 launch bev_terrain_perception bev_terrain.launch.py
```

Specify the camera topic, target frame and output directory:

```bash
ros2 launch bev_terrain_perception bev_terrain.launch.py \
  pointcloud_topic:=/zed/zed_node/points \
  target_frame:=odom \
  save_dir:=/home/$USER/bev_maps/run_01
```

Verify the published maps:

```bash
ros2 topic list | grep bev
```

For detailed implementation information, parameter configuration, TF handling and map-saving procedures, refer to the ROS 2 package source and configuration files.

## 9. Repository Structure

```text
TerraBEV/
│
├── README.md
│
├── bev_terrain_perception/
│   └── ROS 2 terrain-processing implementation
│
├── config/
│   └── bev_terrain.yaml
│
├── launch/
│   └── bev_terrain.launch.py
│
├── notebooks/
│   ├── 01_pointcloud_baseline_e01.ipynb
│   ├── 02_classical_bev_e02.ipynb
│   ├── 03_rgb_unet_e03.ipynb
│   ├── 05_height_unet_e05.ipynb
│   ├── 06_multibev_unet_e06.ipynb
│   ├── 07_squnet_inspired_e07.ipynb
│   ├── 08_terrabev_lite_e08.ipynb
│   ├── 09_terrabev_fusion_e09.ipynb
│   └── 10_experiment_comparison.ipynb
│
├── docs/
│   ├── research_experiments.md
│   ├── dataset.md
│   ├── evaluation_protocol.md
│   └── images/
│
└── results/
    └── figures/
```

The final report describes E04, but its original notebook is not included in the current repository snapshot. The comparison workflow may require separately generated E04 results.

The raw TerraBEV dataset is hosted separately on Kaggle and is not duplicated in this repository.

## 10. Limitations and Future Work

TerraBEV demonstrates the potential of lightweight geometry-aware perception, but several limitations remain.

**Physical deployment:** The final learned architecture was validated in simulation. Physical-rover deployment, onboard execution and complete integration of the final learned model with the rover remain to be completed. The physical-rover experiment described in this work applies to the earlier E01 geometric baseline.

**Small-crater detection:** Small and partially visible craters remain challenging. Preserving high-resolution features and improving partial-geometry recognition are important directions for further development.

**Multiple-crater detection:** Although successful multi-crater separation was demonstrated in selected observations, overall individual-crater detection recall remains limited.

**Incomplete measurements:** The system handles the evaluated missing-input conditions, but cannot reconstruct terrain that is completely invisible to the stereo sensor.

**Simulation-to-real generalisation:** The final quantitative evaluation uses a Gazebo-generated dataset. Performance across real terrain, stereo noise, changing environmental conditions and physical sensor limitations requires additional validation.

**Future directions:**

- Physical ZED 2i and rover integration.
- Onboard deployment and latency benchmarking.
- Improved small-crater and partially observed crater detection.
- Better instance separation in dense multiple-crater environments.
- Generalisation to unseen terrain configurations.
- Integration with autonomous navigation and crater-aware hazard mapping.

## 11. Key Contributions

The main contribution of TerraBEV is the integration and optimization of physically interpretable geometric representations with lightweight learned feature fusion for single-stereo-camera negative-obstacle perception.

The key contributions include:

1. A stereo-based geometric terrain-perception pipeline for negative-obstacle detection.
2. Comparative investigation of direct point-cloud processing and classical BEV-based computer vision.
3. Systematic evaluation of alternative geometric input representations.
4. A reliability-aware multi-BEV feature-fusion architecture.
5. Lightweight multi-scale contextual processing using depthwise dilated convolutions.
6. Hybrid semantic segmentation and mathematical crater geometry reconstruction.
7. An optimized point-cloud processing pipeline targeting efficient robotic perception.

The novelty lies in the integration and optimization of these components for rover-level crater perception rather than claiming that individual techniques such as U-Net, BEV rasterization or dilated convolutions are independently novel.

## 12. Technologies and References

**Robotics and Simulation:** ROS 2 Humble, Gazebo Fortress, RViz2, ZED 2i.

**Programming and Numerical Processing:** Python, NumPy, SciPy, OpenCV.

**Deep Learning:** PyTorch, CNNs, U-Net and mixed-precision training.

**Experimental Analysis:** Pandas, Matplotlib and scikit-learn.

### References

1. Ronneberger, O., Fischer, P. and Brox, T. (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597). MICCAI.

2. Zhao, Y. and Ye, H. (2023). [SqUNet: An High-Performance Network for Crater Detection With DEM Data](https://ieeexplore.ieee.org/document/10246969). IEEE.

3. Karunasekera, H., Wang, H. and Zhang, H. (2019). [Energy Minimization Approach for Negative Obstacle Region Detection](https://ieeexplore.ieee.org/document/8878152). IEEE Transactions on Vehicular Technology.

4. Shaban, A., Meng, X., Lee, J., Boots, B. and Fox, D. (2022). [Semantic Terrain Classification for Off-Road Autonomous Driving](https://proceedings.mlr.press/v164/shaban22a.html). Conference on Robot Learning.

---

**Project Status:** Simulation-validated research prototype. Physical deployment and real-world evaluation of the final TerraBEV architecture remain future work.
