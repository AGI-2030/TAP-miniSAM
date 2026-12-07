# Third-Party Assets & Licenses

The source code in this repository is licensed under the **MIT License** (see [LICENSE](LICENSE)). Third-party pretrained backbones, benchmark datasets, and 3D UAV mesh assets referenced by our experiments retain their respective upstream licenses listed below. License metadata for all Sketchfab assets was verified via the Sketchfab public API on 2026-11-17.

## 1. Pretrained Point-Tracking Backbone

| Component | Upstream Source | License | Usage in This Repository |
|---|---|---|---|
| **BootsTAPIR** | Google DeepMind TAPNet (`tapnet.torch.tapir_model`, https://github.com/google-deepmind/tapnet) | Apache-2.0 | 100% frozen feature & causal point-tracking backbone (~54.7M parameters). Not bundled in this repository; loaded via user-supplied checkpoint path (`bootstapir_checkpoint_v2.pt`). |

## 2. Synthetic Benchmark 3D UAV Meshes

The synthetic UAV benchmark clips originate from Objaverse 1.0 mirrors (Objaverse 1.0 is distributed under **ODC-By 1.0**; individual 3D models retain their upstream creator licenses listed below). During dataset rendering, meshes were uniformly scaled to manufacturer diagonal wheelbases and paired with custom procedural materials.

| 3D Asset Title | Creator | Source URL | License | Usage Scope |
|---|---|---|---|---|
| **DJI Mavic 3** | `llirikslon` | https://sketchfab.com/3d-models/dji-mavic-3-c5a5abae1dea468ab73b1bdc7d616fa6 | **CC BY 4.0** | Primary UAV across simulated single-UAV clips and primary instance in simulated dual-UAV clips. |
| **[XYZ HW Detailing] DJI MINI** | `Romashka-` | https://sketchfab.com/3d-models/xyz-hw-detailing-dji-mini-da3d962254194252879c1770e4fe79c4 | **CC BY 4.0** | Secondary UAV in simulated dual-UAV clips. |
| **DJI Mavic 2 Pro** | `MattMaksymowicz` | https://sketchfab.com/3d-models/dji-mavic-2-pro-3e5b8566dbe24f4ba65473179650abd1 | **CC BY 4.0** | Secondary UAV in simulated dual-UAV clips. |
| **Dronecoria V6 Drone for aerial seeding.** | `Aeracoop` | https://sketchfab.com/3d-models/dronecoria-v6-drone-for-aerial-seeding-789d9939cdfa4cf7ad5de199eaed42c6 | **CC BY 4.0** | Hexacopter secondary UAV in simulated dual-UAV clips. |
| **FPV racing drone** | Innerscene Corp | https://www.innerscene.com/tools/library/3d-parts/fpv-racing-drone-037b67bd | **CC0 1.0** | Secondary racing-frame UAV in simulated dual-UAV clips. |

### Formal CC BY 4.0 Attribution Statements (TASL)

- `"DJI Mavic 3"` (https://sketchfab.com/3d-models/dji-mavic-3-c5a5abae1dea468ab73b1bdc7d616fa6) by [llirikslon](https://sketchfab.com/llirikslon) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); modified via uniform physical wheelbase scaling and custom rendering materials.
- `"[XYZ HW Detailing] DJI MINI"` (https://sketchfab.com/3d-models/xyz-hw-detailing-dji-mini-da3d962254194252879c1770e4fe79c4) by [Romashka-](https://sketchfab.com/Romashka-) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); modified via uniform physical wheelbase scaling and custom rendering materials.
- `"DJI Mavic 2 Pro"` (https://sketchfab.com/3d-models/dji-mavic-2-pro-3e5b8566dbe24f4ba65473179650abd1) by [MattMaksymowicz](https://sketchfab.com/MattMaksymowicz) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); modified via uniform physical wheelbase scaling and custom rendering materials.
- `"Dronecoria V6 Drone for aerial seeding."` (https://sketchfab.com/3d-models/dronecoria-v6-drone-for-aerial-seeding-789d9939cdfa4cf7ad5de199eaed42c6) by [Aeracoop](https://sketchfab.com/Aeracoop) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); modified via uniform physical wheelbase scaling and custom rendering materials.
- `"FPV racing drone"` (https://www.innerscene.com/tools/library/3d-parts/fpv-racing-drone-037b67bd) by Innerscene Corp is dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
