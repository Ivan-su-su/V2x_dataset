# Town03 fixed-grid patrol: scenes 0018–0027

Status: authored and offline geometry-audited; live CARLA preview and sensing evaluation are still required.

Each scene has a distinct 300 m × 300 m world-fixed ROI, three RSUs, three moving CAVs and one UAV. Two moving HGVs are included in the target count. No parking actors are explicitly spawned. All traffic uses frozen directed `[road_id, lane_id, s_start, s_end]` routes; the runtime resolver is unchanged. The 60 s / 10 Hz collection and 1 s UAV decision interval are retained. The original 5 × 5 legacy candidate grid is retained for compatibility; it is not the search bound for continuous online UAV control.

## Offline design checks

The public Town03 OpenDRIVE reference was matched against the existing repository's Town03 road and junction references. Route connectivity, directed station intervals, start-lane geometry, nominal travel lengths and approximate start separation were audited against that reference; actual simulator map/version equality and physics are not established. Short intermediate non-junction sample links were removed only where the existing integer-metre connectivity probe could still connect the adjacent samples. Every configured route has at least ~35 m of nominal margin beyond 60 s at its assigned speed.

Nominal occupancy and opportunity use constant-speed trajectories at 0, 5, …, 60 s, not live Traffic Manager motion. A/B are distinct intended opportunity zones; an opportunity count is a target in the ROI, within 65 m horizontally of the zone reference, farther than 80 m in 3D from all six nominal ground sensor positions, and within 78 m in 3D of at least one of 25 *offline design probes* at 55 m spacing and z=40 m. These probes are not new registered grid sensors. The proxy ignores buildings, vertical FOV, point density, sensor occlusion, time-dependent UAV reachability and detector output. Thus it is not recall gain or a guaranteed usable flight trajectory.

| Scene | Region | Center XY (m) | Targets | Total actors | Nominal ROI count range | Early A peak | Late B peak |
|---|---|---|---:|---:|---:|---:|---:|
| 0018 | northwest curved blocks | -95, 105 | 35 | 38 | 34–35 | 10 | 14 |
| 0019 | northern entry cross-flow | 35, 155 | 34 | 37 | 33–34 | 13 | 12 |
| 0020 | northeast multi-lane roads | 155, 100 | 36 | 39 | 35–36 | 12 | 12 |
| 0021 | eastern turning flows | 200, -5 | 35 | 38 | 31–35 | 12 | 9 |
| 0022 | southeast ramps and junctions | 135, -125 | 35 | 38 | 34–35 | 14 | 16 |
| 0023 | southern intersecting flows | 25, -165 | 36 | 39 | 35–36 | 13 | 17 |
| 0024 | southwest turning flows | -90, -100 | 34 | 37 | 30–34 | 12 | 16 |
| 0025 | western-central corridor | -115, 5 | 35 | 38 | 34–35 | 14 | 17 |
| 0026 | central junction network | 0, 25 | 37 | 40 | 33–37 | 15 | 16 |
| 0027 | central-southeast handoff | 65, -45 | 36 | 39 | 35–36 | 14 | 15 |

The ten complete CAV route sets are distinct. Individual roads can recur across overlapping ROIs. Within each scene, CAVs were checked for common directed lane IDs, and the maximum shared fraction relative to the shorter CAV lane set is 0.25. This is lane-set overlap, not shared distance.

## Per-scene design record

All distances are in metres; the A/B reference and route labels are design-time metadata, not instructions to the online UAV policy.

### Scene 0018 — northwest curved blocks

- ROI center: [-95,105,0]; A reference: {"j":1820,"xyz":[-143.075,-2.188,0]}; B reference: {"j":103,"xyz":[-0.653,133.237,0]}.
- RSUs: [[-146.072,134.895,7],[-67.673,57.514,7.751],[-80.209,196.805,7]].
- Nominal ROI target counts (0–60 s, 5 s step): 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 34.
- Nominal opportunity A / B: 9, 10, 10, 10, 6, 4, 2, 3, 3, 6, 4, 4, 3 / 1, 2, 0, 0, 0, 0, 0, 0, 0, 6, 13, 14, 11.
- Distinct directed route sequences: 35; distinct target initial lanes: 20; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[5.027,58.533,0],"junctions":[1736,1205,1082,1469,1654,1682]},{"role":"regional_car2","start_world_xyz":[50.66,196.905,0.217],"junctions":[82,1932,238,1669,1901]},{"role":"regional_car3","start_world_xyz":[-147.062,118.56,0],"junctions":[238,1932,82]}].

### Scene 0019 — northern entry cross-flow

- ROI center: [35,155,0]; A reference: {"j":1932,"xyz":[-48.768,191.886,0]}; B reference: {"j":1038,"xyz":[169.098,66.599,0.05]}.
- RSUs: [[94.635,186.76,8.184],[11.651,72.492,7],[-94.743,57.588,7.751]].
- Nominal ROI target counts (0–60 s, 5 s step): 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 33.
- Nominal opportunity A / B: 13, 11, 9, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0 / 0, 0, 3, 5, 5, 5, 5, 4, 10, 10, 12, 12, 10.
- Distinct directed route sequences: 30; distinct target initial lanes: 16; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[-10.017,51.628,0],"junctions":[103,238,1932,82]},{"role":"regional_car2","start_world_xyz":[-84.76,38.561,0.269],"junctions":[238,103,1019,1932]},{"role":"regional_car3","start_world_xyz":[135.905,128.771,0.413],"junctions":[103,1736,1205,1191,475]}].

### Scene 0020 — northeast multi-lane roads

- ROI center: [155,100,0]; A reference: {"j":1427,"xyz":[98.653,62.334,0]}; B reference: {"j":1135,"xyz":[232.96,-1.148,0]}.
- RSUs: [[221.837,133.399,7.986],[154.734,213.68,9.519],[46.635,186.88,7.151]].
- Nominal ROI target counts (0–60 s, 5 s step): 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 35, 35.
- Nominal opportunity A / B: 12, 12, 10, 10, 5, 3, 0, 0, 0, 0, 0, 0, 0 / 0, 0, 0, 0, 0, 0, 1, 3, 6, 11, 10, 12, 12.
- Distinct directed route sequences: 32; distinct target initial lanes: 15; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[212.097,9.689,0],"junctions":[1135,1352,1038,1427]},{"role":"regional_car2","start_world_xyz":[229.026,106.566,0.436],"junctions":[82,1019,103]},{"role":"regional_car3","start_world_xyz":[232.536,-37.762,0],"junctions":[1135,1352,1038,103]}].

### Scene 0021 — eastern turning flows

- ROI center: [200,-5,0]; A reference: {"j":1352,"xyz":[230.008,61.644,0.031]}; B reference: {"j":1696,"xyz":[148.051,-132.802,7.83]}.
- RSUs: [[106.241,14.643,7.129],[253.649,-61.255,7],[110.077,121.986,7.243]].
- Nominal ROI target counts (0–60 s, 5 s step): 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 33, 31.
- Nominal opportunity A / B: 6, 10, 12, 11, 3, 0, 0, 0, 3, 5, 5, 5, 2 / 1, 3, 3, 4, 6, 6, 4, 0, 0, 6, 7, 9, 8.
- Distinct directed route sequences: 33; distinct target initial lanes: 20; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[237.788,-150.809,0],"junctions":[1135,1168,475,1191,1082]},{"role":"regional_car2","start_world_xyz":[63.873,59.467,0],"junctions":[1427,1038,103]},{"role":"regional_car3","start_world_xyz":[148.923,-42.808,3.695],"junctions":[1168,475,1794,356,1221,655]}].

### Scene 0022 — southeast ramps and junctions

- ROI center: [135,-125,0]; A reference: {"j":576,"xyz":[82.594,-195.013,-0.022]}; B reference: {"j":1168,"xyz":[152.134,-2.923,0.052]}.
- RSUs: [[228.046,-121.896,7],[14.877,-73.659,7],[224.175,-207.677,7]].
- Nominal ROI target counts (0–60 s, 5 s step): 35, 35, 34, 35, 34, 35, 35, 35, 35, 35, 35, 35, 34.
- Nominal opportunity A / B: 9, 9, 7, 12, 14, 9, 7, 4, 4, 1, 1, 1, 2 / 2, 2, 1, 1, 2, 3, 4, 7, 13, 16, 15, 14, 3.
- Distinct directed route sequences: 35; distinct target initial lanes: 21; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[-1.685,-93.074,0],"junctions":[1682,1469,1654,1736,1205,1082,1221]},{"role":"regional_car2","start_world_xyz":[153.692,-115.786,8],"junctions":[1696,498,1135]},{"role":"regional_car3","start_world_xyz":[55.679,-7.649,0.033],"junctions":[1191,1082,1682,1221,356,1794]}].

### Scene 0023 — southern intersecting flows

- ROI center: [25,-165,0]; A reference: {"j":730,"xyz":[-81.918,-138.156,0.023]}; B reference: {"j":356,"xyz":[83.475,-134.734,7.898]}.
- RSUs: [[-12.777,-50.334,7],[140.732,-33.949,9.028],[-16.721,-214.965,7]].
- Nominal ROI target counts (0–60 s, 5 s step): 36, 35, 35, 35, 36, 36, 36, 36, 36, 36, 36, 36, 35.
- Nominal opportunity A / B: 8, 11, 13, 11, 6, 0, 0, 0, 0, 0, 1, 5, 6 / 1, 0, 2, 0, 0, 0, 6, 11, 12, 17, 16, 17, 12.
- Distinct directed route sequences: 37; distinct target initial lanes: 24; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[152.266,-33.748,2.028],"junctions":[1441,1794,475,1191,1082,1682,1221]},{"role":"regional_car2","start_world_xyz":[129.831,-201.244,0],"junctions":[576,655,1221,1682,1469]},{"role":"regional_car3","start_world_xyz":[56.45,-192.584,0],"junctions":[576,498,1696,1441,1168,475]}].

### Scene 0024 — southwest turning flows

- ROI center: [-90,-100,0]; A reference: {"j":1221,"xyz":[2.887,-136.46,0.021]}; B reference: {"j":1820,"xyz":[-143.075,-2.188,0]}.
- RSUs: [[-132.553,-139.151,7.803],[-67.993,-59.965,6.278],[-71.919,-210.499,7]].
- Nominal ROI target counts (0–60 s, 5 s step): 34, 34, 34, 34, 34, 34, 33, 33, 33, 34, 34, 32, 30.
- Nominal opportunity A / B: 0, 1, 10, 12, 9, 1, 0, 0, 0, 0, 0, 0, 1 / 3, 4, 6, 8, 3, 3, 6, 8, 16, 15, 15, 16, 8.
- Distinct directed route sequences: 33; distinct target initial lanes: 17; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[-2.696,-52.086,0],"junctions":[1682,1469,861,730]},{"role":"regional_car2","start_world_xyz":[-142.129,-109.657,0.769],"junctions":[730,655,576]},{"role":"regional_car3","start_world_xyz":[-4.715,-112.154,0],"junctions":[1682,1469,1654,1736,1205,1082]}].

### Scene 0025 — western-central corridor

- ROI center: [-115,5,0]; A reference: {"j":1901,"xyz":[-137.833,52.892,0]}; B reference: {"j":1469,"xyz":[-12.749,-17.564,0]}.
- RSUs: [[-137.426,-89.761,7.53],[-32.273,123.162,7],[-104.059,-128.863,7.285]].
- Nominal ROI target counts (0–60 s, 5 s step): 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 34, 34, 34.
- Nominal opportunity A / B: 3, 10, 14, 14, 8, 3, 1, 3, 4, 6, 8, 6, 1 / 1, 2, 4, 5, 5, 4, 8, 10, 14, 17, 14, 14, 12.
- Distinct directed route sequences: 37; distinct target initial lanes: 21; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[5.609,-104.897,0],"junctions":[1221,730,1820]},{"role":"regional_car2","start_world_xyz":[-145.489,-37.766,0.017],"junctions":[730,1221,356]},{"role":"regional_car3","start_world_xyz":[-85.189,-118.919,-0.134],"junctions":[861,238,103,1019]}].

### Scene 0026 — central junction network

- ROI center: [0,25,0]; A reference: {"j":238,"xyz":[-80.594,133.795,0.02]}; B reference: {"j":475,"xyz":[78.774,-3.412,0.177]}.
- RSUs: [[-60.327,-7.463,7],[62.346,141.239,7.002],[-68.124,-107.965,6.663]].
- Nominal ROI target counts (0–60 s, 5 s step): 37, 37, 37, 35, 35, 35, 37, 37, 37, 37, 37, 36, 33.
- Nominal opportunity A / B: 13, 15, 13, 14, 14, 5, 3, 2, 0, 0, 0, 0, 0 / 3, 4, 3, 3, 2, 1, 0, 0, 8, 14, 15, 16, 13.
- Distinct directed route sequences: 39; distinct target initial lanes: 23; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[-144.968,-111.935,0.781],"junctions":[1820,1901,1669,238]},{"role":"regional_car2","start_world_xyz":[-1.241,-111.068,0],"junctions":[1682,1469,1654,1736,103]},{"role":"regional_car3","start_world_xyz":[-145.52,23.434,0],"junctions":[1820,730,861]}].

### Scene 0027 — central-southeast handoff

- ROI center: [65,-45,0]; A reference: {"j":1469,"xyz":[-12.749,-17.564,0]}; B reference: {"j":1696,"xyz":[148.051,-132.802,7.83]}.
- RSUs: [[118.24,14.823,7.102],[17.147,-165.671,7],[193.424,69.864,7]].
- Nominal ROI target counts (0–60 s, 5 s step): 36, 36, 36, 36, 36, 36, 36, 36, 36, 35, 36, 36, 36.
- Nominal opportunity A / B: 1, 10, 13, 13, 14, 9, 10, 12, 10, 9, 6, 4, 1 / 6, 6, 5, 2, 2, 2, 2, 7, 12, 14, 15, 15, 13.
- Distinct directed route sequences: 39; distinct target initial lanes: 26; minimum same-lane start station gap: 10 m.
- CAV routes (initial world XYZ and traversed junction IDs): [{"role":"regional_ego","start_world_xyz":[5.338,-93.901,0],"junctions":[1221,730,655]},{"role":"regional_car2","start_world_xyz":[193.396,58.829,0],"junctions":[1038,1427,1352]},{"role":"regional_car3","start_world_xyz":[10.935,-178.829,0],"junctions":[655,576,356,1794,475,1191,1082]}].

## Live acceptance (not yet performed)

1. Resolve all ten scenes and preview the fixed geometry on the actual CARLA server; inspect collisions, map assets, and failed spawns before collecting.
2. Check actual per-frame ROI target count 30–40 and moving target ratio, including early/middle/late spatial occupancy. A fixed map prop is not a spawned traffic actor.
3. Verify both intended opportunity zones have moving targets in the appropriate time windows; inspect actual ground and UAV detections rather than assuming the geometry proxy implies gain.
4. Compare hover and moving UAV using identical ground replay, metric settings and detector; reject unproductive blind zones or excessive stopped traffic.

Reference OpenDRIVE: https://raw.githubusercontent.com/javyduck/ChatScene/main/Scenic/tests/formats/opendrive/maps/CARLA/Town03.xodr
