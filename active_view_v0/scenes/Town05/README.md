# Town05：15 条基础场景、2 个时序对照与 10 个接力补盲场景

每条以 `scene_XXXX/config/scene.yaml` 注册，和
[`town05_60s.yaml`](../../configs/town05_60s.yaml) 合成运行配置。
同目录的 `brief.yaml` 记录真实路口、Ego/Car2 起点及路线、RSU 杆位、UAV 地面投影和 A/B 车流。
统一 60 s、10 Hz、600 帧。离线采集同时保存 25 个 UAV 候选点，在线模式沿用现有单 UAV 接口。

| 场景 | 已确认布置 |
| --- | --- |
| 0001 | UAV 在 J1126 上方。 |
| 0002 | UAV 在 B 区路口附近，沿用确认图的地面锚点（J1722）。 |
| 0005 | Car2 从 J1427 和 J207 之间出发，朝 J207 行驶。 |
| 0007 | RSU 服务 A 区 J53，UAV 在 B 区 J979 上方。 |
| 0008 | RSU 服务 A 区 J1722，UAV 在 B 区 J979；Car2 在 J838 和 J979 之间，朝 J838 行驶。 |
| 0010–0012 | Ego 和 Car2 走同一路线，起点之间安排两辆同向背景车。 |
| 0016 | 0011 的对照变体：只向上游移动 J720 的 B 组三辆车，让它们更晚进入观测区。 |
| 0017 | 0013 的对照变体：只向上游移动 J2296 的 A 组两辆车，让早段来车在 ROI 内重叠更久。 |

其余点位沿用确认图；所有 Ego 路线不变。A/B 是车流区域和观察窗，路面 RGB 上的 J1/J2
是定位参考，不等同于每条的 A/B。预览和采集使用同一场景配置及 CARLA 原生交通优先级。
0001 的 B 区观察窗改为 44–60 s，仅更新 brief；车辆路线未改。0016 与 0011、0017 与 0013
各自使用同一场景家族和数据划分。基础配置的 Where2comm 评测高度上限为 `+1.0 m`，匹配本批使用的 checkpoint。

## 预览和采集

在 `active_view_v0/` 下运行。使用已有 CARLA 0.9.16 和采集环境；同一个 CARLA
实例先跑预览，再跑采集。

```bash
bash scripts/preview_town05.sh             # 15 条，总览取 0/15/30/45/59.9 s
bash scripts/preview_town05.sh 008 011     # 也可按编号选择
bash scripts/collect_town05_60s.sh          # 15 条，使用现有 25 点采集器
bash scripts/collect_town05_60s.sh 008 011  # 先采两条试验
bash scripts/preview_town05.sh 011 016 013 017     # 先对照预览两个变体
bash scripts/collect_town05_60s.sh 011 016 013 017  # 在同批次采集原版与变体
```

数据根目录由 `ACTIVEVIEW_DATA_ROOT` 设置，脚本默认
`/mnt/disk_4/suyi/datasets/active_view_v1`。预览图在
`Town05/scene_XXXX/preview/<RUN_ID>/global_bev_rgb_annotated_timeline.png`；
采集在 `Town05/grid_60s/<BATCH>/scene_XXXX/`，日志在批次的 `logs/`。
可以设置 `BATCH` 续跑已有批次，脚本跳过已完成的 600 帧；不覆盖未完成目录，
要补采时指定新批次。预览可设置 `RUN_ID`，须使用一个尚未存在的小写编号。

## 验证口径

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python scripts/check_lane_geometry.py /path/to/Town05.xodr --town Town05 --nominal-density
```

几何预检可以确认有向车道、出入口接续、起点间距和 A/B 网格位置。实际通过信号灯、
Car2 跟车覆盖、目标密度，以及加入 Car2 或移动 UAV 带来的漏检恢复，仍须在 CARLA
实采和评测中确认。Town05 暂用同一 split group，避免重叠路线跨训练和测试拆分。
已完成的离线检查见 [验证记录](VALIDATION.md)。

## 接力补盲场景

| 确认稿 | 注册编号 | 对照 | 改动 |
| --- | --- | --- | --- |
| 016 v2 | **0021** | 0016 | 起飞点移到 J359 的 r20 进口上游，保留 J720 已延后的 B 组来车。 |
| 017 v2 | **0022** | 0017 | 起飞点移到 J2296 进口，B 改用 J1292 下游 r16 的对向车流。 |
| 018 | **0018** | 0008 | A 为 J1722 进口，B 为 J979 西侧 r2；保留原 Car2 且改用 J2240 的 RSU 候选杆位。 |
| 019 | **0019** | 0009 | 保留所有原路线和感知布局，仅在 B 加两辆错峰来车，延长 J838 观测窗。 |
| 020 | **0020** | 0012 | 保留 J2014 的 A 组，B 改为 r34 下游连续车流；初始网格无法观测 B 的代表点。 |

0016、0017 原配置仍可独立运行。变体沿用各自原场景的家族和数据划分。
新场景的试采目标为全片 AP50 相对同起点悬停提高 7–8 个百分点；另报 R50、B 区固定
悬停和新增恢复 ID。该目标尚无 CARLA 实测。

```bash
bash scripts/preview_town05.sh 019 020 022 021 018
# 020 若用网格采集，仅是覆盖限制对照。
bash scripts/collect_town05_60s.sh 009 019 017 022 016 021 008 018

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
activeview run --scene Town05/scene_0020 --mode online_realtime --policy hover --run-id hover_0020
activeview run --scene Town05/scene_0020 --mode online_realtime \
  --policy scripts.town05_continuous_probe:b_waypoint --run-id probe_0020
```

第二条在线命令是路径探针：先在 A 悬停，18 秒后请求飞往 B 的检查点，由现有
`online_realtime` 循环限速移动并记录传感器。它验证轨迹和采集，不是自主决策
结果。`online_step` 的位置指令在下一帧直接生效，因此不要用它代替限速连续飞行对照。

## 低收益场景的配对变体（0023–0027）

沿用 0021、0018 的设计：UAV 起点服务 A；随 Ego 路线推进，后段 B 的代表点超出
起点的 80 m 名义射程，但存在可达的 B 观测点。所有新场景沿用原 Ego、Car2、A 组与
非 B 背景车路线、交通优先级、传感器、ROI 与随机种子；仅 0025 另换 RSU 站点。
各变体和原版仍属同一家族、同一数据划分，用同批采集做配对预试验。

| 变体 | 对照 | A → B | 布置变化 |
| --- | --- | --- | --- |
| **0023** | 0001 | J53 → J1126 | 起点由下游移到 J53；重排 J1126 横流。 |
| **0024** | 0004 | J838 → J562 | 从 r43 的 J838 近侧起飞；J562 改为错峰来车。 |
| **0025** | 0007 | J53 → J979 | UAV 从 J53 起飞，RSU 改在 J1882；后段车流分批进入 J979。 |
| **0026** | 0014 | J2062 → r29 | 保持起飞点，B 移到 J2086 以后的 r29；安排双向车流。 |
| **0027** | 0015 | J838 → r24 | 保持起飞点，B 移到 J1930 之后的 r24 外弧；核查桥体遮挡和目标是否同层。 |

在 `active_view_v0/` 内，启动 CARLA 后运行：

```bash
bash scripts/preview_town05.sh 023 024 025 026 027
bash scripts/collect_town05_60s.sh 001 023 004 024 007 025 014 026 015 027
```

全片主指标是相对同起点 `center_fixed` 的 AP50，开发目标为 +7–8 个百分点。
同时报 R50、相对 `best_fixed` 的差值，以及 A/B 两段实际补回的目标 ID。先验证
地面代理是否确实漏检 B；目标超出 UAV 起点射程，并不意味着地面代理也看不到。
Where2comm 仍使用共享配置的 `detector_lidar_range: [-140.8, -40.0, -3.0, 140.8, 40.0, 1.0]`。

五个 scene.yaml 共用 configs/town05_fixed_grid_base.yaml；每个场景文件只覆盖 A/B/C 目标车辆路线与 CARLA seed，公共 ROI、CAV、RSU、传感器和评价配置集中维护。

## 固定世界坐标区域巡逻场景（0028–0032）

新增五条 fixed_grid 场景，使用同一 300 × 300 m 世界坐标评价区域，3 CAV、3 RSU、1 UAV，60 秒 / 10 Hz / 600 帧。它们与前面 Ego-centric 场景独立，不改变 0001–0027 的配置。

| Scene | A / J838 | B / J1722 | C / J2086 | 目标车辆数 | 交通变体 |
|---|---:|---:|---:|---:|---|
| 0028 | 6 | 6 | 6 | 18 | 均衡三区域 |
| 0029 | 8 | 5 | 5 | 18 | A 区密集 |
| 0030 | 5 | 8 | 5 | 18 | B 区密集 |
| 0031 | 5 | 5 | 8 | 18 | C 区密集 |
| 0032 | 8 | 8 | 8 | 24 | 三区域高密度重叠 |

三个目标区的计划到达时间窗分别为 A 6–15 s、B 22–39 s、C 31–55 s。CAV 路线为：

- Ego：J396 → J53 → J1126 → J1292（复用 scene_0001 已有路线子序列）
- CAV-1：J396 → J838 → J562 → J1722
- CAV-2：J1292 → J1574 → J2086

配置通过 route_junctions 声明有序路口约束。采集前必须连接 CARLA 0.9.16 Town05，由 resolve_junction_route() 在实际地图上解析连续 Driving waypoints；实际 road/lane/s 段保存在 metadata.json 的 scenario.routes.*.lane_segments 中。不能把 junction chain 本身当作已经通过 OpenDRIVE 检查。

### 预检与采集

在 active_view_v0 仓库根目录、CARLA Town05 已加载时：

```bash
python scripts/check_fixed_grid_scenes.py \
  --host 127.0.0.1 \
  --port 2000 \
  --output reports/fixed_grid_preflight.json

# 五条场景各做 10 秒冒烟采集（每条 100 帧）
BATCH="smoke_$(date +%Y%m%d_%H%M%S)"
for n in 0028 0029 0030 0031 0032; do
  python -m active_view_v0.regional_collector \
    --scene "Town05/scene_${n}" \
    --batch "$BATCH" \
    --duration-s 10 \
    --overwrite
done

# 五条场景完整采集（每条 600 帧）
BATCH="$(date +%Y%m%d_%H%M%S)"
for n in 0028 0029 0030 0031 0032; do
  python -m active_view_v0.regional_collector \
    --scene "Town05/scene_${n}" \
    --batch "$BATCH"
done
```

预检应检查有向路线顺序、最小 9 m 起点间距、传感器位置和 600 帧时钟。10 秒冒烟采集只检查生成/传感器/写盘，不用于判断 B/C 目标窗或完整 GT 密度。正式 60 秒采集后检查每条 collection_status.json、dataset_health.json 和 600 个 frame 记录。

固定区目标车的 nominal waypoint 可能位于道路起点或与静态场景碰撞；不能把 OpenDRIVE 路线连通等同于实际可生成。采集尝试原始点、原车道上游点及同一已解析路线的前向非路口点（最多 48 m，不能跳过目标路口，需保留最短路线长度）。同向同车道的目标车起点与已存在车辆至少相距 9 m；相邻车道由 CARLA 实际碰撞检测决定是否可生成。实际偏移与生成高度记录在 metadata.json 中。10 秒实采用于验证 Actor 生成；几何预检本身不证明物理可生成。修正起点可能改变原定 A/B/C 到达时间，完整采集后必须核对实际时序。

## 固定区域高密度遮挡场景 v2（0033–0037）

0028–0032 保留为第一版采集记录，不覆盖其配置或数据。第二版注册为 0033–0037，使用同一固定 300 × 300 m ROI、3 CAV、3 RSU、1 UAV；60 s / 10 Hz / 600 帧。每个场景共配置 42 辆 GT 计分车辆（36 辆乘用车 + 6 辆 HGV），0037 配置 48 辆（42 辆乘用车 + 6 辆 HGV）；每个目标区、每个 approach 各有一辆移动 HGV 遮挡车。HGV 既计入评价 GT，也完整保存在 `ground_actors`，因此 open-loop 能同时复现遮挡和遮挡车自身的检测标签。

| Scene | A / J838 | B / J1722 | C / J2086 | GT 计分车辆 | 其中乘用车目标 | HGV 遮挡车 | 设计 |
|---|---:|---:|---:|---:|---:|---:|---|
| 0033 | 14 | 14 | 14 | 42 | 36 | 6 | 均衡三区域 |
| 0034 | 18 | 12 | 12 | 42 | 36 | 6 | A 区密集 |
| 0035 | 12 | 18 | 12 | 42 | 36 | 6 | B 区密集 |
| 0036 | 12 | 12 | 18 | 42 | 36 | 6 | C 区密集 |
| 0037 | 16 | 16 | 16 | 48 | 42 | 6 | 三区域高密度重叠 |

车辆分布在两个有向 approach 上，同车道起点间隔按 12 m 设计，以避免 2 m waypoint 离散化后落到 9 m 生成间距门槛以下；全部按真实 OpenDRIVE 路线行驶，不使用 teleport 或运行中脚本生成。每个目标区的车辆总数包含 2 辆 HGV 和其后的乘用车队；HGV 前置约 15 m，真实制造移动遮挡。**HGV 仍计入 GT**，避免检测器识别出遮挡车却被错误记为 false positive；只有 3 台感知 CAV 被 `scoring.ignore_roles` 排除。

| 目标区 | Junction | 目标车速度 | 起点距路口 | 预计到达窗口 | HGV 起点距路口 |
|---|---:|---:|---:|---:|---:|
| A | 838 | 7 m/s | 30–126 m | 4–19 s | 15 m |
| B | 1722 | 5 m/s | 110–206 m | 22–42 s | 95 m |
| C | 2086 | 5 m/s | 155–251 m | 31–51 s | 140 m |

密度验收改为每帧 30–40 个 GT，至少 80% 帧落入区间，中位数 32–40。按第一版实测占用比例线性外推，42 辆目标车的均值约 32–34，48 辆约 38.5；这只是选车数量的设计估算，不能替代真实预览和实采统计。

### 先预览，暂不采集

已有 `activeview preview` 接口已扩展为 fixed-grid-aware：显示准确的 300 × 300 m 固定 ROI、3 个 RSU、中央 UAV 初始网格、A/B/C 路口、3 条 CAV 路线、HGV 遮挡车路线，以及 7 个时间点的车辆位置。它仍然调用原来的 `dataset_cli preview` / `regional_preview.preview`，没有新增另一套预览程序。

在 CARLA Town05 已加载的服务器上：

```bash
cd /mnt/disk_4/suyi/V2x_dataset_runtime/active_view_v0
git pull --ff-only origin feat/open-loop-ground-replay
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"

export ACTIVEVIEW_DATA_ROOT=/mnt/disk_4/suyi/datasets/active_view_v1
export ACTIVEVIEW_CARLA_HOST=127.0.0.1
export ACTIVEVIEW_CARLA_PORT=2100
export ACTIVEVIEW_TM_PORT=8001

python scripts/check_fixed_grid_scenes.py \
  --host 127.0.0.1 --port 2100 \
  --output reports/fixed_grid_dense_preflight.json

export RUN_ID="dense_preview_$(date +%Y%m%d_%H%M%S)"
bash scripts/preview_town05.sh 033 034 035 036 037
```

预览结果位于：

```
$ACTIVEVIEW_DATA_ROOT/Town05/scene_0033/preview/$RUN_ID/
...
$ACTIVEVIEW_DATA_ROOT/Town05/scene_0037/preview/$RUN_ID/
```

检查每个目录的 `global_bev_annotated_timeline.png`、`global_bev_sensor_ranges_timeline.png`、`global_bev_rgb_annotated_timeline.png`、`scene_metadata.json` 和 `preview_motion_report.txt`。重点验收 A/B/C 在世界坐标中的象限位置是否相邻、HGV 是否在目标车队前方、车队是否按预期依次进入三个区域，以及 CAV/RSU 是否存在可由 UAV 视角恢复的遮挡。

**此阶段只运行 preflight 和 preview，不要执行采集命令。** 先根据预览图确认象限关系和车辆流，再决定是否微调路线、车速、起点距离及 HGV 位置。
