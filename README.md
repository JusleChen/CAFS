# CAFS-HyperSBL

CAFS 从已标记、以事件为中心的平均脑电波形中，估计皮层电流的峰值位置和空间范围。**临床主入口 [`solve_clinical`](src/free_bisc_hypersbl/clinical.py)** 接收脑电、个体边界元模型（BEM）导场和皮层网格。已有 MNE 对象时可直接调用 `solve_clinical_mne`。

[临床定位](#clinical) · [结果字段](#output) · [MNE 接口](#mne) · [多频 HGA](#hga)

## 安装

在仓库根目录使用 Python 3.11 安装核心包。

```bash
python -m pip install -e .
```

使用 MNE 接口时，安装带可选依赖的版本。

```bash
python -m pip install -e ".[mne]"
```

<a id="clinical"></a>

## 临床定位

### 输入约定

下例中的数组均由调用方提供。设选择的电极数为 `C`，采样点数为 `T`，皮层顶点数为 `V`，三角面数为 `F`。

| 参数 | 形状或单位 | 含义 |
| --- | --- | --- |
| `eeg_v` | `(C, T)`，伏特 | 对齐同一类事件后得到的平均波形，每行一个电极 |
| `fs_hz` | Hz | 波形采样率 |
| `vertices_mm` | `(V, 3)`，毫米 | 与导场一致的皮层顶点坐标 |
| `faces` | `(F, 3)`，整数 | 每行是一个三角面的三个顶点索引，从 0 开始 |
| `bem_lead` | `(C, 3*V)` | 未白化的实值导场，按每个顶点的 X、Y、Z 三列排列 |
| `highpass_hz`、`lowpass_hz` | Hz | 波形已有的有效通带边界，用于选择频带 |

### 调用主入口

```python
from free_bisc_hypersbl import solve_clinical

result = solve_clinical(
    eeg=eeg_v,
    fs_hz=fs_hz,
    vertices_mm=vertices_mm,
    faces=faces,
    leadfield=bem_lead,
    highpass_hz=highpass_hz,
    lowpass_hz=lowpass_hz,
)

peak_vertex = result.location
peak_xyz_mm = result.location_mm
core_area_mm2 = result.source.area_mm2[result.core90_indices].sum()
```

默认情况下，脑电与导场的电极行必须一一对应。两者顺序不同时，同时传入 `eeg_channels` 和 `lead_channels` 两组唯一名称，函数会按照导场的行顺序选取脑电通道。

可选参数 `event_frames=(onset, half_rise, peak)` 表示起始、上升至一半和峰值的帧号，从 1 开始。采样率为 125 Hz 时按 125 Hz 解释帧号，其他采样率按 250 Hz 解释后换算。省略时，函数在波形中央 60% 的区间内寻找全局场功率峰值。

### 计算流程

1. 在去除公共参考的传感器空间内，根据背景窗口估计收缩协方差，对脑电和导场应用同一白化变换。每个可用频带提取三个 DPSS 复频谱快照。
2. 在皮层候选位置构造点源、窄高斯、平顶、宽相干和双模态五种空间形态。用复值 Student-t 模型估计噪声和源强度，在三角面内联合优化连续中心。
3. 固定中心和各频带噪声，匹配同一位置各扩展形态的物理惩罚强度，再用高斯似然估计功率。定位峰值和区域范围分别计算。

<a id="output"></a>

### 读取结果

| `ClinicalResult` 字段 | 含义 |
| --- | --- |
| `location`、`location_mm` | 功率密度峰值的顶点索引及其毫米坐标 |
| `frequencies_hz` | 实际使用的频率，顺序与 `source.second_moment` 的第一维一致 |
| `noise_window`、`event_samples` | 背景窗口和事件采样点，均从 0 开始，窗口不含右端点 |
| `source.native` | 各频带的节点二阶矩归一化后取平均。定位取 `native / area_mm2` 最大的顶点 |
| `source.integral` | 每个频带先按顶点面积校正，再归一化并取平均，用于计算区域 |
| `core90_indices` | 按区域功率密度降序累积，达到总积分功率 90% 的顶点集合 |
| `regions` | 连通区域。每个区域包含顶点索引 `vertices`、代表顶点 `representative` 和描述性强度分数 `confidence_descriptive` |
| `location_region_discordance` | 定位峰值到核心区域的网格路径距离是否超过网格边长中位数 |

区域分数反映相对能量，不表示事件发生概率。输入不匹配或没有可用频带时抛出 `ValueError`。临床拟合未通过收敛检查或没有正定位功率时抛出 `ArithmeticError`。

<a id="mne"></a>

### MNE 接口

`raw` 是只包含目标平均波形的 MNE `Raw` 对象，`forward` 是自由方向的 `Forward` 对象。皮层顶点使用头部坐标系，单位为毫米。接口按坐标匹配导场列，按通道名匹配电极，并读取记录中的采样率和通带。

```python
from free_bisc_hypersbl import solve_clinical_mne

result_mne = solve_clinical_mne(
    raw, forward, vertices_mm, faces, channels=channel_names
)
```

`channel_names` 指定双方共有且未标为坏道的 EEG 通道及其顺序。省略 `channels` 时，接口从可用通道中选取 33 个电极。可用通道少于 33 个时需显式指定通道列表。

<a id="hga"></a>

## 多频 HGA

多频 HGA 根据脑、颅骨和头皮三层界面的球谐表示，逐频率计算复导场。[正演模块](src/free_bisc_hypersbl/forward/geometry.py) 在各界面保持电位和法向电流连续。[CAFS-HGA-TypeII](src/free_bisc_hypersbl/inverse/cafs/solver.py) 将各频带的信号秩从小到大排序，取中间值（偶数个频带取靠左的值）。该值为 0 时输出零图，为 1 时共享五形态模型，大于 1 时逐频带估计定向多源。

沿用上面的脑电和采样参数。此处 `vertices_mm`、`faces` 使用 HGA 头模型对应的皮层网格，`electrodes_mm` 的每一行与 `eeg_v` 的对应通道对齐。顶点、电极和球谐展开中心 `center_mm` 使用同一坐标系，单位均为毫米。

```python
from free_bisc_hypersbl.clinical import prepare_eeg
from free_bisc_hypersbl.forward import build_hga_leadfields
from free_bisc_hypersbl.inverse import solve_cafs_hga

spectrum = prepare_eeg(
    eeg_v, fs_hz, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz
)
fields = build_hga_leadfields(
    vertices_mm,
    electrodes_mm,
    center_mm=center_mm,
    radius_scale_mm=radius_scale_mm,
    log_radius_coefficients=log_radius_coefficients,
    frequencies_hz=spectrum.frequencies_hz,
)
hga = solve_cafs_hga(
    vertices_mm, faces, spectrum.whitener @ fields, spectrum.observations
)
if not hga.qualified:
    raise ArithmeticError("HGA 求解未通过收敛检查")
integrated_power = hga.integral
```

- `log_radius_coefficients` 的形状为 `(3, 169)`，三行依次对应颅骨内面、颅骨外面和头皮外面。各行表示 `log(radius_mm / radius_scale_mm)` 的 0 至 12 阶正交归一实球谐系数，按阶数递增排列，每阶内按 `m = -l, …, l` 排列。负序取复球谐的虚部，正序取实部，非零序乘以 `√2`。
- `fields` 的形状为 `(频带数, C, 3*V)`。频率顺序由 `spectrum.frequencies_hz` 决定。白化矩阵同时完成参考变换，投影后每个频带有 `C-1` 行。
- 已有静态系统矩阵、电极采样矩阵和源项时，可用 [`hga_leadfields(system, receiver, source_rhs, frequencies_hz)`](src/free_bisc_hypersbl/forward/hga.py) 直接生成 `fields`。已有白化导场和同坐标系的频谱快照时，可直接调用 `solve_cafs_hga`。
