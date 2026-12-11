# PhaseTiering v3: 面向 LLM Agent 沙箱的高密度零 OOM 内存冷热分层与动态伸缩系统

**PhaseTiering v3** 是面向云原生 LLM Agent 沙箱（Cloud Hypervisor / KVM）的新一代宿主机侧内存超售与阶段感知分层系统。系统严格运行于 **纯场景 A（Host DRAM + Host `zswap` + Host NVMe Swap，零 CXL 扩展内存、零激进 Guest Balloon 缩容、零 Guest Swap）**，通过 `v3.1 → v3.5` 五阶段增量架构重构，系统性解决了传统方案中 **Guest OS 不可回收地板高、盲回收误踢热页、未知突发撞车 OOM、控制面 $O(N)$ 内存与 SSH 通信膨胀、以及高密台数物理墙** 等五大瓶颈。

---

## 一、核心架构与演进闭环（`v2.2 → v3.5`）

```text
+-----------------------------------------------------------------------------------+
|  Single-Process Unified Host Control Plane (src/host/pt_v35_daemon.py)            |
|  • 1 epoll event loop (no SSH / no TAP / no dnsmasq, 34 MiB @ 14 VMs, ~3-5% CPU)  |
|  • 1 read-only shared FrozenProfile v1.6.3 (28 ms load, 100.000% bit-exact)       |
|  • Pressure-Aware Three-State Controller: ACTIVE / WARM-WAIT / COLD-PARKED        |
|  • Deterministic Zero-OOM Guard: Dual-Watermark B_high + Gated-PSI + vm.pause     |
+----------------------+------------------------------------+-----------------------+
                       | AF_VSOCK:9753 (p50 = 52.2 us)      | cgroup v2 + process_madvise
                       v                                    v
+----------------------------------------+   +--------------------------------------+
|  Guest Sandboxes (N x Cloud Hypervisor)|   |  Host Transparent Memory Tiering     |
|  • Fixed ample logical RAM (no shrink) |   |  • Parent cgroup: B_max / B_high     |
|  • free_page_reporting=on              |   |  • Host DRAM (NUMA 1, 0.0 MiB CXL)   |
|  • pt_v34_guest_agent (static C):      |   |  • Host zswap (zstd, ~4.6x ratio)    |
|    EV START/END, SCAN (mode-7 hot/cold |   |  • Host NVMe SSD Swap (cold park    |
|    GPA hints), DIAG, RUN/DONE, POWEROFF|   |    floor 13–32 MiB/VM, 1.2 ms wake)  |
+----------------------------------------+   +--------------------------------------+
```

### 五阶段实机量化演进总表（全场景 A，`0.0 MiB` CXL）

| 里程碑 | 解决的核心问题 | 关键机制增量 | 核心实机量化结果 | 完整报告 |
| :--- | :--- | :--- | :--- | :--- |
| **旧基线 `v2.2`** | （历史参照） | Guest Balloon 硬缩容 + Guest Swap + 每台 3 进程 + SSH | 6 GiB 池 `Go-763` 卡死在第 9 台（`8×` 墙）；单台 `WAIT` 地板 `~384 MiB`；14 台控制面占用 `1.82–2.19 GiB`（峰 `3.68 GiB`）；无法理论兜底零 OOM | — |
| **v3.1** | Guest 内核压不下去、Balloon 致 Guest Panic、Host 禁 Swap 裸奔 | 关闭激进 Balloon，Guest 保持固定逻辑内存；切换 Host `zswap` + Host NVMe Swap 透明分层 | Guest OOM 归零；单台 `WAIT` 地板压至 **`15.84 MiB`**（`-96%`）；`6 GiB` 破 8 台墙至 `10` 台；`Pydicom p99` 退化从 `+122%` 降至 `+8.7%` | [v3.1 报告](docs/v3.1_host_tiering/实验报告.md) |
| **v3.2** | Host 缺少 Guest 页面语义，盲回收误踢热核（RWR 80.7%） | 复用 v1.5.2 mode-7 跨调用重访打分，透传热/冷 GPA 区间 + Host `GPA→HVA` + `process_madvise(MADV_PAGEOUT)` | 确立全生命周期 **ALTS** 评测口径；换入/refault 显著下降，有效降低盲回收浪费并改善重峰值 `p99` | [v3.2 报告](docs/v3.2_semantic_hinting/实验报告.md) |
| **v3.3** | 未知峰值随时同步撞车导致不可预测 OOM | 内核 `memory.high` 同步拦截双水位防线 + 门控 PSI + Cloud Hypervisor `vm.pause` 无损微暂停错峰 | 4-VM/8-vCPU 同步撞车过冲仅 `+1.89 MiB`；无预测器对抗压测（`2× Pydicom` 4.4G 零错峰撞车）**3/3 轮 0 OOM**，`high_events -64.7%`，高优 `p99 -40.3%` 且被暂停低优实例亦获 `-12.7%~-24.1%` 帕累托改善 | [v3.3 报告](docs/v3.3_zero_oom/实验报告.md) |
| **v3.4** | 控制面 $O(N)$ 内存膨胀（`1.82 GiB`）与 `250 ms` SSH 通信瓶颈 | 1 个单进程 `epoll` 守护进程 + 共享只读 `v1.6.3` 模型 + 原生 `virtio-vsock` 多路复用（零 SSH/TAP/`dnsmasq`） | 14 台控制面降至 **`34.0 MiB`**（稳态降 **`53.6×–64.5×`**、峰值降 **`106×`**）；`8,346/8,346` 预测 **100.000% 比特零误差**；`vsock` 通信 `p50 = 52.2 µs`（快 `4,330×`）；4 机启动快 `3.67×` | [v3.4 报告](docs/v3.4_unified_control/实验报告.md) |
| **v3.5** | 两态热核驻留制约超高密上限与启动尖峰 | 压力感知三态（`ACTIVE / WARM-WAIT / COLD-PARKED`）+ 波次错峰启动 + Swap 余量护栏 | 高密 `32×`（16× `Go-763` @ `3 GiB`）三态全面 **Pareto 占优**（`p99 -12.6%`、微暂停时长 `-76.2%`）；**`6 GiB` 池 `Go-763` 击穿旧 8 台墙至 `24` 台（`3.0×` 密度、`0` OOM、`0` `high_events`、E2E 仅 `+0.74%`）**；55-SWE 多语言重峰值 10 s 突发 `12-VM` **3/3 轮 0 OOM / 0 `high_events`**、`16-VM`（`16×` 名义 / `2.56×` 真实整机峰）全通过 | [v3.5 报告](docs/v3.5_three_state_density/实验报告.md) |

---

## 二、仓库目录结构

```text
PhaseTiering-v3/
├── README.md                          # 本文档：架构总览、五阶段数据与复现指南
├── Makefile                           # 一键编译全部 C 原生组件（build/）
├── requirements.txt                   # 极简运行时依赖（仅 numpy，零 sklearn/scipy/pandas）
├── kernel/
│   ├── vsock.config.fragment          # 客户机内核 virtio-vsock 最小 Kconfig 增量（保持 vermagic 兼容）
│   └── build_guest_vsock_kernel.sh    # 45 秒 LLVM=-18 目录外编译脚本（产出 vmlinux-v34-vsock.bin）
├── src/
│   ├── host/
│   │   ├── pt_v35_daemon.py           # [主系统] v3.5 单进程统一控制面 + 三态驻留 + 零 OOM 治理 + 波次启动
│   │   ├── pt_v34_daemon.py           # [底座] v3.4 单进程 epoll + virtio-vsock 多路复用与语义回收原语
│   │   ├── fd_limits.py               # 启动前文件描述符用量估算、RLIMIT_NOFILE 自动提限与生效软上限校验
│   │   ├── host_pressure.py           # 宿主级内存/Swap/PSI 压力融合、闭环放行准入、AIMD 并发治理与主循环看门狗
│   │   ├── pt_v34_shared_predictor.py # 共享只读 FrozenProfile v1.6.3 加载器（懒隔离离线依赖）
│   │   └── libhost_pm.c               # 宿主机 GPA->HVA pagemap 翻译与 process_madvise(MADV_PAGEOUT) 库
│   ├── guest/
│   │   ├── pt_v34_guest_agent.c       # [主代理] 静态 C AF_VSOCK:9753 客户机代理（零 SSH 全功能复用）
│   │   ├── build_v34_vsock_base_image.py # 零 SSH 自动启动 qcow2 基础镜像制作脚本（1.34s 冷启动）
│   │   ├── pt_v32_guest_agent.c       # v3.2 跨调用语义 GPA 扫描代理（历史复现）
│   │   └── v33_burst.c                # v3.3 同步突发内存注入压测程序
│   └── predictor_v163/                # 随仓内嵌的冻结 v1.6.3 纯 Python 推理模块 + SHA-256 校验缓存 (.npz)
├── experiments/                       # v3.1 → v3.5 全套独立微基准、配对消融与高密扫档脚本
│   ├── v3.1_host_tiering/
│   ├── v3.2_semantic_hinting/
│   ├── v3.3_zero_oom/
│   ├── v3.4_unified_control/
│   └── v3.5_three_state_density/
├── results/                           # v3.1 → v3.5 全部原始实测 JSON 汇总与时间序列
│   ├── v3.1/ .. v3.5/
└── docs/                              # v3.1 → v3.5 全部实验协议与实机实验报告
    ├── v3.1_host_tiering/ .. v3.5_three_state_density/
```

---

## 三、快速构建与复现指南

### 1. 编译原生 C 组件与验证预测器底座

```bash
# 编译 libhost_pm.so、pt_v34_guest_agent、pt_v32_guest_agent、v33_burst 到 build/
make all

# 验证全仓 Python 语法与共享只读 v1.6.3 模型热加载（无需 sklearn/scipy/pandas）
make check
python3 -c "
import sys; sys.path.insert(0, 'src/host')
from pt_v34_shared_predictor import load_shared_v163_profile
prof, info = load_shared_v163_profile(use_cache=True)
print('Loaded:', prof.version, info)
"
```

### 2. 编译 `virtio-vsock` 客户机内核（~45 秒）

为保持仓库轻量，70 MiB 的编译产物 `vmlinux-v34-vsock.bin` 未入库，可通过脚本在目录外一键复现（要求宿主机安装 `clang-18`/`lld-18` 与 `linux-6.10-demeter` 源码）：

```bash
LINUX_SRC=/path/to/sosp25-demeter/linux \
BASE_CONFIG=/path/to/sosp25-demeter/build/demeter/.config \
./kernel/build_guest_vsock_kernel.sh
# 产出：build/vmlinux-v34-vsock.bin
```

### 3. 构建零 SSH 客户机基础镜像与运行 v3.5 高密实验

```bash
# 制作不可变零 SSH qcow2 基础镜像（注入 build/pt_v34_guest_agent，单机 1.34s 自动就绪）
sudo python3 src/guest/build_v34_vsock_base_image.py

# 运行 v3.5 实验矩阵（需 root 权限配置 cgroup v2 与 Host zswap）
# 可选矩阵: exp2_ablation_go763 | exp2_ablation_mixed | exp3_go763_6g_sweep | exp4_swe55_6g_burst
sudo python3 experiments/v3.5_three_state_density/run_v35_matrix.py --matrix exp3_go763_6g_sweep
```

### 4. 关键环境变量覆盖

`src/host/pt_v34_daemon.py` 与 `pt_v35_daemon.py` 支持通过环境变量适配不同测试机路径：
- `PHASETIERING_KERNEL`：客户机 `vmlinux` 内核路径（默认优先 `build/vmlinux-v34-vsock.bin`）
- `PHASETIERING_CH_BIN`：Cloud Hypervisor 可执行文件路径
- `PHASETIERING_ROOT_QCOW2`：零 SSH 客户机基础镜像路径
- `PHASETIERING_WORK_BASE`：临时槽位磁盘与 socket 运行目录（默认 `/var/tmp/geerties-pt-v35`）
- `PHASETIERING_V35_OUT`：实验 JSON 输出目录（默认 `results/v3.5`）
- `PHASETIERING_LIMIT_NOFILE`：启动前尝试提升并校验的目标文件描述符软上限（默认 `65536`；也可通过 `--limit-nofile` 指定）
- `PHASETIERING_AUTO_RAISE_NOFILE`：设为 `0` 时仅校验当前实际生效的 `RLIMIT_NOFILE` 而不自动调用 `setrlimit`（默认 `1`）

---

## 四、硬件与内核环境要求

- **宿主机内核**：Linux `6.10+`（cgroup v2、KVM/EPT、`zswap` + `zstd`、`process_madvise(MADV_PAGEOUT)`）
- **VMM**：Cloud Hypervisor（支持 `--balloon free_page_reporting=on`、`--vsock` 与 HTTP `vm.pause` / `vm.resume` API）
- **慢层介质**：宿主机本地 NVMe SSD Swap（生产建议 Swap 容量显著大于 DRAM 池以充分释放 `COLD-PARKED` 超售倍率；千台级高密建议预留 ≥ `0.5 GiB/VM` 有效 Swap 余量，启动前会输出宿主内存/Swap 余量预检提示）
- **文件描述符上限（高并发必填）**：控制面为每台活跃虚拟机持久持有 `3` 个 FD（`vsock` 连接、`/proc/<pid>/pagemap`、`pidfd`；父进程在拉起 VMM 后立即关闭 `vm.log` 句柄）。systemd 服务或受限容器默认 `1024` 软上限会在 ~250–330 台并发时触发 `pidfd_open()` `Errno 24 (EMFILE)`，建议在服务单元显式配置 `LimitNOFILE=65536`（或 `ulimit -n 65536`）。控制面启动前会自动按目标并发估算描述符需求、尝试提升 `RLIMIT_NOFILE` 并复核实际生效软上限；若受硬上限或权限限制无法满足，将直接中止并报告所需最小/推荐上限（也可通过 `python3 src/host/fd_limits.py --n-vms 330` 独立预检）。
- **千台级高密与 `memory.max/high=max` 部署**：`pt_v35_daemon.py` 支持 `--pool-mib 0 --high-mib 0 --swap-max-mib 0`（对应 cgroup `max`）及 `--vm-cpus` / `--allow-cpu-oversub`。控制面通过 `host_pressure.py` 融合宿主 `/proc/meminfo`（无界模式下在可用内存降至 `25%` 即提前触发冷停泊深回收，安全底线 `5%`）与 `/proc/pressure/{memory,io,cpu}` 实时信号，即使 `stagger_s=0` 也会基于 AIMD 活跃并发窗口（`--min-active-vms` / `--max-active-vms`）、内存/Swap 余量与 PSI 实施闭环放行准入；微暂停受全局并发上限（`--max-paused-vms`）、单次时长上限（`--max-pause-slice-s`，到期无条件恢复）与单步累计预算（`--max-step-pause-s`，默认 `30s`）严格约束并记录逐步骤 `pause_events` 时间戳。主 `epoll` 线程全程零同步 `memory.stat`/`cpu.stat`/`numa_maps`/`pagemap`/HTTP API 阻塞，并配备独立 `ControllerWatchdog`（`--watchdog-stall-s`，默认 `10s`）在主循环卡顿时自动输出实时 Python 调用栈、内核 `wchan` 与 Memory/IO/CPU PSI 归因。
