# YOLOv2-tiny NPU 推理实现（V833 / sun8iw19p1）

基于全志官方 NPU 用户态库 `libawipubsp.a` 的 YOLOv2-tiny 端侧推理实现，在 V833（sun8iw19p1）平台上完成 416×416 输入、9 层卷积网络的全部 NPU 计算，支持 BMP 图片推理与检测框绘制。

## 目录结构

```
yolo2tiny_v833/
├── Makefile               # 独立编译（include/lib 均在项目目录内；all=全部+脚本入库 bin/）
├── bin/                   # make all 输出目录：nna_yolov2tiny / nna_bench / axp_vcore / *.sh
├── src/
│   ├── nna_yolov2tiny.cpp     # 主程序：NPU 推理驱动 + CPU 解码/NMS/画框
│   ├── nna_bench.cpp          # 推理测速：循环跑 9 层 NPU 算子链，无后处理
│   ├── yolo_cpu_ops.h         # 特征图 [g][y][x][8] 布局读取辅助
│   ├── yolo_weights.h         # 量化权重/偏置/prelu（布局 [ocg][ic_chunk][ky][kx][o][i]）
│   ├── yolo_image.h           # 内置合成测试图（416x416 RGB）
│   └── make_image.py          # 合成测试图 → yolo_image.h
├── include/               # NPU 接口头文件（hw_adaptor.h, ipu_runtime.h, ipu_types.h）
├── lib/                   # 官方静态库 libawipubsp.a
├── models/yolov2-tiny.weights   # 原始 darknet 权重（转换脚本输入）
├── test_images/           # 测试 BMP：bus / cats / zidane / cat / mg1
└── scripts/               # convert_weights.py / axp_vcore.c / setcpu.sh / sweep_oc.sh
```

## 软件架构

```
┌────────────────────────────────────────────────────────┐
│  主程序 nna_yolov2tiny.cpp                              │
│                                                        │
│  输入：BMP 读取 → 缩放 416×416 → 量化(q=round(rgb·128/255))│
│        → 打包 [y][x][8] 特征 → DMA 内存（ION）            │
│                                                        │
│  推理：9 层 NPU 算子链（官方 libawipubsp.a）：            │
│    conv1+pool → conv2+pool → ... → conv6+pool →         │
│    conv7 → conv8 → conv9(1×1, 432ch)                    │
│    每层：aw_ai_conv_program → [aw_ai_pool_program]       │
│          → readl_sig() 轮询 → aw_ai_op_completion       │
│          → hw_reset()                                   │
│                                                        │
│  输出：conv9 → CPU 解码（sigmoid/exp/anchors）→ NMS      │
│        → 原图分辨率画框 → 保存 BMP                       │
└────────────────────────────────────────────────────────┘
```

## 推理流水线

```
416×416×3(RGB)
  → conv1 (3×3×16) + maxpool 2×2 → 208×208×16
  → conv2 (3×3×32) + maxpool 2×2 → 104×104×32
  → conv3 (3×3×64) + maxpool 2×2 →  52×52×64
  → conv4 (3×3×128) + maxpool 2×2 → 26×26×128
  → conv5 (3×3×256) + maxpool 2×2 → 13×13×256
  → conv6 (3×3×512) + maxpool 1×1(2×2 stride1 pad) → 13×13×512
  → conv7 (3×3×1024) → conv8 (3×3×512) → conv9 (1×1×425)
  → decode → NMS → 画框
```

特征图在 DMA（ION 内存）中按 `[通道组g][y][x][8]` 布局存放；权重按 `[ocg][ic_chunk(≤32)][ky][kx][o][i_in_chunk]` 布局打包。

## 编译

```bash
make                 # make all：编译全部二进制 + 拷入脚本，统一输出到 bin/
make bench           # 只编译 nna_bench
make clean           # 清理所有目标与中间文件
make distclean       # 连 bin/ 整个删掉
```

- 工具链默认指向 musl 交叉编译器（`arm-openwrt-linux-muslgnueabi-g++` / `-gcc`），可用 `CC=...` 覆盖。
- 链接方式：`libawipubsp.a` 静态链接；C 运行时动态链接（依赖板端 musl 库）；权重数据编译期内嵌，运行无需权重文件。
- `make all` 输出到 `bin/`：`nna_yolov2tiny`、`nna_bench`、`axp_vcore`（AXP2101 电压工具，gcc 编译）、`setcpu.sh`、`sweep_oc.sh`——整个 `bin/` 目录可直接推送到板子。

## 板端运行

```bash
# 推送到板子
adb push bin/nna_yolov2tiny /tmp/awtest/
adb push test_images/xxx.bmp /tmp/awtest/
adb shell chmod 755 /tmp/awtest/nna_yolov2tiny

# 推理并画框（24 位未压缩 BMP，自动缩放 416×416；框按原图尺寸画）
cd /tmp/awtest
./nna_yolov2tiny input.bmp output.bmp 0.5    # 阈值可选，默认 0.25

# 无参数：跑内置合成图，输出 out.bmp
./nna_yolov2tiny

# 调试模式
./nna_yolov2tiny dump <file>          # conv9 输出
./nna_yolov2tiny dumpall <dir>        # 9 层特征全部 dump
```

PC 端将 jpg/png 转成 24 位 BMP：`python3 -c "from PIL import Image; Image.open('a.jpg').convert('RGB').save('a.bmp','BMP')"`

## 推理性能基准（nna_bench）

`nna_bench` 循环执行完整 9 层 NPU 算子链（conv1+pool … conv9），**不进行任何后处理**（无 decode / NMS / 画框 / BMP 读写），输入为内置 416×416 合成图，用于测量纯推理耗时。

```bash
# 推送到板子
adb push bin/nna_bench /tmp/awtest/
adb shell chmod 755 /tmp/awtest/nna_bench

cd /tmp/awtest
./nna_bench               # 默认 100 轮，只输出汇总
./nna_bench 50            # 指定轮数（如 50 轮）
./nna_bench 10 -v         # -v：打印每轮与每层耗时
./nna_bench 10 -div 1     # 分频=1（1200 MHz）跑 10 轮，结束自动恢复
./nna_bench 10 -div 1 -keep   # 保持 1200 MHz 不恢复
./nna_bench 10 -nocache   # 关闭 conv1 输入缓存（对比打包开销）
./nna_bench 100 -op 7     # 只循环跑 conv7（单算子测算力峰值）
./nna_bench 100 -op 8     # 只循环跑 conv8
./nna_bench 10 -mux 5 -div 1     # NNA 切 pll_cpu 源，div=1（NNA=CPU 频率）
./nna_bench 10 -plln 49 -div 1 -mux 1  # periph0x2 提频到 1200M，NNA=1200M
```

输出说明：

- **每轮总耗时**：整条推理链路（输入打包 + strip 搬运 + 所有 NPU 算子 + 轮询等待）
- **NPU 纯耗时**：`run_op` 内从 `aw_ai_conv_program` 提交完成到 `readl_sig()` 读到完成信号的累计时间——即**从数据提交给 NPU 到计算完成**的实际计算时间（权重/偏置/prelu 在 main 中已一次性上传，program 仅写描述符启动 NPU）。默认汇总打印 avg/min/max，`-v` 打印每轮明细。**该值用于推算实际算力**（整网 MACs ÷ 纯耗时）
- **throughput**：`1000 / 平均每轮耗时`（fps）
- **`-op <1..9>` 单算子模式**：warm-up 先跑完整链路准备各层输入，之后每轮只循环执行指定层。`-op 7` 可测纯大算子峰值算力（conv7 无补零、无分片、非带宽瓶颈）。`-op 4~9` 为纯 NPU 单算子；`-op 1~3` 含分片与输入打包开销，非纯计算。汇总额外打印该层 MACs 与实际 GMAC/s / GOPS

CPU 侧开销优化：

- **conv1 输入缓存（默认开）**：输入是固定内置图，第一轮打包整幅后缓存，后续轮只做行段切片（省掉每轮 16 次 RGB→int8 量化打包，约 15~20 ms/轮）。用 `-nocache` 关闭以对比打包开销。
- **轮询等待**：`readl_sig()` 先忙轮询 ~20µs 再退化为 `usleep(5)`，减少短算子（conv1 tile / conv9）的固定 sleep 延迟。

> 注：严格意义的流水线（CPU 打包与 NPU 计算并行）受库的同步 API 限制不可实现——`aw_ai_op_completion` 阻塞等待、`hw_reset` 须在完成后调用、NPU 同一时刻只执行一个 op。以上优化等效于把重复打包和等待延迟从每轮耗时中剥离。

### NNA 频率

程序启动后通过 `/dev/mem` 读取 CCU 寄存器打印**最终时钟状态**（配置全部应用后统一输出三行，无中间过程）：

```
PLL: cpu=1200M periph0x2=1200M periph0=372M        ← 橙色：三个关键 PLL 实时频率
NNA source: pll_cpu 1200 MHz                         ← 绿色：当前 source
NNA clock:  1200 MHz (div=1)                         ← 绿色：NNA 实际频率 = source/div
```

- 三个 PLL 频率均由 `read_pll_freq_mhz()` **从寄存器实时计算**（数据手册 §3.3.5 公式 + sun8iw19p1 驱动位域，非查表）：
  - `periph0x2` = `24×(N+1)/((D1+1)·(D2+1))`（PLL_PERIPH0 @0x0020，N=bits[15:8]）
  - `cpu` = `24×(N+1)/P`（PLL_CPU @0x0000，P=bits[17:16]）
- `-div <1..32>` 改写 M 分频（`NNA_CFG` bits[4:0]，FACTOR_M+1）：**NNA = source ÷ div**
- `-mux <0..6>` 切换 NNA 父钟：0=periph0(1X) 1=periph0x2 2=uni(1X) 3=uni(2X) 4=video0(4X) 5=pll_cpu 6=csi
- `-plln <N>` 直接改 `PLL_PERIPH0` 的 N 因子（bits[15:8]）：`-plln 49` → periph0x2=1200M，`-plln 30` → 744M（默认）。**必须在 `hw_init()` 之后应用**——反汇编证实 `libawipubsp.a` 的 `ipu_open_clock` 每次初始化都把 `PLL_PERIPH0` 硬写为 `0xA8001E00`（N=30 → 744M），`-plln` 在库写完后再覆盖 N，才能生效
- 改频须在 NNA 空闲时进行（benchmark 在 `hw_init` 后、推理前改，推理后恢复）；`-keep` 可保留修改

### 板端实测（V833，计时口径：`conv_program` 提交完成 → `readl_sig()` 完成信号）

默认状态（`PLL_PERIPH0=0xA8001E00` → periph0x2=744M，NNA_CFG div=2 → NNA 实际 **372 MHz**，conv1 输入缓存开）：

| 项 | 值 |
|---|---|
| 每轮 NPU 纯计算 | ≈ 41.5 ms |
| 每轮总耗时（avg） | ≈ 79.3 ms |
| 吞吐 | ≈ 12.6 fps |
| 整网实际算力 | ≈ 68 GMAC/s ≈ 136 GOPS |

1200 MHz（`-plln 49 -div 1 -mux 1` 或 `-mux 5 -div 1` + CPU 1200M）：

| 项 | 值 |
|---|---|
| 每轮 NPU 纯计算（conv7 单层） | ≈ **2.66 ms**（599 GOPS） |
| 整网 | 22.3 ms（≈251 GOPS，0.25 TOPS） |

> 注意：默认状态实际是 **372 MHz**（periph0x2=744M ÷ 2），不是此前误以为的 600 MHz；1200 MHz 下 conv7=2.66ms，此前 4.25ms 实际是 744 MHz 的表现。

### 算力核算口径与结论

逐层 padded MACs（按 NPU 实际执行通道数，补零通道计入）：

| 层 | K | in_c(pad) | out_c(pad) | conv 输出 | MACs |
|---|---|---|---|---|---|
| conv1 | 3 | 8 | 16 | 416×416(16片) | 199.4 M |
| conv2 | 3 | 16 | 32 | 208×208 | 199.4 M |
| conv3 | 3 | 32 | 64 | 104×104 | 199.4 M |
| conv4 | 3 | 64 | 128 | 52×52 | 199.4 M |
| conv5 | 3 | 128 | 256 | 26×26 | 199.4 M |
| conv6 | 3 | 256 | 512 | 13×13 | 199.4 M |
| conv7 | 3 | 512 | 1024 | 13×13 | 797.4 M |
| conv8 | 3 | 1024 | 512 | 13×13 | 797.4 M |
| conv9 | 1 | 512 | 432 | 13×13 | 37.4 M |
| **合计** | | | | | **2.828 G** |

逐层实测算力（1200 MHz 真频，conv7 用 2.66ms 实测、其余层按 744M→1200M 比例折算）：

| 层 | GMAC/s | GOPS | 说明 |
|---|---|---|---|
| conv1 | 65 | 130 | 16 片分片 + in_c 3→8 补零（2.67× 浪费），最差 |
| conv2 | 136 | 272 | 4 片分片 |
| conv3 | 250 | 500 | |
| conv4 | 282 | 563 | |
| conv5 | 296 | 593 | |
| conv6 | 296 | 593 | |
| conv7 | **300** | **599** | **纯计算峰值（无补零/无分片/非带宽瓶颈）** |
| conv8 | 202 | 403 | 带宽/搬运受限（输入 1024 通道） |
| conv9 | 202 | 403 | 1×1 小算子 |

**结论**：
- 整网实际算力 = 2.828 G MAC ÷ 22.3 ms ≈ **126 GMAC/s ≈ 251 GOPS（0.25 TOPS）**，为 V833 标称 0.4 TOPS 的 **63%**
- **峰值算力**由大算子 conv7 代表：1200 MHz 下 **797.4 M MAC ÷ 2.66 ms ≈ 300 GMAC/s ≈ 599 GOPS**——超过标称 0.4 TOPS，证实 NNA 跑满 1200 MHz（此前的 189 GMAC/s/378 GOPS 实为 744 MHz 的表现）
- 整网被三类因素拉低：① conv1 的 3→8 通道补零（2.67× 无效计算）+ 16 片分片；② conv2 的 4 片分片；③ conv8 输入 1024 通道的带宽瓶颈。消除 conv1 补零和分片后，整网理论可达 ~0.33 TOPS（2.703G 有效 MACs ÷ 22ms）
- 372 MHz 下整网 ≈ 136 GOPS，与 1200 MHz 呈 ~3.2× 线性缩放，验证频率修改生效（744 MHz→4.25ms、1200 MHz→2.66ms 亦严格线性）

> 注意：该口径排除了 `conv_program` 的提交开销（此前 47 ms 数据含提交时间，偏高）。补零通道是否被硬件跳过无法从软件确认，本核算按"不跳过（全算）"处理；若跳过，conv1 实际 MACs 为 74.8M，峰值结论不变。

## 模型权重转换（PC 端）

```bash
python3 scripts/convert_weights.py models/yolov2-tiny.weights src/yolo_weights.h
python3 src/make_image.py src/yolo_image.h
```

转换流程：darknet `.weights` 解析 → BN 融合（`W'=W·γ/√(var+ε)`，`b'=β-mean·γ/√(var+ε)`）→ 量化 int8（`round(fw·2^WSHIFT)`）→ 按 NPU 权重布局打包。

## 关键硬件要点（V833 实测）

- 权重布局按输入通道 32 一组分块：`[ocg][ic_chunk(≤32)][ky][kx][o][i_in_chunk]`（ic<32 时块宽即 ic；ic≥64 的层若按整段连续打包会算错）
- 池化输入宽度 ≤ 256 像素，否则输出错乱；conv1 因此横向切成两块（halo 1 像素重叠），其余层宽度 ≤208 无需切
- 偏置 bias_mode=2（per-channel int16）；cvt 必须与 prelu/bias 一起用（否则首层 SDP 挂死）
- 每层 program 后轮询 `readl_sig()`（0x100C 中断状态：1=conv 完成，2=conv+pool 完成），再 op_completion + hw_reset
- 量化参数：S_OUT=[7,1,2,2,3,3,5,3,4,3]，WSHIFT=[2,7,6,7,7,7,6,10,7]，TRUNC=[8,6,6,6,7,5,8,9,8]，prelu leaky Q10=102

## 验证结果

- 板端全层特征与 PC 量化仿真逐值比对：p1~p3 相等率 ≥97.6%，c9 相等率 55%（其余为 ±1~2 截断误差），各层值域一致
- 内置合成图检测：`cls=62(tv) conf=0.78 cx=0.500 cy=0.421 w=0.472 h=0.271`，与量化仿真一致
- 真实照片：person conf=0.91 正确画框；猫群图检出 3 只猫（conf 0.59~0.65）

## 与第三方路线的对比

| 路线 | 本项目 | Sipeed/Maix |
|---|---|---|
| NPU 用户态库 | 全志官方 `libawipubsp.a` | `libmaix_nn.so` + `libnna_shim.so` |
| 模型格式 | 量化权重编译内嵌 | `awnn.bin` + `.param` 运行时加载 |
| 内核接口 | 官方库经 `/dev/mem` 映射 NNA 寄存器 + `/dev/ion` | 自编译 `nna_sunxi_new.ko` 驱动 |
| 生态 | 面向官方 SDK 通用 API | Maix 生态（摄像头、显示、awnn 模型） |

## NNA 超频工具（pll_cpu 源 / periph0x2 提频 + 升压）

**背景与真实频率**：NNA 默认挂 `pll_periph0x2`。反汇编 `libawipubsp.a` 证实其 `ipu_open_clock` 每次 `hw_init` 都把 `PLL_PERIPH0` 硬写为 `0xA8001E00`（N=30），即 **periph0x2 实际只有 744 MHz**（不是手册默认的 1200M），默认 div=2 → NNA 实际 **372 MHz**。要让 NNA 跑满 1200 MHz 有两条路：

1. **`-plln 49` 提频 periph0x2**（`PLL_PERIPH0` N=49 → 1200M）+ `-mux 1 -div 1` → NNA 1200M
2. **`-mux 5` 切 pll_cpu 源**（NNA 与 CPU 同频）+ CPU 提到 1200M → NNA 1200M

两条路实测 conv7 都是 **2.66 ms ≈ 599 GOPS**，且与 372M（8.4ms）/ 744M（4.25ms）严格线性（≈0.25 GMAC/s/MHz），证明 2.66ms 是真 1200M 表现。

**工具**（`scripts/`，`make all` 后全部在 `bin/`）：
- `axp_vcore.c`：通过 `/dev/i2c-4` 直写 AXP2101（0x34）dcdc3 电压寄存器（0x84）。用法：`./axp_vcore read|write <500..1220 mV>`。**`write` 为分步爬升**（每步 30mV、步间 20ms），避免一步跳 200mV+ 造成 dcdc 输出过冲导致死机
- `setcpu.sh`：CPU 频率设置脚本（userspace governor + scaling_setspeed + 可选电压联动）。用法：`sh setcpu.sh`（查看状态）、`sh setcpu.sh 1200 -v 1100`（设频+升压）
- `sweep_oc.sh`：升压 + 逐档扫频脚本（带 25s 超时检测冻结）。用法：`sh sweep_oc.sh <电压mV> <档位kHz...>`

**推荐操作流程**（先低速运行，逐步升频——直接开机加压升频必死机）：
```sh
# 1. 推 bin/ 到板子
adb push bin/ /tmp/awtest/

# 2. 先低速起步，逐档升频 + 电压分步爬（每档确认稳定再升）
sh setcpu.sh 600 -v 900
sh setcpu.sh 816 -v 1000
sh setcpu.sh 912 -v 1050
sh setcpu.sh 1008 -v 1100
sh setcpu.sh 1104 -v 1100
sh setcpu.sh 1200 -v 1100      # 最后到目标

# 3. NNA 跑满 1200M（两条路任选）
./nna_bench 10 -op 7 -plln 49 -div 1 -mux 1    # 路1：periph0x2 提频
./nna_bench 10 -op 7 -mux 5 -div 1             # 路2：pll_cpu 源
# 稳定时 conv7 ≈ 2.66 ms（599 GOPS）；冻结则断电重启

# 4. 自动扫频找稳定上限（脚本带 25s 超时，冻结自动恢复）
sh /tmp/awtest/sweep_oc.sh 1100 600 816 912 1008 1104 1200
```

**扫频实测**（1.1V，mux=5，conv7 单层）：

| CPU=PLL_CPUX | conv7 | 等效 NNA |
|---|---|---|
| 600 MHz | 5.25 ms | 600 MHz |
| 816 MHz | 3.88 ms | 816 MHz |
| 912 MHz | 3.46 ms | 912 MHz |
| 1008 MHz | 3.14 ms | 1008 MHz |
| 1104 MHz | 2.87 ms | 1104 MHz |
| 1200 MHz | 2.66 ms | 1200 MHz |

**注意事项**：
- **直接开机加压升频必死机**：开机负载未稳时一步跳 200mV+ 会触发 dcdc 过冲/PMIC 保护。必须**先低速运行，电压分步爬、频率分档升**，每档给 PLL 重锁和 dcdc 稳定的时间
- **1.0V 下 1104/1200 MHz 必冻**；1.1V 是稳定底线（AXP2101 dcdc3 上限 1.22V，勿超）
- 电压在 CPU 切频时会被 cpufreq 按 OPP 表重置（600M→900mV，816M+→1.0V），须在设频**之后**再升压
- `-plln` 直接改 PLL_PERIPH0 有风险（periph0 喂总线，超 1200M 前实测冻结）；`-mux 5` 依赖 CPU 频率稳定（cpufreq 动态调频会改 PLL_CPU，需 userspace governor 锁定）
- 冻结时 adb 可能无响应，需断电重启；`/tmp` 重启后清空，需重推文件
