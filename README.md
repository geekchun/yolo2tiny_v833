# YOLOv2-tiny NPU 推理实现（V833 / sun8iw19p1）

基于全志官方 NPU 用户态库 `libawipubsp.a` 的 YOLOv2-tiny 端侧推理实现，在 V833（sun8iw19p1）平台上完成 416×416 输入、9 层卷积网络的全部 NPU 计算，支持 BMP 图片推理与检测框绘制。

## 目录结构

```
yolo2tiny_v833/
├── Makefile               # 独立编译（include/lib 均在项目目录内；all=主程序，bench=测速程序）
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
└── scripts/               # convert_weights.py：darknet .weights + BN 融合 → 量化 → yolo_weights.h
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
make                 # 输出 nna_yolov2tiny（ARM 可执行文件）
make bench           # 输出 nna_bench（推理测速程序，ARM 可执行文件）
make clean           # 清理所有目标与中间文件
```

- 工具链默认指向 musl 交叉编译器（`arm-openwrt-linux-muslgnueabi-g++`），可用 `CC=...` 覆盖。
- 链接方式：`libawipubsp.a` 静态链接；C 运行时动态链接（依赖板端 musl 库）；权重数据编译期内嵌，运行无需权重文件。
- `make bench` 将 `nna_bench.cpp` 单独编译为 `nna_bench`，与主程序互不干扰（默认 `all` 目标不会包含它）。

## 板端运行

```bash
# 推送到板子
adb push nna_yolov2tiny /tmp/awtest/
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
adb push nna_bench /tmp/awtest/
adb shell chmod 755 /tmp/awtest/nna_bench

cd /tmp/awtest
./nna_bench               # 默认 100 轮，只输出汇总
./nna_bench 50            # 指定轮数（如 50 轮）
./nna_bench 10 -v         # -v：打印每轮与每层耗时
./nna_bench 10 -freq 1200 # 提频到 1200 MHz 跑 10 轮，结束自动恢复原频率
./nna_bench 10 -freq 1200 -keep   # 保持 1200 MHz 不恢复
./nna_bench 10 -nocache   # 关闭 conv1 输入缓存（对比打包开销）
./nna_bench 100 -op 7     # 只循环跑 conv7（单算子测算力峰值）
./nna_bench 100 -op 8     # 只循环跑 conv8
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

程序启动时通过 `/dev/mem` 读取 CCU 的 `NNA_CFG` 寄存器（`0x30016E0`）打印实际频率，并在结束前自动恢复 `-freq` 改动的值：

```
NNA clock: 600 MHz (CCU NNA_CFG@0x30016E0, parent=pll_periph0x2(1200MHz, div=2))
NNA clock: set to 1200 MHz (parent=pll_periph0x2(1200MHz, div=1) via NNA_CFG
...
NNA clock: restored NNA_CFG to 0xC1000001
```

- NNA 时钟挂在 `pll_periph0x2`（1200 MHz），当前被 M 分频 2 整除，实际 **600 MHz**（`0xC1000001`，div=2）
- `-freq <MHz>` 通过改写 M 分频（`NNA_CFG` bits[4:0]）调节，100~1200 MHz 可设（官方 Datasheet Table 3-4：AI 时钟 1200/2=600、/3=400、/4=300、/5=240、/6=200、/12=100）
- 改频须在 NNA 空闲时进行（benchmark 在 `hw_init` 后、推理前改，推理后恢复）

### 板端实测（V833，计时口径：`conv_program` 提交完成 → `readl_sig()` 完成信号）

600 MHz（默认，conv1 输入缓存开）：

| 项 | 值 |
|---|---|
| 每轮 NPU 纯计算 | ≈ 41.5 ms |
| 每轮总耗时（avg） | ≈ 79.3 ms |
| 吞吐 | ≈ 12.6 fps |
| 整网实际算力 | ≈ 68 GMAC/s ≈ 136 GOPS |

1200 MHz（`-freq 1200`）：

| 项 | 值 |
|---|---|
| 每轮 NPU 纯计算 | ≈ **22.3 ms**（1.86× 提升，接近线性 2×） |
| 每轮总耗时（avg） | ≈ 60.1 ms |
| 吞吐 | ≈ 16.7 fps |
| 整网实际算力 | ≈ 126 GMAC/s ≈ **251 GOPS（0.25 TOPS）** |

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

逐层实测算力（1200 MHz）：

| 层 | GMAC/s | GOPS | 说明 |
|---|---|---|---|
| conv1 | 41 | 82 | 16 片分片 + in_c 3→8 补零（2.67× 浪费），最差 |
| conv2 | 86 | 172 | 4 片分片 |
| conv3 | 158 | 316 | |
| conv4 | 178 | 355 | |
| conv5 | 187 | 375 | |
| conv6 | 187 | 375 | |
| conv7 | **189** | **378** | **≈ 标称 0.4 TOPS 的 94%，峰值可达** |
| conv8 | 127 | 253 | 带宽/搬运受限（输入 1024 通道） |
| conv9 | 127 | 253 | 1×1 小算子 |

**结论**：
- 整网实际算力 = 2.828 G MAC ÷ 22.3 ms ≈ **126 GMAC/s ≈ 251 GOPS（0.25 TOPS）**，为 V833 标称 0.4 TOPS 的 **63%**
- **峰值算力**由大算子 conv7 代表：**~189 GMAC/s ≈ 378 GOPS**，达到标称的 **94%**，即 NPU 满负荷时接近 0.4T
- 整网被三类因素拉低：① conv1 的 3→8 通道补零（2.67× 无效计算）+ 16 片分片；② conv2 的 4 片分片；③ conv8 输入 1024 通道的带宽瓶颈。消除 conv1 补零和分片后，整网理论可达 ~0.33 TOPS（2.703G 有效 MACs ÷ 22ms）
- 600 MHz 下整网 ≈ 136 GOPS（标称 0.2 TOPS 的 68%），与 1200 MHz 呈 ~1.86× 线性缩放，验证频率修改生效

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
