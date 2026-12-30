# YOLOv2-tiny NPU 推理实现（V833 / sun8iw19p1）

基于全志官方 NPU 用户态库 `libawipubsp.a` 的 YOLOv2-tiny 端侧推理实现，在 V833（sun8iw19p1）平台上完成 416×416 输入、9 层卷积网络的全部 NPU 计算，支持 BMP 图片推理与检测框绘制。

## 项目概览

| 项目 | 说明 |
|---|---|
| 目标平台 | Allwinner V833（sun8iw19p1），ARM Cortex-A7 |
| NPU 驱动方式 | 官方 `libawipubsp.a` 通用 API（conv/pool program → 轮询信号 → completion） |
| 网络模型 | YOLOv2-tiny，9 层卷积（3×3/1×1）+ 6 层 maxpool，输出 13×13×425 |
| 输入 | 416×416 RGB，任意尺寸 BMP 自动双线性缩放 |
| 输出 | 检测框（NMS 后）+ 原图分辨率画框 BMP |
| 量化 | int8 权重 / int16 偏置，per-channel，权重编译期内嵌 |

## 目录结构

```
yolo2tiny_v833/
├── Makefile               # 独立编译（include/lib 均在项目目录内）
├── build.sh               # 一键编译
├── src/
│   ├── nna_yolov2tiny.cpp     # 主程序：NPU 推理驱动 + CPU 解码/NMS/画框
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
./build.sh            # 输出 nna_yolov2tiny（ARM 可执行文件）
```

- 工具链默认指向 musl 交叉编译器（`arm-openwrt-linux-muslgnueabi-g++`），可用 `CC=...` 覆盖。
- 链接方式：`libawipubsp.a` 静态链接；C 运行时动态链接（依赖板端 musl 库）；权重数据编译期内嵌，运行无需权重文件。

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
