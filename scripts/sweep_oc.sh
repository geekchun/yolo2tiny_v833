#!/bin/sh
# sweep_oc.sh - 升压 + 逐档扫频，测 mux=5 (pll_cpu) 下 NNA 的稳定频率上限
#
# 原理：NNA mux=5 直接取 pll_cpu (=CPU 频率)。cpufreq 切频时会按 OPP 表重置
#       电压，所以每档都是"先设频、再升压"。每档用 -op 7 单层 conv7 测吞吐。
#       自带 25s 超时检测冻结（busybox 兼容）。
#
# 用法: sh sweep_oc.sh [电压mV] [档位列表...]
#       默认: 1100 600 816 912 1008 1104 1200
#       例:   sh sweep_oc.sh 1100 600 816 912 1008
#             sh sweep_oc.sh 1050 600 816 912 1008 1104
#
# 输出: /tmp/sweep_result.txt  追加式，每档一行
#       /tmp/sweep.log         全量日志
#
# 注意: 只扫 cpufreq 能设的档位；跑完自动恢复 600M + 900mV。

RESULT=/tmp/sweep_result.txt
LOG=/tmp/sweep.log
VREG=/sys/devices/system/cpu/cpu0/cpufreq/scaling_setspeed
GOV=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
VREG_SYS=/sys/class/regulator/regulator.3/microvolts

VMV=${1:-1100}
shift
FREQS=${*:-"600 816 912 1008 1104 1200"}

AXP=./axp_vcore
BENCH=./nna_bench

log() { echo "[$(date +%H:%M:%S)] $*" >> $LOG; echo "[$(date +%H:%M:%S)] $*"; }

setfreq() {
    echo "$1" > $VREG 2>/dev/null
    sleep 0.3
}

bumpv() {
    $AXP write $VMV >/dev/null 2>&1
    sleep 0.3
}

restore() {
    setfreq 600000
    $AXP write 900 >/dev/null 2>&1
    log "restored: 600MHz / 900mV"
}

log "=== sweep start: volt=${VMV}mV freqs=[$FREQS] ==="
echo "=== sweep start: volt=${VMV}mV freqs=[$FREQS] ===" >> $RESULT

echo userspace > $GOV 2>/dev/null
log "governor=$(cat $GOV 2>/dev/null)"
log "avail=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_frequencies 2>/dev/null)"

for f in $FREQS; do
    setfreq ${f}000
    cur=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null)
    pll=$(devmem 0x03001000 32 2>/dev/null)
    log "--- target=${f}M cur=$cur pll=$pll ---"

    bumpv
    volt=$(cat $VREG_SYS 2>/dev/null)
    log "volt after bump = $volt"

    # 跑测试（后台 + 超时检测，25s）
    # -mux 5: NNA 父钟 = pll_cpu（实时 CPU 频率）；-div 1: 分频=1 → NNA = CPU 频率
    $BENCH 3 -op 7 -mux 5 -div 1 > /tmp/bench_out.txt 2>&1 &
    BPID=$!
    n=0
    while [ $n -lt 50 ]; do
        if ! kill -0 $BPID 2>/dev/null; then
            break
        fi
        sleep 0.5
        n=$((n + 1))
    done
    if kill -0 $BPID 2>/dev/null; then
        kill -9 $BPID 2>/dev/null
        log "freq=$cur pll=$pll volt=$volt conv7=TIMEOUT/FREEZE"
        echo "freq=$cur pll=$pll volt=$volt conv7=TIMEOUT/FREEZE" >> $RESULT
        restore
        log "sweep aborted at $f MHz (freeze)"
        exit 1
    fi
    wait $BPID 2>/dev/null
    out=$(cat /tmp/bench_out.txt 2>/dev/null)
    t=$(echo "$out" | grep 'single-op conv7' | sed 's/.*conv7: //; s/ ms\/op.*//')
    if [ -n "$t" ]; then
        log "freq=$cur pll=$pll volt=$volt conv7=${t}ms OK"
        echo "freq=$cur pll=$pll volt=$volt conv7=${t}ms OK" >> $RESULT
    else
        log "freq=$cur pll=$pll volt=$volt conv7=FAIL(no result)"
        echo "freq=$cur pll=$pll volt=$volt conv7=FAIL(no result)" >> $RESULT
        restore
        log "sweep aborted at $f MHz (fail)"
        exit 1
    fi
done

restore
log "=== sweep done ==="
echo "=== sweep done ===" >> $RESULT
exit 0
