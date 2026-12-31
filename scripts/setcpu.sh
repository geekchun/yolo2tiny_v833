#!/bin/sh
# setcpu.sh - 设置 CPU 频率（可联动 dcdc3 电压），V833 / sun8iw19p1
#
# 原理：cpufreq 切到 userspace governor 后用 scaling_setspeed 设频。
#       cpufreq 切频时会按 OPP 表重置电压（600M->900mV, 816M+->1.0V），
#       所以设频后若指定 -v 会再用 axp_vcore 补升电压。
#
# 用法:
#   sh setcpu.sh                     # 显示当前状态与可用频率
#   sh setcpu.sh 1200                # 设 1200 MHz（仅设频）
#   sh setcpu.sh 1200 -v 1100        # 设 1200 MHz + 升压 1100mV
#   sh setcpu.sh 816 -v              # 设 816 MHz + 用默认电压档
#   sh setcpu.sh 600 -restore        # 设 600 MHz + 恢复默认 900mV
#
# 输出: 设频前后 scaling_cur_freq 与 PLL_CPU 寄存器值，确认生效

CPUFREQ=/sys/devices/system/cpu/cpu0/cpufreq
GOV=$CPUFREQ/scaling_governor
AVAIL=$CPUFREQ/scaling_available_frequencies
SETSPEED=$CPUFREQ/scaling_setspeed
CUR=$CPUFREQ/scaling_cur_freq
AXP=./axp_vcore

# 默认电压档（无 -v 参数时切频后补升到该值；-restore 时恢复 900mV）
DEFAULT_V=900

freq=${1:-}
shift 2>/dev/null || true
mv=""
restore=0

for a in "$@"; do
    case "$a" in
        -v)
            # 下一个参数若是数字则当作电压值，否则用默认档
            mv="$DEFAULT_V"
            ;;
        -restore)
            restore=1
            ;;
        *)
            # 非开关参数且以数字开头 -> 电压值
            case "$a" in
                [0-9]*) mv="$a" ;;
            esac
            ;;
    esac
done

log() { echo "$*"; }

# --- 当前状态 ---
log "=== CPU status ==="
log "governor : $(cat $GOV 2>/dev/null)"
log "available: $(cat $AVAIL 2>/dev/null)"
log "cur_freq : $(cat $CUR 2>/dev/null)"
if [ -x "$AXP" ]; then
    log "dcdc3 v  : $($AXP read 2>/dev/null)"
fi

# --- 无参数：仅显示 ---
[ -z "$freq" ] && exit 0

# --- 校验目标频率是否在可用列表 ---
avail="$(cat $AVAIL 2>/dev/null)"
ok=0
for f in $avail; do
    if [ "$f" = "${freq}000" ]; then
        ok=1
        break
    fi
done
if [ $ok -eq 0 ]; then
    log "error: ${freq}000 not in available frequencies: $avail"
    exit 1
fi

# --- 切 userspace 并设频 ---
echo userspace > $GOV 2>/dev/null
echo ${freq}000 > $SETSPEED 2>/dev/null
sleep 0.3

cur=$(cat $CUR 2>/dev/null)
pll=$(devmem 0x03001000 32 2>/dev/null)
log "--- set ${freq} MHz ---"
log "cur_freq : $cur"
log "PLL_CPU  : $pll"

# 确认生效（容忍 100kHz 内误差）
case "$cur" in
    ${freq}000|${freq}00[0-9]|${freq}0[0-9][0-9])
        log "OK: CPU at ${freq} MHz"
        ;;
    *)
        log "WARN: cur_freq=$cur, target=${freq}000 - not applied?"
        ;;
esac

# --- 电压联动 ---
if [ -x "$AXP" ]; then
    if [ $restore -eq 1 ]; then
        $AXP write $DEFAULT_V >/dev/null 2>&1
        log "dcdc3 v  : restored to ${DEFAULT_V} mV"
    elif [ -n "$mv" ]; then
        $AXP write "$mv" >/dev/null 2>&1
        log "dcdc3 v  : bumped to ${mv} mV"
    else
        # 未指定电压：按 OPP 补升默认档，避免 cpufreq 重置后电压过低
        $AXP write $DEFAULT_V >/dev/null 2>&1
        log "dcdc3 v  : bumped to ${DEFAULT_V} mV (default)"
    fi
    log "dcdc3 v  : now $($AXP read 2>/dev/null)"
else
    log "WARN: $AXP not found, skip voltage control"
fi

exit 0
