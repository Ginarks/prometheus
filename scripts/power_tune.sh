#!/usr/bin/env bash
# Toggle Linux AMDGPU + Ryzen CPU power/efficiency profiles cleanly without guessing hwmon indices.
set -euo pipefail

ACTION="${1:-status}"

find_amdgpu_card_dir() {
    local d
    for d in /sys/class/drm/card*/device; do
        if [[ -d "$d/hwmon" ]]; then
            local h
            for h in "$d"/hwmon/hwmon*; do
                if [[ -f "$h/name" ]] && [[ "$(cat "$h/name" 2>/dev/null || true)" == "amdgpu" ]] && [[ -f "$h/power1_cap" ]]; then
                    echo "$d"
                    return 0
                fi
            done
        fi
    done
    return 1
}

find_hwmon_dir() {
    local card_dir="$1"
    local h
    for h in "$card_dir"/hwmon/hwmon*; do
        if [[ -f "$h/power1_cap" ]]; then
            echo "$h"
            return 0
        fi
    done
    return 1
}

read_w() {
    local p="$1"
    if [[ -r "$p" ]]; then
        awk '{printf "%.0fW", $1 / 1000000}' "$p"
    else
        echo "n/a"
    fi
}

print_status() {
    local card_dir hwmon_dir
    if card_dir="$(find_amdgpu_card_dir)"; then
        hwmon_dir="$(find_hwmon_dir "$card_dir" || true)"
        echo "=== GPU (amdgpu @ $card_dir) ==="
        if [[ -n "$hwmon_dir" ]]; then
            echo "  cap     : $(read_w "$hwmon_dir/power1_cap") (min=$(read_w "$hwmon_dir/power1_cap_min"), default=$(read_w "$hwmon_dir/power1_cap_default"), max=$(read_w "$hwmon_dir/power1_cap_max"))"
            echo "  avg/temp: $(read_w "$hwmon_dir/power1_average") | edge=$(( $(cat "$hwmon_dir/temp1_input" 2>/dev/null || echo 0) / 1000 ))C junc=$(( $(cat "$hwmon_dir/temp2_input" 2>/dev/null || echo 0) / 1000 ))C mem=$(( $(cat "$hwmon_dir/temp3_input" 2>/dev/null || echo 0) / 1000 ))C"
        fi
        echo "  dpm     : $(cat "$card_dir/power_dpm_force_performance_level" 2>/dev/null || echo n/a)"
        local prof
        prof="$(grep '\*' "$card_dir/pp_power_profile_mode" 2>/dev/null | head -n 1 || true)"
        if [[ -n "$prof" ]]; then
            echo "  profile : ${prof## }"
        fi
    else
        echo "=== GPU ==="
        echo "  amdgpu hwmon power1_cap not found"
    fi

    echo "=== CPU ==="
    echo "  gov/epp : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a) / $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo n/a) | boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo n/a)"

    echo "=== Memory ==="
    free -h | sed -n '2,3p'
}

require_root() {
    if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
        echo "Run with sudo to apply '$ACTION': sudo $0 $ACTION" >&2
        exit 1
    fi
}

apply_epp_and_boost() {
    local epp="$1"
    local boost="$2"
    local f
    for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
        [[ -w "$f" ]] && printf '%s' "$epp" > "$f"
    done
    if [[ -w /sys/devices/system/cpu/cpufreq/boost ]]; then
        printf '%s' "$boost" > /sys/devices/system/cpu/cpufreq/boost
    fi
}

case "$ACTION" in
    status)
        print_status
        ;;
    eco)
        require_root
        if card_dir="$(find_amdgpu_card_dir)" && hwmon_dir="$(find_hwmon_dir "$card_dir")"; then
            cap_min="$(cat "$hwmon_dir/power1_cap_min")"
            printf '%s' "$cap_min" > "$hwmon_dir/power1_cap"
            [[ -w "$card_dir/power_dpm_force_performance_level" ]] && printf 'manual' > "$card_dir/power_dpm_force_performance_level"
            [[ -w "$card_dir/pp_power_profile_mode" ]] && printf '2' > "$card_dir/pp_power_profile_mode"
        fi
        apply_epp_and_boost "balance_power" "1"
        print_status
        ;;
    overnight)
        require_root
        if card_dir="$(find_amdgpu_card_dir)" && hwmon_dir="$(find_hwmon_dir "$card_dir")"; then
            cap_min="$(cat "$hwmon_dir/power1_cap_min")"
            printf '%s' "$cap_min" > "$hwmon_dir/power1_cap"
            [[ -w "$card_dir/power_dpm_force_performance_level" ]] && printf 'manual' > "$card_dir/power_dpm_force_performance_level"
            [[ -w "$card_dir/pp_power_profile_mode" ]] && printf '2' > "$card_dir/pp_power_profile_mode"
        fi
        apply_epp_and_boost "power" "0"
        print_status
        ;;
    auto|stock|reset)
        require_root
        if card_dir="$(find_amdgpu_card_dir)" && hwmon_dir="$(find_hwmon_dir "$card_dir")"; then
            cap_def="$(cat "$hwmon_dir/power1_cap_default")"
            printf '%s' "$cap_def" > "$hwmon_dir/power1_cap"
            [[ -w "$card_dir/power_dpm_force_performance_level" ]] && printf 'auto' > "$card_dir/power_dpm_force_performance_level"
        fi
        apply_epp_and_boost "balance_performance" "1"
        print_status
        ;;
    *)
        echo "Usage: $0 [status|eco|overnight|auto]" >&2
        exit 2
        ;;
esac
