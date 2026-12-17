record_peak() {
    local v2 v1 prefix file
    v2=$(awk -F: '$1 == 0 { print $3 }' /proc/self/cgroup)
    v1=$(awk -F: '$2 ~ /(^|,)memory(,|$)/ { print $3 }' /proc/self/cgroup)
    for prefix in "${v2:+/sys/fs/cgroup${v2%%/step_*}}" "${v1:+/sys/fs/cgroup/memory${v1%%/step_*}}"; do
        [[ -n "$prefix" ]] || continue
        for file in "$prefix/memory.peak" "$prefix/memory.max_usage_in_bytes"; do
            if [[ -r "$file" ]]; then
                printf '%s %s\n' "$(cat "$file")" "$file" > "$log.peak-bytes"
                return
            fi
        done
    done
}
