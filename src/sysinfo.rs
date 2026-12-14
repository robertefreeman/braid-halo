use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct SystemMemory {
    pub gtt_used_gib: f64,
    pub gtt_total_gib: f64,
    pub host_avail_gib: f64,
    pub host_total_gib: f64,
    pub proc_rss_mib: f64,
}

fn read_u64(path: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

pub fn read_system_memory() -> SystemMemory {
    let gtt_used = read_u64("/sys/class/drm/card0/device/mem_info_gtt_used")
        .or_else(|| read_u64("/sys/class/drm/card1/device/mem_info_gtt_used"))
        .unwrap_or(0);
    let gtt_total = read_u64("/sys/class/drm/card0/device/mem_info_gtt_total")
        .or_else(|| read_u64("/sys/class/drm/card1/device/mem_info_gtt_total"))
        .unwrap_or(0);

    let mut mem_total_kb = 0u64;
    let mut mem_avail_kb = 0u64;
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                mem_total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                mem_avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
            }
        }
    }

    let mut proc_rss_kb = 0u64;
    if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("RssAnon:") {
                proc_rss_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
                break;
            }
        }
    }

    let gib = (1024.0 * 1024.0 * 1024.0) as f64;
    SystemMemory {
        gtt_used_gib: ((gtt_used as f64 / gib) * 100.0).round() / 100.0,
        gtt_total_gib: ((gtt_total as f64 / gib) * 100.0).round() / 100.0,
        host_avail_gib: ((mem_avail_kb as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        host_total_gib: ((mem_total_kb as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
        proc_rss_mib: ((proc_rss_kb as f64 / 1024.0) * 10.0).round() / 10.0,
    }
}
