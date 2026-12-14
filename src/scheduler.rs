use serde::Serialize;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Interactive / low-latency (SAM 3.1 clicks/detects, Breeze-TTS-2 speech)
    High,
    /// Long-running batch renders (ACE Music, YuE2 Music)
    Normal,
}

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerStats {
    pub active_slots: usize,
    pub max_concurrent_slots: usize,
    pub queued_high: usize,
    pub queued_normal: usize,
    pub max_queued_jobs: usize,
}

struct Inner {
    active: usize,
    max_slots: usize,
    max_queued: usize,
    high_q: VecDeque<oneshot::Sender<()>>,
    normal_q: VecDeque<oneshot::Sender<()>>,
}

#[derive(Clone)]
pub struct PriorityScheduler {
    inner: Arc<Mutex<Inner>>,
}

pub struct SlotPermit {
    inner: Arc<Mutex<Inner>>,
}

impl Drop for SlotPermit {
    fn drop(&mut self) {
        let mut g = self.inner.lock().unwrap();
        g.active = g.active.saturating_sub(1);
        while g.active < g.max_slots {
            let next = g.high_q.pop_front().or_else(|| g.normal_q.pop_front());
            match next {
                Some(tx) => {
                    if tx.send(()).is_ok() {
                        g.active += 1;
                    }
                }
                None => break,
            }
        }
    }
}

impl PriorityScheduler {
    pub fn new(max_slots: usize, max_queued: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                active: 0,
                max_slots: max_slots.max(1),
                max_queued: max_queued.max(1),
                high_q: VecDeque::new(),
                normal_q: VecDeque::new(),
            })),
        }
    }

    pub fn reconfigure(&self, max_slots: usize, max_queued: usize) {
        let mut g = self.inner.lock().unwrap();
        g.max_slots = max_slots.max(1);
        g.max_queued = max_queued.max(1);
        while g.active < g.max_slots {
            let next = g.high_q.pop_front().or_else(|| g.normal_q.pop_front());
            match next {
                Some(tx) => {
                    if tx.send(()).is_ok() {
                        g.active += 1;
                    }
                }
                None => break,
            }
        }
    }

    pub fn stats(&self) -> SchedulerStats {
        let g = self.inner.lock().unwrap();
        SchedulerStats {
            active_slots: g.active,
            max_concurrent_slots: g.max_slots,
            queued_high: g.high_q.len(),
            queued_normal: g.normal_q.len(),
            max_queued_jobs: g.max_queued,
        }
    }

    pub async fn acquire(&self, prio: Priority) -> Result<SlotPermit, String> {
        let rx_opt = {
            let mut g = self.inner.lock().unwrap();
            if g.active < g.max_slots {
                g.active += 1;
                None
            } else {
                let queued = g.high_q.len() + g.normal_q.len();
                if queued >= g.max_queued {
                    return Err(format!(
                        "GPU queue full ({queued}/{} queued, {}/{} active)",
                        g.max_queued, g.active, g.max_slots
                    ));
                }
                let (tx, rx) = oneshot::channel();
                match prio {
                    Priority::High => g.high_q.push_back(tx),
                    Priority::Normal => g.normal_q.push_back(tx),
                }
                Some(rx)
            }
        };

        if let Some(rx) = rx_opt {
            rx.await.map_err(|_| "scheduler cancelled".to_string())?;
        }
        Ok(SlotPermit {
            inner: self.inner.clone(),
        })
    }
}
