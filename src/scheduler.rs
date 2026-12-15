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
    high_q: VecDeque<oneshot::Sender<SlotPermit>>,
    normal_q: VecDeque<oneshot::Sender<SlotPermit>>,
}

fn promote(g: &mut Inner, inner: &Arc<Mutex<Inner>>) {
    while g.active < g.max_slots {
        let Some(tx) = g.high_q.pop_front().or_else(|| g.normal_q.pop_front()) else { break };
        let permit = SlotPermit { inner: Some(inner.clone()) };
        match tx.send(permit) {
            Ok(()) => g.active += 1,
            // The receiver vanished. Disarm before dropping under the mutex.
            Err(mut p) => { p.inner.take(); }
        }
    }
}

#[derive(Clone)]
pub struct PriorityScheduler {
    inner: Arc<Mutex<Inner>>,
}

pub struct SlotPermit {
    inner: Option<Arc<Mutex<Inner>>>,
}

impl Drop for SlotPermit {
    fn drop(&mut self) {
        if let Some(inner) = &self.inner {
            let mut g = inner.lock().unwrap();
            g.active = g.active.saturating_sub(1);
            promote(&mut g, inner);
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
        promote(&mut g, &self.inner);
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
        self.enqueue(prio)?.wait().await
    }

    /// Synchronous half of `acquire`: takes a free slot or joins the queue, or fails right away when the queue is full.
    /// Lets an HTTP handler answer 429 at submit time instead of accepting a job that is doomed to fail.
    pub fn enqueue(&self, prio: Priority) -> Result<Ticket, String> {
        let mut g = self.inner.lock().unwrap();
        if g.active < g.max_slots {
            g.active += 1;
            return Ok(Ticket::Ready(SlotPermit { inner: Some(self.inner.clone()) }));
        }
        g.high_q.retain(|tx| !tx.is_closed());
        g.normal_q.retain(|tx| !tx.is_closed());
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
        Ok(Ticket::Wait(rx))
    }
}

/// A place in the GPU queue, obtained from `PriorityScheduler::enqueue`.
pub enum Ticket {
    Ready(SlotPermit),
    Wait(oneshot::Receiver<SlotPermit>),
}

impl Ticket {
    pub async fn wait(self) -> Result<SlotPermit, String> {
        match self {
            Ticket::Ready(p) => Ok(p),
            Ticket::Wait(rx) => rx.await.map_err(|_| "scheduler cancelled".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enqueue_rejects_when_queue_is_full() {
        let s = PriorityScheduler::new(1, 1);
        let first = s.enqueue(Priority::Normal).expect("free slot");
        assert!(matches!(first, Ticket::Ready(_)));
        let second = s.enqueue(Priority::High).expect("one queue place");
        assert!(matches!(second, Ticket::Wait(..)));
        let third = s.enqueue(Priority::High);
        assert!(third.is_err(), "queue of 1 is full");
        assert!(third.err().unwrap().contains("queue full"));
        let st = s.stats();
        assert_eq!((st.active_slots, st.queued_high, st.queued_normal), (1, 1, 0));
    }

    #[tokio::test]
    async fn queued_ticket_runs_when_the_slot_frees_and_high_goes_first() {
        let s = PriorityScheduler::new(1, 4);
        let running = s.acquire(Priority::Normal).await.unwrap();
        let normal = s.enqueue(Priority::Normal).unwrap();
        let high = s.enqueue(Priority::High).unwrap();
        drop(running);
        // the High ticket was promoted first, so it resolves immediately while Normal is still waiting
        let hp = tokio::time::timeout(std::time::Duration::from_millis(500), high.wait()).await.expect("high promoted").unwrap();
        assert!(tokio::time::timeout(std::time::Duration::from_millis(100), normal.wait()).await.is_err(), "normal must still wait");
        drop(hp);
    }

    #[test]
    fn dropping_promoted_ticket_releases_the_slot() {
        let s = PriorityScheduler::new(1, 1);
        let running = s.enqueue(Priority::Normal).unwrap();
        let queued = s.enqueue(Priority::High).unwrap();
        drop(running);
        assert_eq!(s.stats().active_slots, 1);
        drop(queued);
        assert_eq!(s.stats().active_slots, 0);
    }

    #[tokio::test]
    async fn acquire_still_errors_on_full_queue() {
        let s = PriorityScheduler::new(1, 1);
        let _a = s.acquire(Priority::Normal).await.unwrap();
        let _b = s.enqueue(Priority::Normal).unwrap();
        assert!(s.acquire(Priority::Normal).await.is_err());
    }
}
