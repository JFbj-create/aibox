//! Concurrency control for Basalt's verified fixed-range HTTP path.
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

// Positional writes need no shared seek cursor or async file mutex. Keep the
// blocking filesystem calls off the network runtime's worker threads.
pub(crate) async fn write_range(file: Arc<std::fs::File>, offset: u64, bytes: Vec<u8>) -> anyhow::Result<()> {
    tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        let mut written = 0;
        while written < bytes.len() {
            #[cfg(windows)]
            let result = { use std::os::windows::fs::FileExt; file.seek_write(&bytes[written..], offset + written as u64) };
            #[cfg(unix)]
            let result = { use std::os::unix::fs::FileExt; file.write_at(&bytes[written..], offset + written as u64) };
            match result {
                Ok(0) => return Err(std::io::Error::new(std::io::ErrorKind::WriteZero, "range write made no progress")),
                Ok(n) => written += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }).await??;
    Ok(())
}

pub(crate) async fn sync_ranges(file: Arc<std::fs::File>) -> anyhow::Result<()> {
    tokio::task::spawn_blocking(move || file.sync_data()).await??;
    Ok(())
}

struct State {
    active: usize,
    limit: usize,
    cooldown: Instant,
    sampled: Instant,
    bytes: u64,
    prior_rate: f64,
    probing: Option<(usize, f64, Instant)>,
    hold_until: Instant,
}

pub(crate) struct RangeGate {
    state: Mutex<State>,
    maximum: usize,
    adaptive: bool,
    changed: Notify,
}

pub(crate) struct RangePermit(Arc<RangeGate>);
impl Drop for RangePermit {
    fn drop(&mut self) {
        self.0.state.lock().active -= 1;
        self.0.changed.notify_waiters();
    }
}

impl RangeGate {
    pub(crate) fn new(maximum: usize, adaptive: bool) -> Arc<Self> {
        Arc::new(Self { maximum, adaptive, changed: Notify::new(), state: Mutex::new(State {
            active: 0, limit: if adaptive { maximum.min(16) } else { maximum },
            cooldown: Instant::now(), sampled: Instant::now(), bytes: 0,
            prior_rate: 0.0, probing: None, hold_until: Instant::now(),
        }) })
    }

    pub(crate) async fn acquire(self: &Arc<Self>) -> RangePermit {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let delay = {
                let mut state = self.state.lock();
                if state.cooldown > Instant::now() {
                    state.cooldown.saturating_duration_since(Instant::now())
                } else if state.active < state.limit {
                    state.active += 1;
                    return RangePermit(self.clone());
                } else { Duration::from_secs(1) }
            };
            tokio::select! { _ = tokio::time::sleep(delay) => {}, _ = notified => {} }
        }
    }

    // Grow from live network bytes, even while the first ranges are still
    // streaming. Stop adding sockets when they no longer increase throughput.
    pub(crate) fn observe(&self, downloaded: u64) {
        self.observe_at(downloaded, Instant::now());
    }

    fn observe_at(&self, downloaded: u64, now: Instant) {
        let mut state = self.state.lock();
        let seconds = now.saturating_duration_since(state.sampled).as_secs_f64();
        if seconds < 1.0 { return; }
        let rate = downloaded.saturating_sub(state.bytes) as f64 / seconds;
        state.sampled = now;
        state.bytes = downloaded;
        if !self.adaptive || now < state.cooldown || rate <= 0.0 { return; }
        if let Some((prior_limit, prior_rate, since)) = state.probing {
            // New TCP connections need time to warm up. A single low sample
            // during their handshake must not suppress them for 12 seconds.
            if now.saturating_duration_since(since) < Duration::from_secs(2) { return; }
            state.probing = None;
            if rate < prior_rate * 1.08 {
                // Let admitted work finish. Admission returns to the last
                // useful limit, avoiding reconnect churn and wasted bytes.
                if rate < prior_rate * 0.85 { state.limit = prior_limit; }
                state.hold_until = now + Duration::from_secs(12);
                state.prior_rate = prior_rate;
                self.changed.notify_waiters();
                return;
            }
        }
        state.prior_rate = rate;
        if now < state.hold_until || state.active * 4 < state.limit * 3 || state.limit >= self.maximum { return; }
        let old = state.limit;
        state.limit = (old + 8.max(old)).min(self.maximum);
        state.probing = Some((old, rate, now));
        self.changed.notify_waiters();
    }

    pub(crate) fn wait_seconds(&self) -> u64 {
        self.state.lock().cooldown.saturating_duration_since(Instant::now()).as_secs_f64().ceil() as u64
    }

    pub(crate) fn throttle(&self, delay: Duration) {
        let mut state = self.state.lock();
        // A burst of 429s belongs to one congestion event, not 128 halvings.
        if self.adaptive && state.cooldown <= Instant::now() {
            state.limit = (state.limit / 2).max(self.maximum.min(2));
        }
        state.cooldown = state.cooldown.max(Instant::now() + delay.min(Duration::from_secs(120)));
        state.probing = None;
        state.hold_until = state.cooldown + Duration::from_secs(2);
        state.sampled = Instant::now();
        self.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn admission_respects_limits_and_cancelled_waiters_do_not_leak() {
        let gate = RangeGate::new(1, false);
        let permit = gate.acquire().await;
        assert!(tokio::time::timeout(Duration::from_millis(40), gate.acquire()).await.is_err());
        drop(permit);
        drop(tokio::time::timeout(Duration::from_millis(40), gate.acquire()).await.unwrap());
        assert_eq!(gate.state.lock().active, 0);
    }
    #[test]
    fn throttling_backs_off_once_per_burst_and_fixed_mode_keeps_its_limit() {
        let gate = RangeGate::new(128, true);
        assert_eq!(gate.state.lock().limit, 16);
        gate.throttle(Duration::from_secs(1));
        gate.throttle(Duration::from_secs(1));
        assert_eq!(gate.state.lock().limit, 8);
        assert_eq!(gate.wait_seconds(), 1);
        let now = Instant::now();
        { let mut state = gate.state.lock(); state.cooldown = now; state.hold_until = now; state.sampled = now - Duration::from_secs(2); state.active = 8; }
        gate.observe_at(1024, now);
        assert_eq!(gate.state.lock().limit, 16);
        let fixed = RangeGate::new(32, false);
        fixed.throttle(Duration::from_millis(1));
        assert_eq!(fixed.state.lock().limit, 32);
    }

    #[test]
    fn live_bytes_grow_before_a_range_finishes_then_stop_at_a_bandwidth_plateau() {
        let gate = RangeGate::new(128, true);
        let start = Instant::now();
        { let mut state = gate.state.lock(); state.active = 16; state.sampled = start; }
        gate.observe_at(1000, start + Duration::from_secs(1));
        assert_eq!(gate.state.lock().limit, 32);
        gate.state.lock().active = 32;
        gate.observe_at(2600, start + Duration::from_secs(2));
        assert_eq!(gate.state.lock().limit, 32, "allow new connections to warm up");
        gate.observe_at(4200, start + Duration::from_secs(3));
        assert_eq!(gate.state.lock().limit, 64);
        gate.state.lock().active = 64;
        gate.observe_at(5800, start + Duration::from_secs(4));
        gate.observe_at(7400, start + Duration::from_secs(5));
        assert_eq!(gate.state.lock().limit, 64, "flat bandwidth holds admission without churning healthy sockets");
        gate.observe_at(9000, start + Duration::from_secs(6));
        assert_eq!(gate.state.lock().limit, 64);
    }

    #[test]
    fn stalled_or_draining_transfers_do_not_open_more_connections() {
        let gate = RangeGate::new(128, true);
        let start = Instant::now();
        gate.state.lock().sampled = start;
        gate.observe_at(0, start + Duration::from_secs(1));
        gate.observe_at(1000, start + Duration::from_secs(2));
        assert_eq!(gate.state.lock().limit, 16);
    }

    #[tokio::test]
    async fn concurrent_positional_writes_preserve_every_range() {
        let path = std::env::temp_dir().join(format!("basalt-range-write-{}-{}.bin", std::process::id(), rand::random::<u64>()));
        let file = Arc::new(std::fs::OpenOptions::new().create_new(true).write(true).read(true).open(&path).unwrap());
        file.set_len(32 * 65536).unwrap();
        let jobs = (0..32u64).map(|i| write_range(file.clone(), i * 65536, vec![i as u8; 65536]));
        for result in futures_util::future::join_all(jobs).await { result.unwrap(); }
        sync_ranges(file.clone()).await.unwrap();
        drop(file);
        let bytes = std::fs::read(&path).unwrap();
        for i in 0..32 { assert!(bytes[i * 65536..(i+1) * 65536].iter().all(|b| *b == i as u8)); }
        std::fs::remove_file(path).unwrap();
    }
}
