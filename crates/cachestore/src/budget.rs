//! The cross-kind eviction rule (pure over [`Store`]; a later step runs it on a background thread after
//! writes and every 60 s, never on the render path).
//!
//! - One total for everything regenerable (Settings ▸ Disk ▸ Maximum Disk Cache Size, D-S2).
//! - Each kind keeps its floor; floors that add up to more than the total are scaled down
//!   proportionally.
//! - Over the total, evict in chunks (≤ 256 MB) from the store whose oldest evictable entry is the
//!   oldest, never below its floor, never in-use bytes, and never from a store that's still
//!   indexing.
//! - A [`Store::limit_share`] store (the render cache) isn't evicted by age: it gets the limit
//!   `max(its floor, total − Σ other usage)` and keeps its own LRU inside that share. The other
//!   stores are kept within `total − Σ share floors`, so the share's floor is always room.

use std::collections::BTreeMap;

use crate::config::CacheConfig;
use crate::kind::{Kind, MIB};
use crate::store::Store;

/// Largest single eviction request.
pub const CHUNK: u64 = 256 * MIB;
/// Safety bound on eviction rounds (each round frees a chunk or retires a store).
const MAX_ROUNDS: usize = 1 << 16;

/// The total and the floors in effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    total: u64,
    floors: BTreeMap<Kind, u64>,
}

impl Budget {
    /// `total` bytes for everything, floors from `config` (scaled down proportionally when they
    /// add up to more than `total`).
    ///
    /// Floors left at their defaults scale down proportionally (first) when all
    /// floors add up to more than half the total, so a small total isn't all floors (the default
    /// floors are 38.75 GB); a floor the user set is never scaled for this, nor rewritten.
    pub fn new(total: u64, config: &CacheConfig) -> Budget {
        let mut floors: BTreeMap<Kind, u64> = Kind::ALL.iter().map(|&k| (k, config.floor(k))).collect();
        let all: u128 = floors.values().map(|&f| f as u128).sum();
        let half = u128::from(total / 2);
        if all > half {
            let set: u128 = floors.iter().filter(|(k, _)| config.configured(**k)).map(|(_, &f)| f as u128).sum();
            let defaults = all - set;
            let room = half.saturating_sub(set);
            for (_, f) in floors.iter_mut().filter(|(k, _)| !config.configured(**k)) {
                if let Some(scaled) = (*f as u128 * room).checked_div(defaults) {
                    *f = u64::try_from(scaled).unwrap_or(u64::MAX);
                }
            }
        }
        let sum: u128 = floors.values().map(|&f| f as u128).sum();
        if sum > total as u128 {
            for f in floors.values_mut() {
                *f = u64::try_from(*f as u128 * total as u128 / sum).unwrap_or(u64::MAX);
            }
        }
        Budget { total, floors }
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn floor(&self, kind: Kind) -> u64 {
        self.floors.get(&kind).copied().unwrap_or(0)
    }
}

/// What [`enforce`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Enforced {
    /// Bytes freed per kind (by age; a share store's own trimming isn't counted).
    pub freed: Vec<(Kind, u64)>,
    /// The limit given to the share store (the render cache), if there is one.
    pub render_limit: Option<u64>,
    /// Bytes still wanted afterwards (over the total, or short of `need_free`); 0 when done.
    pub over_after: u64,
}

struct Slot<'a> {
    store: &'a dyn Store,
    bytes: u64,
    evictable: u64,
    retired: bool,
}

/// Apply the budget to `stores`, also freeing `need_free` more bytes (free disk space below the
/// minimum). Bounded: it ends when the goal is met or nothing more can be freed.
pub fn enforce(stores: &[&dyn Store], budget: &Budget, need_free: u64) -> Enforced {
    let mut others: Vec<Slot> = vec![];
    let mut shares: Vec<(&dyn Store, u64)> = vec![];
    for &s in stores {
        let u = s.usage();
        if s.limit_share() {
            shares.push((s, u.bytes));
            continue;
        }
        let keep = budget.floor(s.kind()).max(u.in_use);
        others.push(Slot { store: s, bytes: u.bytes, evictable: if u.indexing { 0 } else { u.bytes.saturating_sub(keep) }, retired: u.indexing });
    }
    let used: u64 = others.iter().map(|o| o.bytes).chain(shares.iter().map(|s| s.1)).fold(0, u64::saturating_add);
    // The most the stores may hold afterwards: the total, or less when `need_free` bytes must go.
    // (not `min(total, used)`, which held a share store that isn't full at its current size
    // and evicted the others to make room for a share floor nobody uses.)
    let target = if need_free > 0 { budget.total.min(used.saturating_sub(need_free)) } else { budget.total };
    // Room kept for the share stores: their floors, or (freeing space) at most what they hold.
    let share_floors: u64 =
        shares.iter().map(|(s, b)| if need_free > 0 { budget.floor(s.kind()).min(*b) } else { budget.floor(s.kind()) }).fold(0, u64::saturating_add);
    let others_target = target.saturating_sub(share_floors);

    let mut freed: BTreeMap<Kind, u64> = BTreeMap::new();
    let mut others_bytes: u64 = others.iter().map(|o| o.bytes).fold(0, u64::saturating_add);
    for _ in 0..MAX_ROUNDS {
        if others_bytes <= others_target {
            break;
        }
        // The store whose oldest evictable entry is the oldest.
        let pick = others
            .iter_mut()
            .filter(|o| !o.retired && o.evictable > 0)
            .filter_map(|o| o.store.oldest_use().map(|t| (t, o)))
            .min_by_key(|(t, _)| *t)
            .map(|(_, o)| o);
        let Some(slot) = pick else { break };
        let want = CHUNK.min(others_bytes - others_target).min(slot.evictable);
        let got = slot.store.evict_oldest(want);
        if got > 0 {
            *freed.entry(slot.store.kind()).or_insert(0) += got;
            slot.bytes = slot.bytes.saturating_sub(got);
            slot.evictable = slot.evictable.saturating_sub(got);
            others_bytes = others_bytes.saturating_sub(got);
        }
        // Less than asked: nothing else can go there.
        if got < want {
            slot.retired = true;
        }
    }
    // Stores whose `oldest_use` was `None` are never picked, so the loop also ends when only they
    // are left.

    let mut render_limit = None;
    let mut projected = others_bytes;
    let room = target.saturating_sub(others_bytes);
    for (i, (s, bytes)) in shares.iter().enumerate() {
        // With several share stores, each keeps the others' floors free.
        let others_floors: u64 = shares.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, (o, _))| budget.floor(o.kind())).fold(0, u64::saturating_add);
        let limit = budget.floor(s.kind()).max(room.saturating_sub(others_floors));
        s.set_limit(limit);
        if render_limit.is_none() {
            render_limit = Some(limit);
        }
        projected = projected.saturating_add((*bytes).min(limit));
    }
    Enforced { freed: freed.into_iter().filter(|(_, n)| *n > 0).collect(), render_limit, over_after: projected.saturating_sub(target) }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::kind::GIB;
    use crate::store::Usage;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    /// A store of (last use in seconds, bytes, pinned) entries.
    struct Fake {
        kind: Kind,
        entries: Mutex<Vec<(u64, u64, bool)>>,
        indexing: bool,
        share: bool,
        limit: AtomicU64,
        calls: AtomicUsize,
    }

    impl Fake {
        fn new(kind: Kind, entries: &[(u64, u64)]) -> Fake {
            let mut e: Vec<(u64, u64, bool)> = entries.iter().map(|&(t, b)| (t, b, false)).collect();
            e.sort_by_key(|x| x.0);
            Fake { kind, entries: Mutex::new(e), indexing: false, share: false, limit: AtomicU64::new(u64::MAX), calls: AtomicUsize::new(0) }
        }
        /// `n` entries of `size` bytes with last uses `start`, `start + 1`, ….
        fn uniform(kind: Kind, n: u64, size: u64, start: u64) -> Fake {
            Fake::new(kind, &(0..n).map(|i| (start + i, size)).collect::<Vec<_>>())
        }
        fn bytes(&self) -> u64 {
            self.entries.lock().unwrap().iter().map(|e| e.1).sum()
        }
        fn pin_first(&self, n: usize) {
            for e in self.entries.lock().unwrap().iter_mut().take(n) {
                e.2 = true;
            }
        }
    }

    impl Store for Fake {
        fn kind(&self) -> Kind {
            self.kind
        }
        fn usage(&self) -> Usage {
            let e = self.entries.lock().unwrap();
            Usage { bytes: e.iter().map(|x| x.1).sum(), entries: e.len() as u64, in_use: e.iter().filter(|x| x.2).map(|x| x.1).sum(), indexing: self.indexing }
        }
        fn oldest_use(&self) -> Option<SystemTime> {
            self.entries.lock().unwrap().iter().find(|x| !x.2).map(|x| UNIX_EPOCH + Duration::from_secs(x.0))
        }
        fn evict_oldest(&self, bytes: u64) -> u64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut e = self.entries.lock().unwrap();
            let mut freed = 0;
            while freed < bytes {
                let Some(i) = e.iter().position(|x| !x.2) else { break };
                freed += e.remove(i).1;
            }
            freed
        }
        fn purge(&self) -> u64 {
            self.evict_oldest(u64::MAX)
        }
        fn limit_share(&self) -> bool {
            self.share
        }
        fn set_limit(&self, b: u64) {
            self.limit.store(b, Ordering::Relaxed);
        }
    }

    /// Every floor 0 except the given ones (GB).
    fn floors(gb: &[(Kind, f64)]) -> CacheConfig {
        let mut c = CacheConfig::default();
        for k in Kind::ALL {
            c.set_floor(k, Some(0.0));
        }
        for &(k, v) in gb {
            c.set_floor(k, Some(v));
        }
        c
    }

    #[test]
    fn cross_kind_lru_picks_the_oldest_kind() {
        let depth = Fake::uniform(Kind::Depth, 4, GIB, 100);
        let flow = Fake::uniform(Kind::Flow, 4, GIB, 200);
        let thumbs = Fake::uniform(Kind::Thumbs, 4, GIB, 50);
        thumbs.pin_first(4);
        let b = Budget::new(10 * GIB, &floors(&[]));
        let r = enforce(&[&depth, &flow, &thumbs], &b, 0);
        // 12 GB used, 2 GB over: the two oldest depth entries go (thumbs are older but in use).
        assert_eq!(r.freed, vec![(Kind::Depth, 2 * GIB)]);
        assert_eq!(r.over_after, 0);
        assert_eq!(r.render_limit, None);
        assert_eq!((depth.bytes(), flow.bytes(), thumbs.bytes()), (2 * GIB, 4 * GIB, 4 * GIB));
        // Interleaved ages: eviction alternates by age across kinds.
        let a = Fake::new(Kind::Depth, &[(1, GIB), (3, GIB), (5, GIB)]);
        let c = Fake::new(Kind::Flow, &[(2, GIB), (4, GIB), (6, GIB)]);
        let r = enforce(&[&a, &c], &Budget::new(2 * GIB, &floors(&[])), 0);
        assert_eq!(r.freed, vec![(Kind::Depth, 2 * GIB), (Kind::Flow, 2 * GIB)]);
        assert_eq!(a.oldest_use(), Some(UNIX_EPOCH + Duration::from_secs(5)));
        assert_eq!(c.oldest_use(), Some(UNIX_EPOCH + Duration::from_secs(6)));
    }

    #[test]
    fn floors_and_in_use_bytes_are_respected() {
        // Depth is older but keeps its 4 GB floor; the newer flow entries go instead.
        let depth = Fake::uniform(Kind::Depth, 10, GIB, 0);
        let flow = Fake::uniform(Kind::Flow, 6, GIB, 100);
        let b = Budget::new(5 * GIB, &floors(&[(Kind::Depth, 4.0)]));
        assert_eq!(b.floor(Kind::Depth), 4 * GIB);
        let r = enforce(&[&depth, &flow], &b, 0);
        assert_eq!(r.freed, vec![(Kind::Depth, 6 * GIB), (Kind::Flow, 5 * GIB)]);
        assert_eq!((depth.bytes(), flow.bytes()), (4 * GIB, GIB));
        assert_eq!(r.over_after, 0);
        // A second store's floor: 8 GB used, flow's last 1 GB and 2 GB of thumbs go, the floors
        // keep 5 GB.
        let thumbs = Fake::uniform(Kind::Thumbs, 3, GIB, 300);
        let r = enforce(&[&depth, &flow, &thumbs], &Budget::new(5 * GIB, &floors(&[(Kind::Depth, 4.0), (Kind::Thumbs, 1.0)])), 0);
        assert_eq!(r.freed, vec![(Kind::Flow, GIB), (Kind::Thumbs, 2 * GIB)]);
        assert_eq!((depth.bytes(), flow.bytes(), thumbs.bytes()), (4 * GIB, 0, GIB));
        assert_eq!(r.over_after, 0);
        // In use beats age: 6 pinned entries stay even with a zero floor.
        let flow = Fake::uniform(Kind::Flow, 10, GIB, 0);
        flow.pin_first(6);
        let r = enforce(&[&flow], &Budget::new(0, &floors(&[])), 0);
        assert_eq!(r.freed, vec![(Kind::Flow, 4 * GIB)]);
        assert_eq!(flow.bytes(), 6 * GIB);
        assert_eq!(r.over_after, 6 * GIB);
    }

    #[test]
    fn over_limit_eviction_converges() {
        let kinds = [Kind::Depth, Kind::Upscale, Kind::Flow, Kind::Drawings, Kind::Thumbs];
        let stores: Vec<Fake> = kinds.iter().enumerate().map(|(i, &k)| Fake::uniform(k, 400, 37 * MIB + i as u64, i as u64 * 7)).collect();
        let refs: Vec<&dyn Store> = stores.iter().map(|s| s as &dyn Store).collect();
        let used: u64 = stores.iter().map(Fake::bytes).sum();
        let b = Budget::new(used / 3, &floors(&[(Kind::Depth, 1.0)]));
        let r = enforce(&refs, &b, 0);
        let after: u64 = stores.iter().map(Fake::bytes).sum();
        assert_eq!(r.over_after, 0);
        assert!(after <= used / 3, "{after} > {}", used / 3);
        assert!(after + 40 * MIB > used / 3, "stops near the total, not far below it");
        assert!(stores[0].bytes() >= GIB);
        // Bounded: about one call per chunk, never a spin.
        let calls: usize = stores.iter().map(|s| s.calls.load(Ordering::Relaxed)).sum();
        assert!(calls < 400, "{calls} eviction calls");
        // Nothing evictable left at all: one call returns with over_after set.
        let pinned = Fake::uniform(Kind::Depth, 3, GIB, 0);
        pinned.pin_first(3);
        let r = enforce(&[&pinned], &Budget::new(GIB, &floors(&[])), 0);
        assert_eq!((r.freed, r.over_after), (vec![], 2 * GIB));
        // need_free frees beyond the total.
        let d = Fake::uniform(Kind::Depth, 10, GIB, 0);
        let r = enforce(&[&d], &Budget::new(100 * GIB, &floors(&[])), 3 * GIB);
        assert_eq!(r.freed, vec![(Kind::Depth, 3 * GIB)]);
        assert_eq!(r.over_after, 0);
    }

    #[test]
    fn the_render_share_follows_total_minus_others() {
        let mut render = Fake::uniform(Kind::Render, 80, GIB, 0);
        render.share = true;
        let depth = Fake::uniform(Kind::Depth, 30, GIB, 500);
        let b = Budget::new(100 * GIB, &floors(&[(Kind::Render, 20.0)]));
        let r = enforce(&[&render, &depth], &b, 0);
        assert_eq!(r.freed, vec![], "the others fit in total - render floor");
        assert_eq!(r.render_limit, Some(70 * GIB));
        assert_eq!(render.limit.load(Ordering::Relaxed), 70 * GIB);
        assert_eq!(render.calls.load(Ordering::Relaxed), 0, "the share store isn't evicted by age");
        assert_eq!(r.over_after, 0);
        // Others too big: they shrink to total - render floor, render gets its floor.
        let depth = Fake::uniform(Kind::Depth, 90, GIB, 500);
        let r = enforce(&[&render, &depth], &b, 0);
        assert_eq!(r.freed, vec![(Kind::Depth, 10 * GIB)]);
        assert_eq!(r.render_limit, Some(20 * GIB));
        assert_eq!(depth.bytes(), 80 * GIB);
        // need_free comes out of the render share when the others are within theirs.
        let depth = Fake::uniform(Kind::Depth, 30, GIB, 500);
        let r = enforce(&[&render, &depth], &b, 15 * GIB);
        // 110 used − 15 = 95 → render limit 95 − 30 = 65.
        assert_eq!(r.render_limit, Some(65 * GIB));
        assert_eq!(r.freed, vec![]);
    }

    #[test]
    fn a_share_that_is_not_full_gets_total_minus_others() {
        // An empty render cache got only its floor (the target was
        // min(total, used)), and the others were evicted to make room for that floor.
        let mut render = Fake::uniform(Kind::Render, 0, GIB, 0);
        render.share = true;
        let depth = Fake::uniform(Kind::Depth, 30, GIB, 500);
        let b = Budget::new(100 * GIB, &floors(&[(Kind::Render, 20.0)]));
        let r = enforce(&[&render, &depth], &b, 0);
        assert_eq!(r.freed, vec![], "30 GB of depth fits beside the 20 GB render floor");
        assert_eq!(r.render_limit, Some(70 * GIB));
        assert_eq!(depth.bytes(), 30 * GIB);
        assert_eq!(r.over_after, 0);
        // Freeing space with an empty render cache doesn't reserve its unused floor.
        let r = enforce(&[&render, &depth], &b, 5 * GIB);
        assert_eq!(r.freed, vec![(Kind::Depth, 5 * GIB)]);
        assert_eq!(r.render_limit, Some(20 * GIB), "the floor stays the share's minimum");
        assert_eq!(r.over_after, 0);
    }

    #[test]
    fn floors_larger_than_the_total_scale() {
        let b = Budget::new(60 * GIB, &floors(&[(Kind::Depth, 60.0), (Kind::Flow, 60.0)]));
        assert_eq!(b.floor(Kind::Depth), 30 * GIB);
        assert_eq!(b.floor(Kind::Flow), 30 * GIB);
        assert_eq!(b.floor(Kind::Thumbs), 0);
        let b = Budget::new(GIB, &CacheConfig::default());
        let sum: u64 = Kind::ALL.iter().map(|&k| b.floor(k)).sum();
        assert!(sum <= GIB);
        assert!(b.floor(Kind::Render) > b.floor(Kind::Depth));
        // Floors that fit stay as configured.
        let b = Budget::new(100 * GIB, &CacheConfig::default());
        assert_eq!(b.floor(Kind::Render), 20 * GIB);
        assert_eq!(b.total(), 100 * GIB);
    }

    #[test]
    fn an_indexing_store_is_left_alone() {
        let mut depth = Fake::uniform(Kind::Depth, 5, GIB, 0);
        depth.indexing = true;
        let flow = Fake::uniform(Kind::Flow, 5, GIB, 100);
        let r = enforce(&[&depth, &flow], &Budget::new(7 * GIB, &floors(&[])), 0);
        assert_eq!(r.freed, vec![(Kind::Flow, 3 * GIB)]);
        assert_eq!(depth.calls.load(Ordering::Relaxed), 0);
        assert_eq!(depth.bytes(), 5 * GIB);
        assert_eq!(r.over_after, 0);
    }

    /// Default floors (38.75 GB) scale down to half a small total, in proportion;
    /// a floor the user set stays and the others share what is left; a large total leaves them.
    #[test]
    fn default_floors_scale_to_half_a_small_total() {
        let c = CacheConfig::default();
        let sum = |b: &Budget| Kind::ALL.iter().map(|k| b.floor(*k)).sum::<u64>();
        let b = Budget::new(100 * GIB, &c);
        assert_eq!(b.floor(Kind::Render), 20 * GIB, "38.75 GB is under half of 100 GB");
        assert_eq!(sum(&b), 38 * GIB + 3 * GIB / 4);
        let b = Budget::new(20 * GIB, &c);
        assert!(sum(&b) <= 10 * GIB && sum(&b) > 10 * GIB - 64, "{}", sum(&b));
        assert_eq!(b.floor(Kind::Render), (20 * GIB as u128 * (10 * GIB) as u128 / (38 * GIB + 3 * GIB / 4) as u128) as u64);
        assert_eq!(b.floor(Kind::ConformedAudio), 0);
        let mut set = CacheConfig::default();
        set.set_floor(Kind::Depth, Some(6.0));
        let b = Budget::new(20 * GIB, &set);
        assert_eq!(b.floor(Kind::Depth), 6 * GIB, "the user's floor stays");
        assert!(sum(&b) <= 10 * GIB && sum(&b) > 10 * GIB - 64);
        assert!(set.configured(Kind::Depth) && !set.configured(Kind::Render));
        assert_eq!(set.floor(Kind::Render), 20 * GIB, "the setting isn't rewritten");
        // A user floor past half the total: the defaults get nothing, the old rule caps the rest.
        set.set_floor(Kind::Depth, Some(30.0));
        let b = Budget::new(20 * GIB, &set);
        assert_eq!(b.floor(Kind::Render), 0);
        assert_eq!(b.floor(Kind::Depth), 20 * GIB);
    }
}
