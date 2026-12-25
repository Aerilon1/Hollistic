//! What the budget needs from every cache, generic or adapter.

use std::time::SystemTime;

use crate::kind::Kind;

/// A store's size right now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub bytes: u64,
    pub entries: u64,
    /// Pinned bytes (never evicted or purged).
    pub in_use: u64,
    /// The index is still being rebuilt from the folder: `bytes` and `entries` are incomplete,
    /// and the budget leaves the store alone.
    pub indexing: bool,
}

/// One cache under the shared budget.
pub trait Store: Send + Sync {
    fn kind(&self) -> Kind;
    fn usage(&self) -> Usage;
    /// The last use of the oldest entry that could be evicted (`None`: nothing evictable).
    fn oldest_use(&self) -> Option<SystemTime>;
    /// Delete unpinned entries, oldest first, until at least `bytes` are freed (or nothing is
    /// left to delete). Returns the bytes freed.
    fn evict_oldest(&self, bytes: u64) -> u64;
    /// Delete every unpinned entry. Returns the bytes freed.
    fn purge(&self) -> u64;
    /// The store keeps its own LRU inside a limit the budget sets (the render cache) instead of
    /// being evicted by age.
    fn limit_share(&self) -> bool {
        false
    }
    /// The limit of a [`Store::limit_share`] store.
    fn set_limit(&self, _: u64) {}
}
