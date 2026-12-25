//! Memo keys that a recycled address can't fool.
//!
//! A memo that remembers `Arc::as_ptr(&x)` of a result's input without holding the `Arc` goes
//! stale: once the `Arc` is freed, the next allocation of the same size can land at the same
//! address, and the memo hands back the old result for a different value (the histogram of an
//! earlier frame, the outline of an earlier cel, the waveform hash of an earlier comp). An
//! [`ArcKey`] keeps a `Weak` instead: a live `Weak` keeps the allocation reserved (only the value
//! is dropped), so no other `Arc` can be given its address while the key exists.

use std::sync::{Arc, Weak};

/// Which `Arc` a memo was made for. Equal only to that very allocation, never to a later one that
/// reuses its address.
#[derive(Debug)]
pub struct ArcKey<T: ?Sized>(Weak<T>);

impl<T: ?Sized> ArcKey<T> {
    pub fn of(a: &Arc<T>) -> Self {
        Self(Arc::downgrade(a))
    }

    /// Whether `a` is the allocation this key was made of.
    pub fn is(&self, a: &Arc<T>) -> bool {
        Weak::ptr_eq(&self.0, &Arc::downgrade(a))
    }
}

impl<T: ?Sized> Clone for ArcKey<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: ?Sized> PartialEq for ArcKey<T> {
    fn eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }
}

/// Whether `keys` are exactly the allocations of `now`, in order.
pub fn all_are<T: ?Sized>(keys: &[ArcKey<T>], now: &[Arc<T>]) -> bool {
    keys.len() == now.len() && keys.iter().zip(now).all(|(k, a)| k.is(a))
}

type Histogram = Arc<[[u32; 256]; 5]>;

/// The histogram of the displayed frame `img`, made again when the frame is another allocation.
pub fn histogram(ctx: &egui::Context, img: &Arc<egui::ColorImage>) -> Histogram {
    let id = egui::Id::unique("ec-histogram");
    if let Some((k, h)) = ctx.data(|d| d.get_temp::<(ArcKey<egui::ColorImage>, Histogram)>(id))
        && k.is(img)
    {
        return h;
    }
    let h = Arc::new(super::fx_widgets::histogram(img));
    ctx.data_mut(|d| d.insert_temp(id, (ArcKey::of(img), h.clone())));
    h
}

/// The texture memo `id` (the texture `make` drew of `of` under `key`, made
/// again when `key` changes or `of` is another allocation (the viewer's display and snapshot
/// textures).
pub fn texture<T: ?Sized + Send + Sync + 'static>(
    ctx: &egui::Context,
    id: egui::Id,
    of: &Arc<T>,
    key: u64,
    make: impl FnOnce() -> egui::TextureHandle,
) -> egui::TextureHandle {
    if let Some((k, a, t)) = ctx.data(|d| d.get_temp::<(u64, ArcKey<T>, egui::TextureHandle)>(id))
        && k == key
        && a.is(of)
    {
        return t;
    }
    let t = make();
    ctx.data_mut(|d| d.insert_temp(id, (key, ArcKey::of(of), t.clone())));
    t
}
