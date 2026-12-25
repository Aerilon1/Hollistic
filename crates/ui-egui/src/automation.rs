//! Automation registry: every interactive element registers a stable id and its screen rect each
//! frame, so agents can click/drag by id (`ui.click {id:"edit.clip.3.video"}`) and
//! `ui.inspect` can report the full on-screen widget tree.

use egui::Rect;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Element {
    pub id: String,
    pub label: String,
    pub rect: [f32; 4],
    #[serde(skip)]
    pub(crate) response_id: Option<egui::Id>,
}

pub struct Registry {
    pub elements: Vec<Element>,
    /// Last frame's elements (for lookups from control handlers between frames).
    pub previous: Vec<Element>,
    // Two frames old: never visible to automation lookups. Reuse the backing
    // allocations while rebuilding dense keyframe rows without retaining stale ids.
    spare: Vec<Element>,
    enabled: bool,
}

impl Default for Registry {
    fn default() -> Self {
        Self { elements: Vec::new(), previous: Vec::new(), spare: Vec::new(), enabled: true }
    }
}

impl Registry {
    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        self.enabled = enabled;
        if !enabled {
            self.elements.clear();
            self.previous.clear();
        }
    }
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
    pub fn add(&mut self, id: &str, rect: Rect, label: &str) {
        if !self.enabled {
            return;
        }
        self.add_fmt(format_args!("{id}"), rect, label);
    }

    pub(crate) fn add_fmt(&mut self, id: std::fmt::Arguments<'_>, rect: Rect, label: &str) {
        use std::fmt::Write as _;
        let mut element = self.spare.pop().filter(|old| old.id.capacity() <= 4096 && old.label.capacity() <= 4096).unwrap_or_else(|| Element {
            id: String::with_capacity(36),
            label: String::new(),
            rect: [0.; 4],
            response_id: None,
        });
        element.id.clear();
        if element.id.write_fmt(id).is_err() {
            return;
        }
        if element.label != label {
            element.label.clear();
            element.label.push_str(label);
        }
        element.rect = [rect.min.x, rect.min.y, rect.width(), rect.height()];
        element.response_id = None;
        self.elements.push(element);
    }
    /// Bind an automation name to the widget that actually receives keyboard input.
    pub fn add_response(&mut self, id: &str, response: &egui::Response, label: &str) {
        if !self.enabled {
            return;
        }
        self.add(id, response.rect, label);
        if let Some(element) = self.elements.last_mut() {
            element.response_id = Some(response.id);
        }
    }
    pub fn begin_frame(&mut self) {
        if !self.enabled {
            self.elements.clear();
            self.previous.clear();
            return;
        }
        self.spare.clear();
        // Drop oversized storage after leaving a dense view.
        if self.spare.capacity() > self.elements.len().saturating_mul(4).max(4096) {
            self.spare = Vec::new();
        }
        std::mem::swap(&mut self.spare, &mut self.previous);
        std::mem::swap(&mut self.previous, &mut self.elements);
    }
    pub fn find(&self, id: &str) -> Option<&Element> {
        self.previous.iter().chain(self.elements.iter()).find(|e| e.id == id)
    }
    /// Elements whose id starts with a prefix.
    pub fn query(&self, prefix: &str) -> Vec<&Element> {
        self.previous.iter().filter(|e| e.id.starts_with(prefix)).collect()
    }
    /// The most recent complete frame's elements: those registered since the
    /// last [`Self::begin_frame`] once a frame has drawn any (a control request is handled
    /// between frames), else the frame before's.
    pub fn latest(&self) -> &[Element] {
        if self.elements.is_empty() { &self.previous } else { &self.elements }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_registry_skips_allocations() {
        let mut r = Registry::default();
        assert!(r.is_enabled());
        r.add("a", Rect::NOTHING, "A");
        assert_eq!(r.elements.len(), 1);
        r.set_enabled(false);
        assert!(!r.is_enabled());
        assert!(r.elements.is_empty());
        r.add("b", Rect::NOTHING, "B");
        r.begin_frame();
        assert!(r.elements.is_empty() && r.previous.is_empty());
        r.set_enabled(true);
        r.add("c", Rect::NOTHING, "C");
        assert_eq!(r.elements.len(), 1);
    }
}

#[test]
fn recycled_entries_replace_every_field_and_retain_one_frame_of_history() {
    let mut registry = Registry::default();
    let old = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(12., 14.));
    registry.add("old", old, "Old label");
    registry.elements[0].response_id = Some(egui::Id::unique("old-widget"));
    registry.begin_frame();
    registry.add("previous", old, "Previous");
    assert!(registry.find("old").is_some());
    registry.begin_frame();
    assert!(registry.find("old").is_none());
    let rect = old.translate(egui::vec2(3., 4.));
    registry.add_fmt(format_args!("timeline.key.{}.{}", 123, -9), rect, "Opacity key");
    let e = registry.find("timeline.key.123.-9").unwrap();
    assert_eq!(e.label, "Opacity key");
    assert_eq!(e.rect, [3., 4., 12., 14.]);
    assert!(e.response_id.is_none());
    assert_eq!(registry.query("previous").len(), 1);
    registry.begin_frame();
    assert!(registry.find("previous").is_none());
    assert_eq!(registry.query("timeline.key.").len(), 1);
    registry.begin_frame();
    assert!(registry.find("timeline.key.123.-9").is_none());
}
