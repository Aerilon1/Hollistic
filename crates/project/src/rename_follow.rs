//! Renaming a Project item renames the layers and Edit-view clips that still carry
//! its old name (`a`, and its numbered copies `a 2`, `a 3`, ...), in every composition and
//! sequence. A layer the user named otherwise (`Hero`) is left alone.

use crate::item::counter_of;
use crate::{ItemId, Project};

/// The name layer `layer_name` takes when its item goes from `old` to `new`; `None` when the
/// layer's name isn't the item's name or a numbered copy of it (as `numbered_name` makes them).
pub fn follow_name(layer_name: &str, old: &str, new: &str) -> Option<String> {
    if layer_name == old {
        return Some(new.to_string());
    }
    let (stem, first, _) = counter_of(old);
    let tail = layer_name.strip_prefix(stem.as_str())?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) || tail.parse::<u64>().ok()? < first {
        return None;
    }
    let (new_stem, ..) = counter_of(new);
    let plain = new_stem == format!("{} ", new.trim_end());
    Some(if plain { format!("{new_stem}{tail}") } else { format!("{} {tail}", new.trim_end()) })
}

impl Project {
    /// Rename item `id` to `name` and every layer that carries the item's old name or a numbered
    /// copy of it (see [`follow_name`]). Returns how many layers followed; `None` without the item.
    pub fn rename_item(&mut self, id: ItemId, name: &str) -> Option<usize> {
        let old = std::mem::replace(&mut self.item_mut(id)?.name, name.to_string());
        if old == name {
            return Some(0);
        }
        let mut renames = Vec::new();
        for (cid, comp) in self.comps() {
            for l in comp.layers.iter().filter(|l| l.source.item() == Some(id)) {
                if let Some(n) = follow_name(&l.name, &old, name) {
                    renames.push((*cid, l.id, n));
                }
            }
        }
        let n = renames.len();
        for (cid, lid, new) in renames {
            if let Some(l) = self.comp_mut(cid).and_then(|c| c.layer_mut(lid)) {
                l.name = new;
            }
        }
        Some(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_follow_an_items_name_with_their_counter() {
        assert_eq!(follow_name("a", "a", "b").as_deref(), Some("b"));
        assert_eq!(follow_name("a 2", "a", "b").as_deref(), Some("b 2"));
        assert_eq!(follow_name("a 12", "a", "b").as_deref(), Some("b 12"));
        assert_eq!(follow_name("Hero", "a", "b"), None);
        assert_eq!(follow_name("a 1", "a", "b"), None, "copies count from 2");
        assert_eq!(follow_name("a b", "a", "b"), None);
        // A padded counter keeps its digits.
        assert_eq!(follow_name("s05", "s04", "dana").as_deref(), Some("dana 05"));
        assert_eq!(follow_name("s04", "s04", "dana").as_deref(), Some("dana"));
        assert_eq!(follow_name("s03", "s04", "dana"), None, "below the item's own number");
        // The new name ends in digits: the counter is set off by a space.
        assert_eq!(follow_name("a 2", "a", "b7").as_deref(), Some("b7 2"));
    }
}
