//! A worker request's priority, host side: the class and rank the worker orders
//! its model lane by (`effectcraft_ml_protocol::Sched`, see `ml::sched`), plus a label for the
//! AI queue view that stays in the host (it is never sent).
//!
//! [`of`] maps a frame job's [`Ticket`] to a class: the viewer's frame (rank
//! [`RANK_VIEWER`]) is `viewer`; a render without a ticket or with [`RANK_UNTAGGED`] (exports,
//! the CLI, effects run outside a frame job such as Generate Depth Map Layer's bake or Detect
//! Objects) is `export`; a background frame (rank ≥ 2, its distance ahead of the playhead) is
//! `prefetch` with that rank. The rank sent is a snapshot: a ticket re-ranks as the playhead
//! moves, a request already sent keeps the rank it went with. Features the user started (Auto
//! Captions, Speech Studio, analyses) pass [`Sched::user`]; warming a model is
//! [`Sched::prefetch`].

use std::borrow::Cow;

pub use effectcraft_ml_protocol::Class;
use effectcraft_render::ai::{RANK_UNTAGGED, RANK_VIEWER, Ticket};

/// A request's priority and what the queue view calls it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sched {
    pub class: Class,
    pub rank: u64,
    /// "AI frames", "Auto Captions"… (host only).
    pub label: Cow<'static, str>,
}

/// The rank [`Sched::prefetch`] sends: after every look-ahead frame.
pub const PREFETCH_RANK: u64 = u64::MAX;

/// The class of a request made under `ticket` (see the module docs).
pub fn of(ticket: Option<&Ticket>, label: impl Into<Cow<'static, str>>) -> Sched {
    let label = label.into();
    match ticket.map_or(RANK_UNTAGGED, Ticket::rank) {
        RANK_VIEWER => Sched { class: Class::Viewer, rank: RANK_VIEWER, label },
        RANK_UNTAGGED => Sched { class: Class::Export, rank: RANK_UNTAGGED, label },
        rank => Sched { class: Class::Prefetch, rank, label },
    }
}

impl Sched {
    /// Work the user started and waits for.
    pub fn user(label: impl Into<Cow<'static, str>>) -> Sched {
        Sched { class: Class::User, rank: 0, label: label.into() }
    }

    /// Work done ahead in case it is wanted (warming a model).
    pub fn prefetch(label: impl Into<Cow<'static, str>>) -> Sched {
        Sched { class: Class::Prefetch, rank: PREFETCH_RANK, label: label.into() }
    }

    /// What goes on the wire (no label).
    pub fn wire(&self) -> effectcraft_ml_protocol::Sched {
        effectcraft_ml_protocol::Sched { class: self.class, rank: self.rank, editor_cap: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_render::ai::rank_ahead;

    #[test]
    fn tickets_map_to_classes() {
        let at = |rank: u64| of(Some(&Ticket::new(rank)), "AI frames");
        assert_eq!(at(RANK_VIEWER), Sched { class: Class::Viewer, rank: 0, label: "AI frames".into() });
        assert_eq!((at(RANK_UNTAGGED).class, at(RANK_UNTAGGED).rank), (Class::Export, 1));
        assert_eq!((of(None, "AI depth").class, of(None, "AI depth").rank), (Class::Export, 1));
        assert_eq!((at(rank_ahead(0)).class, at(rank_ahead(0)).rank), (Class::Prefetch, 2));
        assert_eq!((at(rank_ahead(30)).class, at(rank_ahead(30)).rank), (Class::Prefetch, 32));
        // A ticket re-ranked later: the class follows its rank at the time of asking.
        let t = Ticket::new(rank_ahead(4));
        assert_eq!(of(Some(&t), "x").class, Class::Prefetch);
        t.set_rank(RANK_VIEWER);
        assert_eq!(of(Some(&t), "x").class, Class::Viewer);
        assert_eq!(Sched::user("Auto Captions"), Sched { class: Class::User, rank: 0, label: "Auto Captions".into() });
        assert_eq!(Sched::prefetch("Speech Studio").class, Class::Prefetch);
        assert_eq!(Sched::user("Auto Clip").wire(), effectcraft_ml_protocol::Sched { class: Class::User, rank: 0, editor_cap: None });
    }
}
