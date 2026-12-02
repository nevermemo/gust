//! The parameters whose values the device may not hold (plan m14.s2cs): the bookkeeping behind the extent records of
//! frames recorded into a caller's encoder.
//!
//! Every frame the batch begins has a number, in begin order. A parameter that a frame set and that the device may not
//! hold is an entry `(parameter, need)`: the entry goes away when a frame with a number at or above `need` is known to
//! have run its encoder whole. A reported frame `k` gives its `set`s need `k` (its own encoder carries the records); a
//! frame that was dropped, or whose submission failed, gives them need `k + 1`, because no confirmation of `k` can come
//! (the caller may still submit its encoder, which would write the value the host discarded) and only a later frame's
//! record puts the host's value back. Marking an entry again keeps the larger need.

use super::WATCHED_FRAMES;

/// The stale entries of a batch.
#[derive(Debug, Default, Clone)]
pub(crate) struct Stale {
    entries: Vec<(usize, u64)>,
}

impl Stale {
    /// Remember that the device may not hold the value of each of `ids`, until a frame numbered `need` or later has run.
    pub(crate) fn mark(&mut self, ids: impl Iterator<Item = usize>, need: u64) {
        for id in ids {
            match self.entries.iter_mut().find(|(known, _)| *known == id) {
                Some((_, kept)) => *kept = (*kept).max(need),
                None => self.entries.push((id, need)),
            }
        }
    }

    /// A frame numbered `frame` ran its encoder whole: every entry with a need up to `frame` was recorded by it or by a
    /// frame before it, and goes away.
    pub(crate) fn confirm(&mut self, frame: u64) {
        self.entries.retain(|&(_, need)| need > frame);
    }

    /// Whether a confirmation of the frame numbered `frame` would remove an entry.
    pub(crate) fn clears(&self, frame: u64) -> bool {
        self.entries.iter().any(|&(_, need)| need <= frame)
    }

    /// Whether a reported encoded frame numbered `frame` joins the watch, which already holds `watched` frames: only
    /// while an entry is left that its confirmation would remove, and only below the cap (the oldest frames are kept,
    /// so an answer that is slow to come cannot starve the list, and the batch keeps at most `WATCHED_FRAMES`
    /// submissions alive).
    pub(crate) fn admits_watch(&self, frame: u64, watched: usize) -> bool {
        self.clears(frame) && watched < WATCHED_FRAMES
    }

    /// Whether the entry of `id` exists.
    pub(crate) fn contains(&self, id: usize) -> bool {
        self.entries.iter().any(|&(known, _)| known == id)
    }

    /// No entry.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The need of the entry of `id`, if there is one.
    #[cfg(test)]
    fn need(&self, id: usize) -> Option<u64> {
        self.entries
            .iter()
            .find(|&&(known, _)| known == id)
            .map(|&(_, need)| need)
    }
}

#[cfg(test)]
mod tests {
    use super::Stale;

    #[test]
    fn a_confirmation_clears_the_entries_of_its_frame_and_the_ones_before() {
        let mut stale = Stale::default();
        stale.mark([1].into_iter(), 3);
        stale.mark([2].into_iter(), 4);
        stale.confirm(3);
        assert!(!stale.contains(1));
        assert_eq!(stale.need(2), Some(4), "need 4 waits for frame 4");
        stale.confirm(4);
        assert!(stale.is_empty());
    }

    #[test]
    fn a_second_mark_keeps_the_larger_need() {
        let mut stale = Stale::default();
        stale.mark([7].into_iter(), 5);
        stale.mark([7].into_iter(), 3);
        assert_eq!(stale.need(7), Some(5));
        stale.mark([7].into_iter(), 9);
        assert_eq!(stale.need(7), Some(9));
    }

    #[test]
    fn a_frame_confirmed_late_leaves_the_set_of_a_later_frame() {
        // Frame 3 sets the parameter and runs; frame 4 sets it again and is refused (reported, never confirmed): the
        // confirmation of 3 comes late and must not clear what frame 4 may have left on the device.
        let mut stale = Stale::default();
        stale.mark([0].into_iter(), 3);
        stale.mark([0].into_iter(), 4);
        stale.confirm(3);
        assert_eq!(stale.need(0), Some(4));
        stale.confirm(4);
        assert!(stale.is_empty());
    }

    #[test]
    fn a_dropped_frame_needs_a_frame_after_it() {
        // Frame 5 is dropped: its encoder may still be submitted, so the value on the device is its own until a frame
        // after it records the host's. A confirmation of frame 5 itself (it has none) or of an earlier one is not enough.
        let mut stale = Stale::default();
        stale.mark([2].into_iter(), 5 + 1);
        stale.confirm(5);
        assert!(stale.contains(2));
        stale.confirm(6);
        assert!(!stale.contains(2));
    }

    #[test]
    fn the_watch_admits_at_most_four_frames() {
        // A device that never answers (`None`) leaves every reported frame watched: the cap keeps the oldest four and
        // refuses the fifth and every one after it, while the entry stays.
        let mut stale = Stale::default();
        stale.mark([1].into_iter(), 1);
        let mut watched = 0;
        for frame in 1..=8 {
            if stale.admits_watch(frame, watched) {
                watched += 1;
            }
        }
        assert_eq!(watched, 4);
        assert!(stale.admits_watch(5, 3));
        assert!(!stale.admits_watch(5, 4));
        assert!(
            !Stale::default().admits_watch(5, 0),
            "nothing to clear, nothing watched"
        );
    }

    #[test]
    fn a_confirmation_reports_whether_it_would_clear() {
        let mut stale = Stale::default();
        assert!(!stale.clears(10));
        stale.mark([1].into_iter(), 4);
        assert!(!stale.clears(3));
        assert!(stale.clears(4));
        assert!(stale.clears(9));
    }
}
