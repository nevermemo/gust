//! [`DoubleBuffer`]: two buffers that swap roles each step (slice m14.dbuf, D232).
//!
//! A frame that reads what the last frame wrote needs two buffers: one to read, one to write, exchanged after the
//! step. `DoubleBuffer` is the host-side half of that: it owns the two buffers and the step counter that says which is
//! which. It holds no GPU object itself and is generic over the buffer type, so the same type pairs a device's
//! buffers and the CPU twin's (`gust::cpu::CpuBuffer`) and the twin runs the very parity rule the device runs.

/// Two buffers that swap roles each step: [`read`](Self::read) holds the newest data and [`write`](Self::write) is the
/// one the next step fills.
///
/// The rule is one counter. After `steps` steps the buffer at index `steps % 2` is the read side and the other is the
/// write side; [`flip`](Self::flip) adds one. The counter wraps at `u64::MAX`; 2^64 is even, so
/// the roles keep alternating across the wrap.
///
/// Who flips is the caller's loop or the runtime helper that records a step (`gust_wgpu::PairedBatch`). The counter
/// moves when a step is recorded, never when it is submitted or finishes; a step that was recorded and then dropped
/// is taken back with [`set_steps`](Self::set_steps).
///
/// ```
/// use gust::DoubleBuffer;
///
/// let mut pair = DoubleBuffer::new(vec![1, 2, 3], vec![0; 3]);
/// for _ in 0..3 {
///     let (read, write) = pair.read_write();
///     for (out, value) in write.iter_mut().zip(read) {
///         *out = value + 1;
///     }
///     pair.flip();
/// }
/// assert_eq!(pair.read(), &[4, 5, 6]);
/// assert_eq!(pair.steps(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct DoubleBuffer<B> {
    buffers: [B; 2],
    steps: u64,
}

impl<B> DoubleBuffer<B> {
    /// A pair at step 0: `first` is the read side (the starting data) and `second` the write side.
    pub const fn new(first: B, second: B) -> Self {
        Self {
            buffers: [first, second],
            steps: 0,
        }
    }

    /// The buffer that holds the newest data: index `steps % 2`.
    pub const fn read(&self) -> &B {
        &self.buffers[self.read_index()]
    }

    /// The buffer the next step writes: the one [`read`](Self::read) is not.
    pub const fn write(&self) -> &B {
        &self.buffers[1 - self.read_index()]
    }

    /// The read side and the write side together, the write side mutably (for a twin or a host loop that fills it).
    pub const fn read_write(&mut self) -> (&B, &mut B) {
        let reads_first = self.read_index() == 0;
        let [first, second] = &mut self.buffers;
        if reads_first {
            (&*first, second)
        } else {
            (&*second, first)
        }
    }

    /// The buffers in creation order, index 0 and index 1, whatever the parity.
    pub const fn buffers(&self) -> &[B; 2] {
        &self.buffers
    }

    /// Exchange the roles: the buffer that was written becomes the read side. Wraps.
    pub const fn flip(&mut self) {
        self.steps = self.steps.wrapping_add(1);
    }

    /// How many times the pair was flipped (net of [`set_steps`](Self::set_steps)).
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Set the counter: `steps.wrapping_sub(1)` takes back a step that was recorded and then dropped, and a larger value resumes a
    /// loop from a known generation. Only its parity decides which buffer is which.
    pub const fn set_steps(&mut self, steps: u64) {
        self.steps = steps;
    }

    /// The two buffers in creation order, giving up the pair.
    pub fn into_inner(self) -> [B; 2] {
        self.buffers
    }

    const fn read_index(&self) -> usize {
        (self.steps % 2) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::DoubleBuffer;

    #[test]
    fn a_new_pair_reads_the_first_and_writes_the_second() {
        let pair = DoubleBuffer::new('a', 'b');
        assert_eq!((*pair.read(), *pair.write(), pair.steps()), ('a', 'b', 0));
        assert_eq!(pair.buffers(), &['a', 'b']);
    }

    #[test]
    fn a_flip_exchanges_the_roles_and_a_second_flip_returns() {
        let mut pair = DoubleBuffer::new('a', 'b');
        pair.flip();
        assert_eq!((*pair.read(), *pair.write(), pair.steps()), ('b', 'a', 1));
        pair.flip();
        assert_eq!((*pair.read(), *pair.write(), pair.steps()), ('a', 'b', 2));
    }

    #[test]
    fn read_write_follows_the_parity_and_writes_the_write_side() {
        let mut pair = DoubleBuffer::new(1, 2);
        {
            let (read, write) = pair.read_write();
            *write += *read * 10;
        }
        assert_eq!(pair.buffers(), &[1, 12]);
        pair.flip();
        {
            let (read, write) = pair.read_write();
            *write += *read * 10;
        }
        assert_eq!(pair.buffers(), &[121, 12]);
    }

    #[test]
    fn set_steps_takes_a_step_back_and_only_its_parity_decides() {
        let mut pair = DoubleBuffer::new('a', 'b');
        pair.flip();
        pair.set_steps(pair.steps() - 1);
        assert_eq!((*pair.read(), pair.steps()), ('a', 0));
        pair.set_steps(7);
        assert_eq!((*pair.read(), *pair.write()), ('b', 'a'));
    }

    #[test]
    fn the_counter_wraps_without_breaking_the_pair() {
        let mut pair = DoubleBuffer::new('a', 'b');
        pair.set_steps(u64::MAX);
        assert_eq!(*pair.read(), 'b');
        pair.flip();
        assert_eq!((pair.steps(), *pair.read()), (0, 'a'));
    }

    #[test]
    fn into_inner_gives_the_buffers_in_creation_order() {
        let mut pair = DoubleBuffer::new("x", "y");
        pair.flip();
        assert_eq!(pair.into_inner(), ["x", "y"]);
    }
}
