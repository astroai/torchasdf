//! Numbers that are in another order in memory than in the block, such as those of an array that has its columns one
//! after the other.

use std::convert::Infallible;

use bolide_base::pool;

/// The memory comes to the processor in pieces of so many bytes.
const LINE: usize = 64;
/// A thread writes about so many bytes at a time.
const PART: usize = 1 << 18;
/// A processor remembers where the last pages were, but not for more than some hundred of them.
const MOST_ROWS: usize = 256;

/// How numbers come again along an axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    pub count: usize,
    /// The bytes from one to the next where they come from.
    pub from: i64,
    /// The same where they go, which has them in order: an axis begins again where the next one of the axis before it
    /// is.
    pub to: usize,
    /// So many are not among them there, and come before the first one.
    pub skipped: usize,
}

/// Something that a thread copies.
pub struct Turn<'a> {
    pub bytes: &'a [u8],
    /// The place in them of the number that comes first where they go.
    pub first: i64,
    pub axes: Vec<Axis>,
    /// So many bytes follow each other on both sides.
    pub run: usize,
    /// Where the first axis goes. The numbers that it skips have a place here, too.
    pub out: &'a mut [u8],
}

impl<'a> Turn<'a> {
    /// Cut it into parts for several threads.
    pub fn split(mut self, parts: &mut Vec<Turn<'a>>) {
        let Some(&Axis { count, from, to, skipped }) = self.axes.first() else { return parts.push(self) };
        self.out = &mut std::mem::take(&mut self.out)[skipped * to..(skipped + count) * to];
        self.axes[0].skipped = 0;
        if count == 1 {
            self.axes.remove(0);
            return self.split(parts);
        }
        let len = self.axes.iter().fold(self.run, |len, axis| len * axis.count);
        // What is in one line where it comes from stays together, or several threads would need each of these lines.
        let is_line = count as u64 * from.unsigned_abs() <= 2 * LINE as u64;
        if len <= PART || is_line {
            return parts.push(self);
        }
        let half = count / 2;
        let (out, rest) = self.out.split_at_mut(half * to);
        let mut second = Turn {
            bytes: self.bytes,
            first: self.first + half as i64 * from,
            axes: self.axes.clone(),
            run: self.run,
            out: rest,
        };
        second.axes[0].count -= half;
        self.axes[0].count = half;
        Turn { out, ..self }.split(parts);
        second.split(parts);
    }

    /// Copy the numbers to their places.
    fn copy(self) {
        let Turn { bytes, first, mut axes, mut run, out } = self;
        let mut begin = 0;
        while let Some(last) = axes.pop_if(|last| (last.from, last.to) == (run as i64, run)) {
            begin += last.skipped * run;
            run *= last.count;
        }
        // Two of the axes are for the quick loops: where numbers are closest to each other here, and there.
        let near = (0..axes.len()).min_by_key(|&i| axes[i].from.unsigned_abs());
        let pair = match near {
            Some(near) if near + 1 < axes.len() && matches!(run, 1 | 2 | 4 | 8 | 16) => {
                let columns = axes.pop().expect("there is one more");
                Some([axes.remove(near), columns])
            }
            _ => None,
        };
        visit(&axes, first, begin, &mut |from, to| match pair {
            Some(pair) => match run {
                1 => copy_turned::<1>(bytes, from, &mut out[to..], pair),
                2 => copy_turned::<2>(bytes, from, &mut out[to..], pair),
                4 => copy_turned::<4>(bytes, from, &mut out[to..], pair),
                8 => copy_turned::<8>(bytes, from, &mut out[to..], pair),
                _ => copy_turned::<16>(bytes, from, &mut out[to..], pair),
            },
            None => out[to..][..run].copy_from_slice(&bytes[from as usize..][..run]),
        });
    }
}

/// Copy all of them, on several threads. Those of small boxes come many at a time.
pub fn copy_all(turns: Vec<Turn>) {
    let mut jobs: Vec<(usize, Vec<Turn>)> = vec![];
    for turn in turns {
        let len = turn.out.len();
        match jobs.last_mut() {
            Some((all, job)) if *all + len <= PART => {
                *all += len;
                job.push(turn);
            }
            _ => jobs.push((len, vec![turn])),
        }
    }
    let done = pool::run_each(jobs, pool::available(), |(_, job)| {
        job.into_iter().for_each(Turn::copy);
        Ok::<_, Infallible>(())
    });
    let Ok(()) = done;
}

fn visit(axes: &[Axis], from: i64, to: usize, each: &mut impl FnMut(i64, usize)) {
    let Some((axis, others)) = axes.split_first() else { return each(from, to) };
    for i in 0..axis.count {
        visit(others, from + i as i64 * axis.from, to + (axis.skipped + i) * axis.to, each);
    }
}

/// Copy a table of numbers with `N` bytes in small squares, so that each line of memory comes only once. The numbers of
/// a column are close to each other in `bytes`, and those of a row follow each other in `out`.
fn copy_turned<const N: usize>(bytes: &[u8], first: i64, out: &mut [u8], [rows, columns]: [Axis; 2]) {
    let side = (LINE / N).max(8);
    let place = |row: usize, column: usize| first + row as i64 * rows.from + column as i64 * columns.from;
    for some in (0..columns.count).step_by(MOST_ROWS) {
        let end = columns.count.min(some + MOST_ROWS);
        for top in (0..rows.count).step_by(side) {
            for left in (some..end).step_by(side) {
                for row in top..rows.count.min(top + side) {
                    let to = (rows.skipped + row) * rows.to + (columns.skipped + left) * N;
                    let out = &mut out[to..][..(end - left).min(side) * N];
                    let mut from = place(row, left);
                    for out in out.as_chunks_mut::<N>().0 {
                        *out = *bytes[from as usize..].first_chunk().expect("the number is in the bytes");
                        from += columns.from;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All ways to order three axes, forward and backward, of numbers with up to 24 bytes, and with only a part of one
    /// axis in the bytes.
    #[test]
    fn numbers_get_to_their_places() {
        const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let shapes = [[5, 7, 3], [1, 40, 70], [300, 1, 90], [2, 600, 9], [70, 33, 35]];
        for (i, run) in [1, 2, 3, 4, 8, 16, 24].into_iter().enumerate() {
            for (order, backward) in ORDERS.iter().flat_map(|order| (0..8).map(move |backward| (order, backward))) {
                let shape = shapes[(i + backward) % shapes.len()];
                let mut from = [0; 3];
                let (mut len, mut first) = (run, 0);
                for &axis in order.iter().rev() {
                    from[axis] = len as i64;
                    if backward >> axis & 1 == 1 {
                        first += (shape[axis] as i64 - 1) * from[axis];
                        from[axis] = -from[axis];
                    }
                    len *= shape[axis];
                }
                let bytes: Vec<u8> = (0..len).map(|i| (i * 7919 / 13) as u8).collect();
                // There are three more before and two behind on one axis, and nobody writes there.
                let part = (i + backward) % 3;
                let mut there = shape;
                there[part] += 5;
                let to = [there[1] * there[2] * run, there[2] * run, run];
                let axis = |i| {
                    let skipped = if i == part { 3 } else { 0 };
                    Axis { count: shape[i], from: from[i], to: to[i], skipped }
                };
                let axes: Vec<Axis> = (0..3).map(axis).collect();
                let mut right = vec![0xaa; there[0] * to[0]];
                visit(&axes, first, 0, &mut |from, to| {
                    right[to..to + run].copy_from_slice(&bytes[from as usize..][..run]);
                });
                let mut out = vec![0xaa; right.len()];
                let mut parts = vec![];
                Turn { bytes: &bytes, first, axes, run, out: &mut out }.split(&mut parts);
                copy_all(parts);
                assert!(out == right, "{shape:?} {order:?} {backward} {run}");
            }
        }
    }
}
