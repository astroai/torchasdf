//! Reads parts of arrays.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

pub use bolide_base::index::Span;
use bolide_base::recent::Recent;
use bolide_base::{Array, DType, Error, File, Result, pool, stores};
use bolide_codecs::{Buffer, Decoder, lz4, lz4_frames};
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, each_part, swap};
use md5::{Digest, Md5};

use crate::array::{Description, Field, Form, Kind, Place, Type, room};
use crate::blocks::{Codec, Layout, Piece, Pieces};
use crate::file::Outside;
use crate::turn::{self, Axis, Turn};

/// A thread reads about so many bytes at a time.
const PART: usize = 1 << 20;
/// To find a run of numbers takes about as long as to copy so many bytes.
const RUN: usize = 256;
/// A disk takes about as long for bytes that follow each other as for others, if there are at least so many of them.
const LONG: usize = 1 << 16;
/// So many bytes for each thread are on their way to another order at the same time.
const TURNED: usize = 1 << 21;

/// A file with what is known about it.
pub struct Open {
    pub origin: Arc<dyn Origin>,
    pub layout: Arc<Layout>,
    pub unpacked: Arc<Unpacked>,
    /// The files that this one names.
    pub outside: Arc<Outside>,
    /// The file itself, if it is on a disk.
    pub disk: Option<Arc<File>>,
}

/// Pieces that were unpacked, by the numbers of their block and of the piece.
pub type Unpacked = Recent<(u32, u32), Arc<Array>>;

/// What somebody wants of one array: boxes of the same shape, one behind the other in memory.
#[derive(Clone)]
pub struct Wanted<'a> {
    pub of: &'a Description,
    pub boxes: Vec<Vec<Span>>,
    /// The shape of all boxes together.
    pub shape: Vec<usize>,
}

/// The bytes of a box in the unpacked block. In memory they follow each other: a run for each index of the last axis,
/// and that for each index of the one before, and so on.
#[derive(Clone, Debug)]
struct Runs {
    first: i64,
    /// How many, and the bytes from one to the next.
    axes: Vec<(usize, i64)>,
    run: usize,
    /// No run is shorter in memory.
    size: usize,
}

/// Runs that bring the same bytes in the order of the block, and how they go from there to where they belong.
struct Sorted {
    runs: Runs,
    /// The place of the byte that comes first in memory.
    first: i64,
    axes: Vec<Axis>,
}

impl Runs {
    /// None if there is nothing in the box. All its indices have to be within the array.
    fn of(array: &Description, wanted: &[Span]) -> Option<Runs> {
        let size = array.of.size();
        if size == 0 || wanted.iter().any(|axis| axis.count == 0) {
            return None;
        }
        let mut runs = Runs { first: array.offset as i64, axes: vec![], run: size, size };
        for (axis, &stride) in wanted.iter().zip(&array.strides).rev() {
            runs.first += axis.start as i64 * stride;
            runs.add(axis.count, axis.step as i64 * stride);
        }
        runs.axes.reverse();
        Some(runs)
    }

    /// Repeat everything so far. The axes are in the wrong order until all are there.
    fn add(&mut self, count: usize, stride: i64) {
        match self.axes.last_mut() {
            _ if count == 1 => {}
            None if stride == self.run as i64 => self.run *= count,
            Some((inner, step)) if *step > 0 && stride == *inner as i64 * *step => *inner *= count,
            _ => self.axes.push((count, stride)),
        }
    }

    /// All bytes in memory.
    fn len(&self) -> usize {
        self.axes.iter().fold(self.run, |all, axis| all * axis.0)
    }

    /// The axis along which numbers are closest to each other in the block, if they are so close that one after the
    /// other takes no longer than bytes that follow each other.
    fn near(&self) -> Option<usize> {
        let distance = |&(_, (_, stride)): &(usize, &(usize, i64))| stride.unsigned_abs();
        self.axes.iter().enumerate().min_by_key(distance).filter(|near| distance(near) <= RUN as u64).map(|near| near.0)
    }

    /// How long it takes to copy them, as so many bytes that follow each other.
    fn cost(&self) -> usize {
        let near = self.near().map_or((1, 0), |axis| self.axes[axis]);
        let row = self.run + (near.0 - 1) * near.1.unsigned_abs() as usize;
        self.len() / self.run / near.0 * (RUN + row)
    }

    /// The first byte, and the one behind the last.
    fn extent(&self) -> Range<i64> {
        let (mut low, mut high) = (self.first, self.first + self.run as i64);
        for &(count, stride) in &self.axes {
            let far = (count as i64 - 1) * stride;
            if far < 0 { low += far } else { high += far }
        }
        low..high
    }

    /// Whether the bytes in memory are in the same order as in the block.
    fn is_in_order(&self) -> bool {
        let mut inner = self.run as i64;
        self.axes.iter().rev().all(|&(count, stride)| {
            let is_wider = stride >= inner;
            inner += (count as i64 - 1) * stride;
            is_wider
        })
    }

    /// The axes, with the bytes from one to the next on both sides.
    fn both_sides(&self) -> Vec<Axis> {
        let mut axes = vec![];
        let mut to = self.run;
        for &(count, from) in self.axes.iter().rev() {
            axes.push(Axis { count, from, to, skipped: 0 });
            to *= count;
        }
        axes.reverse();
        axes
    }

    /// The same bytes in the order of the block. None if they have no order, because those of one row are between those
    /// of another one.
    fn in_order(&self) -> Option<Sorted> {
        let mut axes = self.both_sides();
        let mut order: Vec<usize> = (0..axes.len()).collect();
        order.sort_by_key(|&axis| self.axes[axis].1.unsigned_abs());
        let mut runs = Runs { axes: vec![], ..self.clone() };
        let (mut first, mut from) = (0, self.run as i64);
        for axis in order {
            let (count, stride) = self.axes[axis];
            axes[axis].from = from * stride.signum();
            // What goes backward begins at its end.
            if stride < 0 {
                first += (count as i64 - 1) * from;
                runs.first += (count as i64 - 1) * stride;
            }
            from *= count as i64;
            runs.add(count, stride.abs());
        }
        runs.axes.reverse();
        runs.is_in_order().then_some(Sorted { runs, first, axes })
    }

    /// All bytes of the block from the first one to the last.
    fn with_all_between(&self) -> Sorted {
        let Range { start, end } = self.extent();
        let runs = Runs { first: start, axes: vec![], run: (end - start) as usize, size: 1 };
        Sorted { runs, first: self.first - start, axes: self.both_sides() }
    }

    /// How many bytes in memory are from before a place in the block, if they are in order.
    fn before(&self, place: i64) -> usize {
        let mut left = place - self.first;
        let mut inner = self.len();
        let mut bytes = 0;
        for &(count, stride) in &self.axes {
            if left <= 0 {
                return bytes;
            }
            inner /= count;
            let i = (left / stride).min(count as i64 - 1);
            bytes += i as usize * inner;
            left -= i * stride;
        }
        bytes + left.clamp(0, self.run as i64) as usize
    }

    /// Smaller ones in the same order, for the threads.
    fn split(self, parts: &mut Vec<Runs>) {
        if self.cost() <= PART {
            return parts.push(self);
        }
        let (mut first, mut second) = (self.clone(), self);
        match (first.axes.first_mut(), second.axes.first_mut()) {
            (Some(one), Some(other)) => {
                one.0 = other.0 / 2;
                other.0 -= one.0;
                second.first += one.0 as i64 * one.1;
                for half in [&mut first, &mut second] {
                    if half.axes[0].0 == 1 {
                        half.axes.remove(0);
                    }
                }
            }
            _ => {
                let elements = first.run / first.size;
                if elements == 1 {
                    return parts.push(first);
                }
                first.run = elements / 2 * first.size;
                second.run -= first.run;
                second.first += first.run as i64;
            }
        }
        first.split(parts);
        second.split(parts);
    }

    /// Copy what is in `bytes`, which are those of the block from `start` on. `out` has the bytes in memory from
    /// `skipped` on.
    fn copy(&self, bytes: &[u8], start: u64, out: &mut [u8], skipped: usize) {
        let inner = self.len();
        let extent = self.extent();
        let is_all = extent.start >= start as i64 && extent.end <= start as i64 + bytes.len() as i64;
        let mut copy = Copy { bytes, start: start as i64, out, skipped, run: self.run, is_all };
        copy.visit(&self.axes, self.first, 0, inner);
    }
}

struct Copy<'a> {
    bytes: &'a [u8],
    start: i64,
    out: &'a mut [u8],
    skipped: usize,
    run: usize,
    /// Whether all runs are in the bytes.
    is_all: bool,
}

impl Copy<'_> {
    /// `len` are the bytes in memory of what these axes have, and `to` is where the first of them belongs.
    fn visit(&mut self, axes: &[(usize, i64)], from: i64, to: usize, len: usize) {
        let from_start = from - self.start;
        let Some((&(count, stride), others)) = axes.split_first() else {
            let low = from_start.max(0);
            let high = (from_start + self.run as i64).min(self.bytes.len() as i64);
            if low < high {
                let to = to + (low - from_start) as usize - self.skipped;
                let bytes = &self.bytes[low as usize..high as usize];
                self.out[to..to + bytes.len()].copy_from_slice(bytes);
            }
            return;
        };
        let inner = len / count;
        let mut range = 0..count;
        if !self.is_all {
            // Only bytes that are in order come in several pieces, so the strides are positive here.
            let extent = others.iter().fold(self.run as i64, |all, axis| all + (axis.0 as i64 - 1) * axis.1);
            let low = (-from_start - extent).div_euclid(stride) + 1;
            let high = (self.bytes.len() as i64 - from_start - 1).div_euclid(stride) + 1;
            range = low.clamp(0, count as i64) as usize..high.clamp(0, count as i64) as usize;
        }
        // Single numbers with others between them. Those that are in two pieces are not among them.
        if others.is_empty() && stride >= self.run as i64 && matches!(self.run, 1 | 2 | 4 | 8) {
            let last = self.bytes.len() as i64 - self.run as i64;
            let is_in = |i: usize| (0..=last).contains(&(from_start + i as i64 * stride));
            while !range.is_empty() && !is_in(range.start) {
                self.visit(&[], from + range.start as i64 * stride, to + range.start * inner, inner);
                range.start += 1;
            }
            while !range.is_empty() && !is_in(range.end - 1) {
                range.end -= 1;
                self.visit(&[], from + range.end as i64 * stride, to + range.end * inner, inner);
            }
            if range.is_empty() {
                return;
            }
            let bytes = &self.bytes[(from_start + range.start as i64 * stride) as usize..];
            let to = to + range.start * inner - self.skipped;
            let out = &mut self.out[to..to + range.len() * inner];
            return match self.run {
                1 => pick::<1>(bytes, stride as usize, out),
                2 => pick::<2>(bytes, stride as usize, out),
                4 => pick::<4>(bytes, stride as usize, out),
                _ => pick::<8>(bytes, stride as usize, out),
            };
        }
        for i in range {
            self.visit(others, from + i as i64 * stride, to + i * inner, inner);
        }
    }
}

/// Copy the first `N` bytes of each step.
fn pick<const N: usize>(bytes: &[u8], step: usize, out: &mut [u8]) {
    for (bytes, out) in bytes.chunks(step).zip(out.as_chunks_mut::<N>().0) {
        *out = *bytes.first_chunk().expect("the last number is in the bytes");
    }
}

/// Cut memory into pieces of these lengths.
fn cut(mut rest: &mut [u8], lens: impl Iterator<Item = usize>) -> impl Iterator<Item = &mut [u8]> {
    lens.map(move |len| rest.split_off_mut(..len).expect("the pieces are as long as the whole"))
}

/// Read all that is wanted, each into an array of its own. What lies in the same piece of a block is unpacked once.
pub fn read(open: &Open, wanted: &[Wanted]) -> Result<Vec<Array>> {
    let mut arrays = vec![];
    for one in wanted {
        let Type::One { kind, .. } = one.of.of else {
            return Err(Error::Argument("records are read field by field".into()));
        };
        arrays.push(room(kind, &one.shape)?);
    }
    // Where the block of each is. An array in the tree has none.
    let mut others: Vec<Option<Arc<Open>>> = vec![];
    for one in wanted {
        others.push(match &one.of.place {
            Place::Outside(name) => {
                let other = open.outside.open(name)?;
                let Some(block) = other.layout.first() else {
                    return Err(Error::File(format!("the file is damaged: {name} should have a block, and has none")));
                };
                one.of.check(block.size)?;
                Some(other)
            }
            _ => None,
        });
    }
    let block_of = |i: usize| match (&wanted[i].of.place, &others[i]) {
        (Place::Block(number), _) => Some((open, *number)),
        (_, Some(other)) => Some((&**other, 0)),
        _ => None,
    };
    let mut takes = vec![];
    for (i, (one, array)) in wanted.iter().zip(&mut arrays).enumerate() {
        let out = array.bytes_mut();
        if out.is_empty() {
            continue;
        }
        let runs: Vec<Runs> = one.boxes.iter().filter_map(|wanted| Runs::of(one.of, wanted)).collect();
        let Some((open, number)) = block_of(i) else {
            if let Place::Inline(inline) = &one.of.place {
                let bytes = inline.bytes(&open.layout.tree)?;
                let lens = runs.iter().map(Runs::len);
                for (runs, out) in runs.iter().zip(cut(out, lens)) {
                    runs.copy(&bytes, 0, out, 0);
                }
            }
            continue;
        };
        let is_plain = open.layout.blocks[number].codec()? == Codec::Plain;
        // Long runs can come in any order, if they do not have to be unpacked.
        if !runs[0].is_in_order() && !(is_plain && runs[0].run >= LONG) {
            read_turned(open, number, one.of, &runs, out)?;
            continue;
        }
        if is_plain {
            read_plain(open, number, one.of, runs, out)?;
            continue;
        }
        let pieces = open.layout.pieces(&*open.origin, number)?;
        let lens = runs.iter().map(Runs::len);
        for (runs, out) in runs.iter().zip(cut(out, lens)) {
            take(open, number, &pieces, runs, out, &mut takes);
        }
    }
    read_packed(takes)?;
    for (i, (one, array)) in wanted.iter().zip(&mut arrays).enumerate() {
        // Plain blocks have been turned already, and arrays in the tree never have to be.
        let is_plain = match block_of(i) {
            Some((open, number)) => open.layout.blocks[number].codec()? == Codec::Plain,
            None => true,
        };
        if let (false, Some(word)) = (is_plain, swapped(one.of)) {
            let parts = array.bytes_mut().chunks_mut(PART).collect();
            pool::run_each(parts, pool::available(), |part| {
                swap(part, Some(word));
                Ok::<_, Error>(())
            })?;
        }
    }
    Ok(arrays)
}

/// The size of words whose bytes this machine has in the other order.
fn swapped(array: &Description) -> Option<usize> {
    match array.of {
        Type::One { kind, is_big, .. } if kind.word() > 1 && is_big != cfg!(target_endian = "big") => Some(kind.word()),
        _ => None,
    }
}

/// From a block that is not packed.
fn read_plain(open: &Open, number: usize, array: &Description, runs: Vec<Runs>, out: &mut [u8]) -> Result<()> {
    let at = open.layout.blocks[number].at;
    let word = swapped(array);
    let mut parts = vec![];
    runs.into_iter().for_each(|runs| runs.split(&mut parts));
    let form = match array.of {
        Type::One { kind, form, .. } if form != Form::Usual => Some((kind, form)),
        _ => None,
    };
    // Whether the numbers should go past the caches of the processor, which are too small for a long array.
    let is_past = form.is_none() && stores::pays(out);
    // Many small ones are read together, because each question whether the system has something in memory takes time.
    let mut cost = 0;
    let groups: Vec<&[Runs]> = parts
        .chunk_by(|part, next| {
            cost += part.cost();
            let fits = cost + next.cost() <= PART;
            cost = if fits { cost } else { 0 };
            fits
        })
        .collect();
    let lens = groups.iter().map(|group| group.iter().map(Runs::len).sum());
    let jobs = groups.iter().zip(cut(out, lens)).collect();
    let ask = |i: usize| _ = gather(&open.origin, at, groups[i], word, Goal::Ask);
    each_part(jobs, PART, pool::available(), ask, |(group, out)| {
        let goal = if is_past { Goal::Past(out) } else { Goal::Read(out) };
        gather(&open.origin, at, group, word, goal)?;
        if let Some((kind, form)) = form {
            make_usual(out, kind, form, cfg!(target_endian = "big"));
        }
        Ok(())
    })
}

/// Give elements the usual form. `is_big` says whether their highest bytes come first.
fn make_usual(bytes: &mut [u8], kind: Kind, form: Form, is_big: bool) {
    macro_rules! flip {
        ($type:ty) => {{
            let highest = 1 << (<$type>::BITS - 1);
            let highest = if is_big { <$type>::to_be(highest) } else { <$type>::to_le(highest) };
            for word in bytes.as_chunks_mut().0 {
                *word = (<$type>::from_ne_bytes(*word) ^ highest).to_ne_bytes();
            }
        }};
    }
    match (form, kind.word()) {
        (Form::Usual, _) => {}
        (Form::Shifted, 1) => flip!(u8),
        (Form::Shifted, 2) => flip!(u16),
        (Form::Shifted, 4) => flip!(u32),
        (Form::Shifted, _) => flip!(u64),
        (Form::Letter, _) => bytes.iter_mut().for_each(|byte| *byte = u8::from(*byte == b'T')),
        (Form::Spaces, _) => {
            for text in bytes.chunks_mut(kind.size().max(1)) {
                let is_nothing = |byte: &&mut u8| matches!(**byte, b' ' | 0);
                text.iter_mut().rev().take_while(is_nothing).for_each(|byte| *byte = 0);
            }
        }
    }
}

/// Read the runs of one array, or ask for them.
fn gather(origin: &Arc<dyn Origin>, at: u64, group: &[Runs], swapped: Option<usize>, goal: Goal) -> Result<()> {
    let Some(size) = group.first().map(|runs| runs.size as i64) else { return Ok(()) };
    // Places are counted in numbers if they can be, because that is quicker than in bytes.
    let is_even = size <= 16 && group.iter().flat_map(|runs| &runs.axes).all(|axis| axis.1 % size == 0);
    let unit = if is_even { size } else { 1 };
    let mut gather = Gather::new(origin, Encoding::Plain { size: unit as usize, swapped }, goal);
    let mut start = 0;
    for runs in group {
        let run = runs.run / unit as usize;
        // The blocks of a gather go forward. What goes backward becomes a block for each step.
        let mut blocks = vec![(runs.first, start)];
        let mut len = run;
        let mut repeats = vec![];
        for &(count, stride) in runs.axes.iter().rev() {
            if stride > 0 {
                repeats.push((count, (stride / unit) as u64, len));
            } else {
                let steps = |(first, to)| (0..count).map(move |i| (first + i as i64 * stride, to + i * len));
                blocks = blocks.into_iter().flat_map(steps).collect();
            }
            len *= count;
        }
        for (first, to) in blocks {
            let mut block = Block::run(at + first as u64, 0, to, run);
            repeats.iter().for_each(|&(count, from, to)| block.repeat(count, from, to));
            gather.add(block)?;
        }
        start += len;
    }
    gather.finish()
}

/// Runs that need something from a piece, and the memory for that.
struct Take<'a> {
    open: &'a Open,
    block: usize,
    pieces: Arc<Pieces>,
    number: usize,
    runs: Runs,
    out: &'a mut [u8],
    /// The bytes of the runs in memory that are from pieces before.
    skipped: usize,
}

/// Find the pieces that have something of the runs.
fn take<'a>(
    open: &'a Open,
    block: usize,
    pieces: &Arc<Pieces>,
    runs: &Runs,
    mut out: &'a mut [u8],
    takes: &mut Vec<Take<'a>>,
) {
    let list = &pieces.list;
    let Range { start, end } = runs.extent();
    let mut skipped = 0;
    let first = list.partition_point(|piece| ((piece.first + piece.size) as i64) <= start);
    for (number, &piece) in list.iter().enumerate().skip(first) {
        if piece.first as i64 >= end {
            break;
        }
        let until = runs.before((piece.first + piece.size) as i64);
        let part = out.split_off_mut(..until - skipped).expect("the pieces have all bytes");
        if !part.is_empty() {
            takes.push(Take { open, block, pieces: pieces.clone(), number, runs: runs.clone(), out: part, skipped });
        }
        skipped = until;
    }
}

impl Take<'_> {
    fn piece(&self) -> Piece {
        self.pieces.list[self.number]
    }

    /// Which piece of which file this is.
    fn place(&self) -> (*const Open, u64, usize) {
        (std::ptr::from_ref(self.open), self.open.layout.blocks[self.block].at, self.number)
    }
}

fn read_packed(mut takes: Vec<Take>) -> Result<()> {
    takes.sort_by_key(Take::place);
    let mut jobs: Vec<Vec<Take>> = vec![];
    for take in takes {
        match jobs.last_mut() {
            Some(job) if job[0].place() == take.place() => job.push(take),
            _ => jobs.push(vec![take]),
        }
    }
    let ranges: Vec<_> = jobs.iter().map(|job| (job[0].open, job[0].piece())).collect();
    let bytes = ranges.iter().map(|(_, piece)| piece.used).sum::<u64>() / ranges.len().max(1) as u64;
    let ask = |i: usize| {
        let (open, piece): (&Open, Piece) = ranges[i];
        open.origin.prepare(piece.at..piece.at + piece.used);
    };
    each_part(jobs, bytes as usize, pool::available(), ask, unpack_for)
}

thread_local! {
    /// Memory that the next piece needs as well.
    static ROOM: RefCell<(Decoder, Vec<u8>, Buffer)> = RefCell::default();
}

/// Unpack a piece for all who want something of it.
fn unpack_for(mut job: Vec<Take>) -> Result<()> {
    let (open, block, number, piece) = (job[0].open, job[0].block, job[0].number, job[0].piece());
    let head = job[0].pieces.head;
    let codec = open.layout.blocks[block].codec()?;
    let size = piece.size as usize;
    let key = (block as u32, number as u32);
    if let Some(known) = open.unpacked.get(key) {
        give(known.bytes(), piece, &mut job);
        return Ok(());
    }
    ROOM.with_borrow_mut(|(decoder, packed, buffer)| {
        let range = piece.at..piece.at + piece.used;
        let packed = match open.origin.view(range) {
            Some(bytes) => bytes,
            None => {
                packed.clear();
                packed.try_reserve(piece.used as usize).map_err(|_| Error::Memory("there is no room".into()))?;
                packed.resize(piece.used as usize, 0);
                open.origin.read_at(packed, piece.at)?;
                packed
            }
        };
        // Somebody wants all of it.
        if let Some(i) = job.iter().position(|take| take.out.len() == size) {
            let whole = job.swap_remove(i);
            unpack(decoder, codec, head.as_ref(), packed, whole.out)?;
            give(whole.out, piece, &mut job);
            return Ok(());
        }
        // Most pieces of a block that has many are needed once. The others take much longer.
        if !codec.is_in_pieces() || open.unpacked.was_seen(key) {
            let mut bytes = Array::new(DType::UInt8, &[size])?;
            unpack(decoder, codec, head.as_ref(), packed, bytes.bytes_mut())?;
            give(bytes.bytes(), piece, &mut job);
            open.unpacked.keep(key, Arc::new(bytes), size, true);
            return Ok(());
        }
        let bytes = buffer.sized(size)?;
        unpack(decoder, codec, head.as_ref(), packed, bytes)?;
        give(bytes, piece, &mut job);
        Ok(())
    })
}

fn give(bytes: &[u8], piece: Piece, job: &mut [Take]) {
    for take in job {
        take.runs.copy(bytes, piece.first, take.out, take.skipped);
    }
}

/// `head` is that of a chunk of Blosc, if this is one of its blocks.
fn unpack(decoder: &mut Decoder, codec: Codec, head: Option<&[u8; 16]>, packed: &[u8], out: &mut [u8]) -> Result<()> {
    let len = match codec {
        Codec::Plain => return Err(Error::Argument("this block is not packed".into())),
        Codec::Zlib => decoder.zlib(packed, out)?,
        Codec::Bzip2 => decoder.bzip2(packed, out)?,
        Codec::Lz4 => lz4(packed, out)?,
        Codec::Lz4Frame => lz4_frames(packed, out)?,
        Codec::Zstd => decoder.zstd(packed, out)?,
        Codec::Blosc => match head {
            Some(head) => decoder.blosc_block(head, packed, out).map(|()| out.len())?,
            None => decoder.blosc(packed, out)?,
        },
    };
    if len != out.len() {
        return Err(Error::File("the file is damaged: a block has fewer bytes than it says".into()));
    }
    Ok(())
}

/// Runs whose bytes are in another order in the block, such as those of an array that has its columns one after the
/// other. They are read in that order, and then go to their places. So each byte of the block is needed only once.
fn read_turned(open: &Open, number: usize, array: &Description, runs: &[Runs], out: &mut [u8]) -> Result<()> {
    let is_plain = open.layout.blocks[number].codec()? == Codec::Plain;
    // The axis that takes the longest steps in the block. All boxes are alike.
    let (widest, &(count, _)) = match runs[0].axes.iter().enumerate().max_by_key(|(_, axis)| axis.1.unsigned_abs()) {
        Some(axis) => axis,
        None => return Err(Error::Internal("a single run is in order".into())),
    };
    // A long array comes in several parts, so that they need little memory. It has to come at once if that would unpack
    // some pieces twice, or if somebody far away has to be asked for each of them.
    let each = runs[0].len() / count;
    let is_long = is_plain && runs.len() == 1 && !open.origin.is_far();
    let most = if is_long { (pool::available() * TURNED / each).max(1) } else { count };
    let mut room: Option<Array> = None;
    for start in (0..count).step_by(most) {
        let mut part = runs[0].clone();
        let axis = &mut part.axes[widest];
        axis.0 = most.min(count - start);
        part.first += start as i64 * axis.1;
        let mut sorted = match part.in_order() {
            Some(sorted) => sorted,
            None if is_plain => return read_plain(open, number, array, runs.to_vec(), out),
            // All between can be much more than what is wanted, so there is only one of them at a time.
            None if runs.len() > 1 => {
                let mut boxes = runs.chunks(1).zip(out.chunks_mut(runs[0].len()));
                return boxes.try_for_each(|(one, out)| read_turned(open, number, array, one, out));
            }
            None => part.with_all_between(),
        };
        // This is a part of the box, but it goes to where the whole one is.
        sorted.axes.iter_mut().zip(runs[0].both_sides()).for_each(|(axis, whole)| axis.to = whole.to);
        sorted.axes[widest].skipped = start;
        let place = |one: &Runs| sorted.runs.first + one.first - runs[0].first;
        let parts: Vec<Runs> = runs.iter().map(|one| Runs { first: place(one), ..sorted.runs.clone() }).collect();
        let each = sorted.runs.len();
        // The first part is the longest one.
        let bytes = match &mut room {
            Some(room) => room,
            None => room.insert(Array::new(DType::UInt8, &[each * runs.len()])?),
        };
        let bytes = &mut bytes.bytes_mut()[..each * runs.len()];
        if is_plain {
            read_plain(open, number, array, parts, bytes)?;
        } else {
            let pieces = open.layout.pieces(&*open.origin, number)?;
            let mut takes = vec![];
            for (part, bytes) in parts.iter().zip(bytes.chunks_mut(each)) {
                take(open, number, &pieces, part, bytes, &mut takes);
            }
            read_packed(takes)?;
        }
        let mut turns = vec![];
        for (bytes, out) in bytes.chunks(each).zip(out.chunks_mut(runs[0].len())) {
            Turn { bytes, first: sorted.first, axes: sorted.axes.clone(), run: runs[0].run, out }.split(&mut turns);
        }
        turn::copy_all(turns);
    }
    Ok(())
}

/// The bytes of all elements of an array, which can be records, as they are in the file, but without gaps.
pub fn read_bytes(open: &Open, of: &Description) -> Result<Array> {
    let mut bytes = Description { of: Type::one(Kind::Number(DType::UInt8), false), ..of.clone() };
    bytes.shape.push(of.of.size() as u64);
    bytes.strides.push(1);
    let shape = bytes.shape.iter().map(|len| *len as usize).collect();
    let all = bytes.shape.iter().map(|len| Span::all(*len)).collect();
    let mut arrays = read(open, &[Wanted { of: &bytes, boxes: vec![all], shape }])?;
    arrays.pop().ok_or_else(|| Error::Internal("nothing was read".into()))
}

/// The same for a file of ASDF, which has only elements of the usual form, and what they are then.
pub fn read_usual(open: &Open, of: &Description) -> Result<(Array, Type)> {
    fn usual(of: &Type) -> Type {
        match of {
            Type::One { kind, is_big, .. } => Type::one(*kind, *is_big),
            Type::Record { fields, size } => {
                let fields = fields.iter().map(|field| Field { of: usual(&field.of), ..field.clone() });
                Type::Record { fields: fields.collect(), size: *size }
            }
        }
    }
    fn change(bytes: &mut [u8], of: &Type) {
        match of {
            _ if of.is_usual() => {}
            Type::One { kind, is_big, form } => make_usual(bytes, *kind, *form, *is_big),
            Type::Record { fields, size } => {
                for record in bytes.chunks_mut((*size).max(1)) {
                    for Field { of, shape, at, .. } in fields {
                        let count = shape.iter().product::<u64>() as usize;
                        change(&mut record[*at..][..count * of.size()], of);
                    }
                }
            }
        }
    }
    let mut bytes = read_bytes(open, of)?;
    change(bytes.bytes_mut(), &of.of);
    Ok((bytes, usual(&of.of)))
}

/// All bytes of a block, unpacked.
pub fn read_block(open: &Open, number: usize) -> Result<Array> {
    let size = open.layout.blocks[number].size;
    let of = Type::one(Kind::Ascii(1), false);
    let place = Place::Block(number);
    let (shape, strides) = (vec![size], vec![1]);
    read_bytes(open, &Description { place, of, shape, offset: 0, strides, mask: None, fields: vec![], outer: 1 })
}

/// Compare the bytes of every block with its checksum. Returns the numbers of those that have changed since somebody
/// wrote them. A block without a checksum counts as right.
pub fn check(open: &Open) -> Result<Vec<usize>> {
    let blocks: Vec<_> = open.layout.blocks.iter().enumerate().collect();
    let wrong = pool::map_each(blocks, pool::available(), |(number, block)| {
        if block.checksum == [0; 16] {
            return Ok(None);
        }
        let mut sum = Md5::new();
        let mut at = block.at;
        while at < block.at + block.used {
            let end = (at + PART as u64).min(block.at + block.used);
            sum.update(&open.origin.read_range(at..end)?);
            at = end;
        }
        Ok::<_, Error>((sum.finalize()[..] != block.checksum).then_some(number))
    })?;
    Ok(wrong.into_iter().flatten().collect())
}
