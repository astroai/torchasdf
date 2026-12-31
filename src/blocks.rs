//! Where the tree and the blocks of a file are.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::file::check;
use bolide_base::lock::Lock;
use bolide_base::{Error, Result, Source};

use crate::fits::{Hdu, Hdus, is_fits};
use crate::tree::Tree;

pub(crate) const MAGIC: &[u8] = b"\xd3BLK";
pub(crate) const INDEX: &[u8] = b"#ASDF BLOCK INDEX";
/// The parts of the head of a block that every version has: magic, its length, flags, codec, three sizes, a checksum.
pub(crate) const HEAD: usize = 4 + 2 + 48;
/// So much of a file is read first. The trees of Roman images have 70 KB.
pub const FIRST: u64 = 128 << 10;
/// No tree is longer. A damaged file could have none, and gigabytes behind that.
pub(crate) const LONGEST: u64 = 256 << 20;
/// The library asdf reads no more blocks either.
pub(crate) const MOST: usize = 1 << 16;

/// How the bytes of a block are packed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    Plain,
    Zlib,
    Bzip2,
    Lz4,
    /// The next three are of the package asdf-compression. This one has frames of LZ4.
    Lz4Frame,
    Zstd,
    /// One chunk of Blosc 1.
    Blosc,
}

impl Codec {
    pub const PACKED: [Codec; 6] = [Codec::Zlib, Codec::Bzip2, Codec::Lz4, Codec::Lz4Frame, Codec::Zstd, Codec::Blosc];

    /// What the library asdf calls it, which is also what the head of a block says.
    pub fn name(self) -> Option<&'static str> {
        match self {
            Codec::Plain => None,
            Codec::Zlib => Some("zlib"),
            Codec::Bzip2 => Some("bzp2"),
            Codec::Lz4 => Some("lz4"),
            Codec::Lz4Frame => Some("lz4f"),
            Codec::Zstd => Some("zstd"),
            Codec::Blosc => Some("blsc"),
        }
    }

    pub fn named(name: &str) -> Result<Codec> {
        let found = Codec::PACKED.into_iter().find(|codec| codec.name() == Some(name));
        found.ok_or_else(|| {
            let names: Vec<_> = Codec::PACKED.iter().filter_map(|codec| codec.name()).collect();
            Error::Argument(format!("there is no compression {name:?}, but {}", names.join(", ")))
        })
    }

    /// The four letters in the head of a block.
    pub fn label(self) -> [u8; 4] {
        let mut label = [0; 4];
        let name = self.name().unwrap_or_default().as_bytes();
        label[..name.len()].copy_from_slice(name);
        label
    }

    /// Whether a piece is unpacked in less than a millisecond, because there are many in a long block.
    pub fn is_in_pieces(self) -> bool {
        matches!(self, Codec::Lz4 | Codec::Blosc)
    }
}

/// A block of a file.
#[derive(Clone, Debug, Hash)]
pub struct Block {
    /// The first byte behind its head.
    pub at: u64,
    /// The bytes that it takes in the file.
    pub used: u64,
    /// The bytes that are in it once it is unpacked.
    pub size: u64,
    /// The four letters in the file.
    pub label: [u8; 4],
    /// The MD5 of the bytes in the file, or zeros.
    pub checksum: [u8; 16],
    /// The first byte of the next block, if there is one.
    end: u64,
    /// It goes on up to the end of the file, and is the last one.
    pub is_open: bool,
}

impl Block {
    pub fn codec(&self) -> Result<Codec> {
        if self.label == [0; 4] {
            return Ok(Codec::Plain);
        }
        Codec::PACKED.into_iter().find(|codec| codec.label() == self.label).ok_or_else(|| {
            let name = String::from_utf8_lossy(&self.label);
            let name = name.trim_end_matches('\0');
            Error::Unsupported(format!("a block of this file is packed with {name:?}"))
        })
    }
}

/// A piece of a block that is unpacked on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// Its packed bytes in the file.
    pub at: u64,
    pub used: u64,
    /// Its first byte in the block, and how many there are.
    pub first: u64,
    pub size: u64,
}

/// How a block is unpacked: together its pieces have all of its bytes, in order, and none lies outside of the file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pieces {
    pub list: Vec<Piece>,
    /// The head of a chunk of Blosc whose blocks are the pieces.
    pub head: Option<[u8; 16]>,
}

/// What the beginning of a file and the heads of its blocks say.
pub struct Layout {
    pub tree: Tree,
    pub blocks: Vec<Block>,
    /// How many of the blocks the ASDF file has. The others are the data of the HDUs around it.
    pub own: usize,
    /// If the ASDF file is in one of FITS.
    pub hdus: Option<Hdus>,
    pieces: Vec<Lock<Option<Arc<Pieces>>>>,
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

/// Where the tree is in these bytes, and where the search for the first block begins. None if it goes on behind them.
fn tree_in(bytes: &[u8], is_all: bool) -> Result<Option<(usize, usize)>> {
    if !bytes.starts_with(b"#ASDF ") {
        return Err(Error::File("this is no ASDF file".into()));
    }
    let mut at = 0;
    // The comments, of which the first two name the versions.
    while bytes[at..].starts_with(b"#") {
        match bytes[at..].iter().position(|&byte| byte == b'\n') {
            Some(line) => at += line + 1,
            None if is_all => at = bytes.len(),
            None => return Ok(None),
        }
    }
    let rest = &bytes[at..];
    if rest.len() < 4 && !is_all {
        return Ok(None);
    }
    if !(rest.starts_with(b"%") || rest.starts_with(b"---")) {
        return Ok(Some((at, at)));
    }
    let mut from = 0;
    while let Some(found) = rest[from..].windows(4).position(|four| four == b"\n...") {
        let end = from + found + 4;
        match &rest[end..] {
            [] | [b'\r'] if !is_all => return Ok(None),
            [] | [b'\n', ..] | [b'\r', b'\n', ..] => return Ok(Some((at + end, at + end))),
            _ => from = end,
        }
    }
    if is_all { damaged("its tree has no end") } else { Ok(None) }
}

impl Layout {
    pub fn of(file: &dyn Source) -> Result<Layout> {
        // The index is at the end, and will be needed as well.
        file.prepare(file.size().saturating_sub(FIRST / 2)..file.size());
        if file.is_far() {
            // With one question, although the first look is only at a few bytes.
            file.prepare(0..FIRST.min(file.size()));
        }
        let mut start = [0; 9];
        if file.size() > start.len() as u64 {
            file.read_at(&mut start, 0)?;
        }
        if is_fits(&start) { Layout::in_fits(file) } else { Layout::alone(file) }
    }

    /// The layout of an ASDF file in one of FITS.
    fn in_fits(file: &dyn Source) -> Result<Layout> {
        let hdus = Hdus::of(file)?;
        let range = hdus.asdf()?;
        let mut layout = Layout::alone(&Part { file, range: range.clone() })?;
        for block in &mut layout.blocks {
            block.at += range.start;
            block.end = block.end.saturating_add(range.start);
        }
        for Hdu { data: Range { start, end }, .. } in &hdus.list {
            let (used, label, checksum) = (end - start, [0; 4], [0; 16]);
            layout.blocks.push(Block { at: *start, used, size: used, label, checksum, end: *end, is_open: false });
            layout.pieces.push(Lock::default());
        }
        layout.hdus = Some(hdus);
        Ok(layout)
    }

    /// The layout of a file that is ASDF as a whole.
    fn alone(file: &dyn Source) -> Result<Layout> {
        let mut len = FIRST;
        let (bytes, tree, end) = loop {
            len = len.min(file.size());
            let bytes = file.read_range(0..len)?;
            if let Some((tree, end)) = tree_in(&bytes, len == file.size())? {
                break (bytes, tree, end);
            }
            if len >= LONGEST {
                return Err(Error::Unsupported("the tree of this file is longer than 256 MB".into()));
            }
            len = (4 * len).min(LONGEST);
        };
        let text = std::str::from_utf8(&bytes[..tree]);
        let text = text.or_else(|_| damaged("its tree is not in UTF-8"))?;
        // The lines before `%YAML` are comments.
        let tree = Tree::parse(text)?;
        let blocks = match first_block(file, &bytes, end)? {
            Some(first) => match by_index(file, first)? {
                Some(blocks) => blocks,
                None => one_by_one(file, first)?,
            },
            None => vec![],
        };
        let pieces = blocks.iter().map(|_| Lock::default()).collect();
        Ok(Layout { tree, own: blocks.len(), blocks, hdus: None, pieces })
    }

    /// About how many bytes this takes in memory.
    pub fn memory(&self) -> usize {
        let hdus = self.hdus.as_ref().map_or(0, Hdus::memory);
        100 * self.tree.len() + 150 * self.blocks.len() + hdus
    }

    /// The block that arrays of other files are in, if they name this one.
    pub fn first(&self) -> Option<&Block> {
        self.blocks[..self.own].first()
    }

    /// The pieces of a block.
    pub fn pieces(&self, file: &dyn Source, number: usize) -> Result<Arc<Pieces>> {
        if let Some(pieces) = &*self.pieces[number].lock() {
            return Ok(pieces.clone());
        }
        // Without the lock, because this can wait for a server. If two do the same, both are right.
        let pieces = Arc::new(pieces_of(file, &self.blocks[number])?);
        *self.pieces[number].lock() = Some(pieces.clone());
        Ok(pieces)
    }
}

/// A part of a file, for somebody who takes it for a whole one.
struct Part<'a> {
    file: &'a dyn Source,
    range: Range<u64>,
}

impl Part<'_> {
    fn of(&self, range: Range<u64>) -> Range<u64> {
        let place = |at: u64| self.range.end.min(self.range.start.saturating_add(at));
        place(range.start)..place(range.end)
    }
}

impl Source for Part<'_> {
    fn size(&self) -> u64 {
        self.range.end - self.range.start
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        check(&(at..at.saturating_add(out.len() as u64)), self.size())?;
        self.file.read_at(out, self.range.start + at)
    }

    fn prepare(&self, range: Range<u64>) {
        self.file.prepare(self.of(range));
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        self.file.begin(&ranges.iter().map(|range| self.of(range.clone())).collect::<Vec<_>>());
    }

    fn is_far(&self) -> bool {
        self.file.is_far()
    }
}

/// The first block is behind the tree, maybe with bytes between them that mean nothing.
fn first_block(file: &dyn Source, bytes: &[u8], end: usize) -> Result<Option<u64>> {
    let find = |bytes: &[u8]| bytes.windows(MAGIC.len()).position(|four| four == MAGIC);
    if let Some(found) = find(&bytes[end..]) {
        return Ok(Some((end + found) as u64));
    }
    // The magic can begin in the last three bytes.
    let mut at = (bytes.len().saturating_sub(3)).max(end) as u64;
    let last = file.size().min(at + LONGEST);
    while at + (MAGIC.len() as u64) <= last {
        let part = file.read_range(at..last.min(at + (1 << 20)))?;
        if let Some(found) = find(&part) {
            return Ok(Some(at + found as u64));
        }
        at += part.len() as u64 - 3;
    }
    Ok(None)
}

/// The block whose magic is at this place, or None if there is none.
fn block_at(file: &dyn Source, at: u64) -> Result<Option<Block>> {
    if at.checked_add(MAGIC.len() as u64).is_none_or(|end| end > file.size()) {
        return Ok(None);
    }
    let mut head = [0; HEAD];
    if at + HEAD as u64 > file.size() {
        let part = file.read_range(at..file.size())?;
        return if part.starts_with(MAGIC) { damaged("it ends within the head of a block") } else { Ok(None) };
    }
    file.read_at(&mut head, at)?;
    if !head.starts_with(MAGIC) {
        return Ok(None);
    }
    let long = |from: usize| u64::from_be_bytes(head[from..from + 8].try_into().unwrap());
    let len = u16::from_be_bytes([head[4], head[5]]);
    if len < 48 {
        return damaged("the head of a block is too short");
    }
    let start = at + 6 + u64::from(len);
    let is_open = head[9] & 1 != 0;
    let label = head[10..14].try_into().unwrap();
    let checksum = head[38..54].try_into().unwrap();
    let Some(left) = file.size().checked_sub(start) else { return damaged("it ends within the head of a block") };
    let block = if is_open {
        Block { at: start, used: left, size: left, label, checksum: [0; 16], end: file.size(), is_open }
    } else {
        let (allocated, used, size) = (long(14), long(22), long(30));
        if used > allocated || used > left {
            return damaged("it ends within a block");
        }
        // The room behind the bytes of the last block can be missing.
        Block { at: start, used, size, label, checksum, end: start.saturating_add(allocated), is_open }
    };
    let is_plain = block.label == [0; 4];
    if is_open && !is_plain || is_plain && block.used != block.size {
        return damaged("the head of a block contradicts itself");
    }
    Ok(Some(block))
}

fn one_by_one(file: &dyn Source, first: u64) -> Result<Vec<Block>> {
    let mut blocks: Vec<Block> = vec![];
    let mut at = first;
    while let Some(block) = block_at(file, at)? {
        at = block.end;
        let is_last = block.is_open;
        blocks.push(block);
        if is_last {
            break;
        }
        if blocks.len() > MOST {
            return Err(Error::Unsupported("this file has more than 65,536 blocks".into()));
        }
    }
    Ok(blocks)
}

/// The blocks from the list at the end of a file, or None if it has none, or one that is not right. A program that has
/// changed the file can have left an old one behind, so each block has to begin where the one before it ends.
fn by_index(file: &dyn Source, first: u64) -> Result<Option<Vec<Block>>> {
    let mut len = FIRST / 2;
    let (bytes, start) = loop {
        let start = file.size().saturating_sub(len).max(first);
        let bytes = file.read_range(start..file.size())?;
        if let Some(found) = bytes.windows(INDEX.len()).rposition(|part| part == INDEX) {
            let at = start + found as u64;
            break (bytes[found + INDEX.len()..].to_vec(), at);
        }
        // Each entry takes at least four bytes. A list that is longer than this ends with one of them.
        let is_list = bytes.trim_ascii_end().ends_with(b"...");
        if start == first || !is_list || len > 32 * MOST as u64 {
            return Ok(None);
        }
        len *= 8;
    };
    let Ok(text) = String::from_utf8(bytes) else { return Ok(None) };
    let Ok(list) = Tree::parse(&text) else { return Ok(None) };
    let Some(items) = list.list(list.root()) else { return Ok(None) };
    let places: Option<Vec<u64>> = items.iter().map(|id| list.int(*id).and_then(|at| at.try_into().ok())).collect();
    let Some(places) = places else { return Ok(None) };
    if places.first() != Some(&first) || !places.is_sorted() || places.len() > MOST {
        return Ok(None);
    }
    let ranges: Vec<_> = places.iter().map(|&at| at..(at + HEAD as u64).min(file.size())).collect();
    if places.last().is_some_and(|last| *last >= start) {
        return Ok(None);
    }
    file.begin(&ranges);
    let mut blocks: Vec<Block> = Vec::with_capacity(places.len());
    for at in places {
        if blocks.last().is_some_and(|before| before.end != at) {
            return Ok(None);
        }
        match block_at(file, at) {
            Ok(Some(block)) => blocks.push(block),
            Ok(None) | Err(Error::File(_)) => return Ok(None),
            Err(other) => return Err(other),
        }
    }
    Ok(blocks.last().is_some_and(|last| last.end == start).then_some(blocks))
}

/// DEFLATE makes no more of a byte than this.
const MOST_OF_DEFLATE: u64 = 1032;
/// Nor BZIP2: a block of its 900,000 numbers can take 40 bytes, and 5 of the numbers can stand for 259 bytes.
const MOST_OF_BZIP2: u64 = 1_200_000;
/// Nor LZ4, where each further byte of a length stands for so many.
const MOST_OF_LZ4: u64 = 255;
/// Nor Zstandard: a block of 128 KB takes at least 4 bytes. Blosc packs with it at best.
const MOST_OF_ZSTD: u64 = 1 << 15;

fn pieces_of(file: &dyn Source, block: &Block) -> Result<Pieces> {
    let Block { at, used, size, .. } = *block;
    let codec = block.codec()?;
    let most = match codec {
        Codec::Plain => 1,
        Codec::Zlib => MOST_OF_DEFLATE,
        Codec::Bzip2 => MOST_OF_BZIP2,
        Codec::Lz4 | Codec::Lz4Frame => MOST_OF_LZ4,
        Codec::Zstd | Codec::Blosc => MOST_OF_ZSTD,
    };
    if size > used.saturating_mul(most) {
        return damaged("a block claims to be larger than it can be");
    }
    match codec {
        Codec::Lz4 => return Ok(Pieces { list: lz4_pieces(file, block)?, head: None }),
        Codec::Blosc => {
            if let Some(pieces) = blosc_pieces(file, block)? {
                return Ok(pieces);
            }
        }
        _ => {}
    }
    let list = if size == 0 { vec![] } else { vec![Piece { at, used, first: 0, size }] };
    Ok(Pieces { list, head: None })
}

/// The blocks of a chunk of Blosc, which are unpacked one by one. None if it is not one of the usual kind, or damaged:
/// then it is unpacked as a whole, or that is an error.
fn blosc_pieces(file: &dyn Source, block: &Block) -> Result<Option<Pieces>> {
    /// Both kinds of sorted bytes at once stand for Blosc 2, and the third bit for bytes that are not packed.
    const IS_NEW: u8 = 1 | 4;
    const IS_COPY: u8 = 2;
    let mut head = [0; 16];
    if block.used < head.len() as u64 || block.size == 0 {
        return Ok(None);
    }
    file.read_at(&mut head, block.at)?;
    let long = |from: usize| u64::from(u32::from_le_bytes(head[from..from + 4].try_into().unwrap()));
    let (flags, all, each) = (head[2], long(4), long(8));
    if flags & IS_NEW == IS_NEW || flags & IS_COPY != 0 || all != block.size || each == 0 {
        return Ok(None);
    }
    let count = all.div_ceil(each);
    let first = 16 + 4 * count;
    if count == 1 || first > block.used {
        return Ok(None);
    }
    let starts = file.read_range(block.at + 16..block.at + first)?;
    let starts: Vec<u64> = starts.as_chunks().0.iter().map(|start| u32::from_le_bytes(*start).into()).collect();
    if starts.iter().any(|start| !(first..block.used).contains(start)) {
        return Ok(None);
    }
    // Several threads have written them, so they can be in any order. Each ends where the next one begins.
    let mut sorted = starts.clone();
    sorted.sort_unstable();
    let list = starts.iter().zip(0..).map(|(&start, i)| {
        let end = sorted.get(sorted.partition_point(|other| *other <= start)).copied().unwrap_or(block.used);
        Piece { at: block.at + start, used: end - start, first: i * each, size: each.min(all - i * each) }
    });
    Ok(Some(Pieces { list: list.collect(), head: Some(head) }))
}

/// The library asdf cuts a block into pieces of 4 MB. In front of each are the length of its packed bytes, with the
/// highest byte first, and then, as a part of them, the length of the others, with the lowest one first.
fn lz4_pieces(file: &dyn Source, block: &Block) -> Result<Vec<Piece>> {
    const HEAD: u64 = 8;
    const SHORT: u64 = 8 << 20;
    let end = block.at + block.used;
    let mut pieces: Vec<Piece> = vec![];
    let (mut at, mut first) = (block.at, 0);
    // Each head only says where the next one is, and a server takes a round trip for each question. So ask for all of a
    // block that is short, and otherwise for the places where the heads are if no piece gets smaller.
    let mut can_guess = file.is_far() && block.used > SHORT;
    if file.is_far() && !can_guess {
        file.prepare(block.at..end);
    }
    while at < end {
        if end - at < HEAD {
            return damaged("a block ends within the head of a piece");
        }
        let mut head = [0; HEAD as usize];
        file.read_at(&mut head, at)?;
        let used = u64::from(u32::from_be_bytes(head[..4].try_into().unwrap()));
        let size = u64::from(u32::from_le_bytes(head[4..].try_into().unwrap()));
        if used < 4 || used > end - at - 4 || size > 255 * used {
            return damaged("the head of a piece of a block is wrong");
        }
        pieces.push(Piece { at: at + HEAD, used: used - 4, first, size });
        first += size;
        at += 4 + used;
        if can_guess && used - 4 >= size {
            let places = (0..1024).map(|i| at + i * (4 + used)).take_while(|at| at + HEAD <= end);
            file.begin(&places.map(|at| at..at + HEAD).collect::<Vec<_>>());
            can_guess = false;
        }
        if pieces.len() > (1 << 24) {
            return damaged("a block has too many pieces");
        }
    }
    if first != block.size {
        return damaged("the pieces of a block have another length than it says");
    }
    Ok(pieces)
}
