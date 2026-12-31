//! Writes files: a tree, and blocks whose bytes are in memory or in other files.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use bolide_base::array::Shared;
use bolide_base::lock::Lock;
use bolide_base::system::FileExt;
use bolide_base::{Array, Error, Result, changing, copying, direct, files, pool};
use bolide_codecs::{Blosc, BloscCodec, Buffer, Encoder, Sort};
use lz4_flex::frame::{BlockMode, BlockSize, FrameEncoder, FrameInfo};
use md5::{Digest, Md5};

use crate::array::{Description, Place, is_array};
use crate::blocks::{Codec, HEAD, INDEX, Layout, MAGIC, MOST};
use crate::read::{Open, read_block};
use crate::tree::Tree;
use crate::yaml;

/// The library asdf cuts a block into pieces of this size for LZ4, and one of them is what a cutout unpacks.
const PIECE: usize = 4 << 20;
/// A block that is no longer goes to the file together with its head, and with others like it.
const SMALL: usize = 64 << 10;
/// So many bytes for each thread are packed before they are written.
const LOAD: usize = 16 << 20;
/// Bytes of another file that go through memory at once.
const COPY: u64 = 8 << 20;

/// Where the bytes of a new block are.
#[derive(Clone)]
pub enum Content {
    Memory(Shared),
    /// A block of another file, by its number.
    Block(Arc<Open>, usize),
}

/// A block of a new file.
pub struct NewBlock {
    pub content: Content,
    /// None leaves the bytes as they are, which can be packed already in another file.
    pub codec: Option<Codec>,
    pub level: Option<i32>,
    /// The bytes of a number, which Blosc needs to know.
    pub size: usize,
}

/// Everything that is in a new file. The tree has the numbers of the blocks.
pub struct Document {
    pub tree: Tree,
    pub blocks: Vec<NewBlock>,
    /// Whether the last block has no end, so that somebody can [`append`] to it. Its bytes are in memory then.
    pub is_open: bool,
    /// Whether blocks have the MD5 of their bytes. Those of another file that stay as they are keep what they have.
    pub has_checksums: bool,
}

/// Where a file goes.
pub enum Sink<'a> {
    File(&'a fs::File),
    Memory(Lock<Vec<u8>>),
}

fn failed(error: impl std::fmt::Display) -> Error {
    Error::File(error.to_string())
}

impl Sink<'_> {
    fn put(&self, bytes: &[u8], at: u64) -> Result<()> {
        match self {
            // This finds out whether a disk is quicker without the cache of the system.
            Sink::File(file) => direct::write_new_bytes(file, at, bytes, 1).map_err(failed),
            Sink::Memory(memory) => {
                let (mut memory, start) = (memory.lock(), at as usize);
                if memory.len() < start + bytes.len() {
                    memory.resize(start + bytes.len(), 0);
                }
                memory[start..start + bytes.len()].copy_from_slice(bytes);
                Ok(())
            }
        }
    }

    /// Bytes of another file, from `at` on.
    fn copy(&self, from: &Open, range: Range<u64>, at: u64) -> Result<()> {
        if let (Sink::File(file), Some(disk)) = (self, &from.disk) {
            // Some file systems need no copy for that.
            return copying::copy(disk.file(), range, file, at, 1).map_err(failed);
        }
        let mut start = range.start;
        while start < range.end {
            let part = start..range.end.min(start + COPY);
            self.put(&from.origin.read_range(part.clone())?, at + (start - range.start))?;
            start = part.end;
        }
        Ok(())
    }
}

/// Bytes that go to the file.
enum Held {
    Memory(Shared),
    Copy(Arc<Open>, Range<u64>),
    Made(Vec<u8>),
}

impl Held {
    fn len(&self) -> u64 {
        match self {
            Held::Memory(bytes) => (**bytes).as_ref().len() as u64,
            Held::Copy(_, range) => range.end - range.start,
            Held::Made(bytes) => bytes.len() as u64,
        }
    }

    /// None if they are not in memory.
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            Held::Memory(bytes) => Some((**bytes).as_ref()),
            Held::Made(bytes) => Some(bytes),
            Held::Copy(..) => None,
        }
    }
}

/// What a thread does before anybody knows where the bytes go.
enum Task {
    /// All of a short block, with its head.
    Small { content: Held, about: Head, codec: Codec, level: Option<i32>, size: usize, has_checksum: bool },
    /// Bytes of the block with this number among the long ones. Nothing has to be done with them.
    Ready(usize, Held),
    /// One piece for LZ4.
    Piece(usize, Shared, Range<usize>),
    /// All bytes of a block, for codecs that have only one piece.
    Whole { long: usize, bytes: Shared, codec: Codec, level: Option<i32>, size: usize },
}

/// Bytes with their place in the file. Those of a long block have its number.
struct Part {
    long: Option<usize>,
    held: Held,
    at: u64,
}

/// What the head of a block says.
#[derive(Clone, Default)]
struct Head {
    label: [u8; 4],
    used: u64,
    size: u64,
    checksum: [u8; 16],
    is_open: bool,
}

impl Head {
    fn bytes(&self) -> [u8; HEAD] {
        let mut head = [0; HEAD];
        head[..4].copy_from_slice(MAGIC);
        head[4..6].copy_from_slice(&(HEAD as u16 - 6).to_be_bytes());
        head[9] = self.is_open.into();
        if !self.is_open {
            head[10..14].copy_from_slice(&self.label);
            for (at, size) in [(14, self.used), (22, self.used), (30, self.size)] {
                head[at..at + 8].copy_from_slice(&size.to_be_bytes());
            }
            head[38..].copy_from_slice(&self.checksum);
        }
        head
    }
}

/// A block that is too long to write it in one go.
struct Long {
    head: Head,
    at: Option<u64>,
    sum: Option<Md5>,
}

thread_local! {
    static ROOM: RefCell<(Encoder, Buffer)> = RefCell::default();
}

/// Bytes that were read from another file.
struct Loaded(Array);

impl AsRef<[u8]> for Loaded {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes()
    }
}

struct Writer<'a> {
    sink: &'a Sink<'a>,
    /// The place behind everything so far.
    at: u64,
    long: Vec<Long>,
    /// Where all blocks begin.
    places: Vec<u64>,
    tasks: Vec<Task>,
    load: usize,
    /// Bytes that have a place and are not written yet.
    parts: Vec<Part>,
    /// Memory that can be used again.
    rooms: Lock<Vec<Vec<u8>>>,
}

impl Document {
    pub fn write(&self, sink: &Sink) -> Result<()> {
        if self.blocks.len() > MOST {
            return Err(Error::Argument("a file can have no more than 65,536 blocks. Write some arrays inline".into()));
        }
        let version = if self.tree.is_old() { "1.5.0" } else { "1.6.0" };
        let header = format!("#ASDF 1.0.0\n#ASDF_STANDARD {version}\n%YAML 1.1\n%TAG ! {}\n---", yaml::STANDARD);
        let text = format!("{header} {}...\n", yaml::lines(&self.tree)?);
        let mut writer = Writer {
            sink,
            at: text.len() as u64,
            long: vec![],
            places: vec![],
            tasks: vec![],
            load: 0,
            parts: vec![Part { long: None, held: Held::Made(text.into()), at: 0 }],
            rooms: Lock::default(),
        };
        for (i, block) in self.blocks.iter().enumerate() {
            let is_open = self.is_open && i + 1 == self.blocks.len();
            writer.add(block, is_open, self.has_checksums)?;
        }
        while !writer.tasks.is_empty() || !writer.parts.is_empty() {
            writer.round()?;
        }
        for Long { mut head, at, sum } in std::mem::take(&mut writer.long) {
            if let Some(sum) = sum {
                head.checksum = sum.finalize().into();
            }
            sink.put(&head.bytes(), at.unwrap_or_default())?;
        }
        if !self.is_open && !writer.places.is_empty() {
            let mut index = format!("{}\n%YAML 1.1\n---\n", String::from_utf8_lossy(INDEX));
            writer.places.iter().for_each(|at| _ = writeln!(index, "- {at}"));
            sink.put(format!("{index}...\n").as_bytes(), writer.at)?;
        }
        Ok(())
    }
}

impl Writer<'_> {
    fn add(&mut self, block: &NewBlock, is_open: bool, has_checksums: bool) -> Result<()> {
        let NewBlock { level, size, .. } = *block;
        let mut about = Head { is_open, ..Head::default() };
        let mut codec = block.codec.unwrap_or(Codec::Plain);
        let content = match &block.content {
            Content::Memory(bytes) => Held::Memory(bytes.clone()),
            Content::Block(open, number) => {
                let from = &open.layout.blocks[*number];
                if block.codec.is_none_or(|codec| level.is_none() && from.codec().ok() == Some(codec)) {
                    about =
                        Head { label: from.label, used: from.used, size: from.size, checksum: from.checksum, is_open };
                    codec = Codec::Plain;
                    Held::Copy(open.clone(), from.at..from.at + from.used)
                } else {
                    let bytes = read_block(open, *number)?;
                    self.load += bytes.bytes().len();
                    Held::Memory(Arc::new(Loaded(bytes)))
                }
            }
        };
        let len = content.len();
        let has_checksum = has_checksums && !is_open && matches!(content, Held::Memory(_));
        if matches!(content, Held::Memory(_)) {
            // Nothing cannot become less.
            codec = if len == 0 { Codec::Plain } else { codec };
            (about.label, about.size, about.used) = (codec.label(), len, 0);
        }
        self.load += SMALL;
        if len <= SMALL as u64 {
            self.tasks.push(Task::Small { content, about, codec, level, size, has_checksum });
        } else {
            let long = self.long.len();
            about.used = 0;
            self.long.push(Long { head: about, at: None, sum: has_checksum.then(Md5::new) });
            match (content, codec) {
                (Held::Memory(bytes), Codec::Lz4) => {
                    no_level(codec, level)?;
                    for start in (0..len as usize).step_by(PIECE) {
                        let end = (len as usize).min(start + PIECE);
                        self.push(Task::Piece(long, bytes.clone(), start..end), end - start)?;
                    }
                }
                (Held::Memory(bytes), codec) if codec != Codec::Plain => {
                    self.push(Task::Whole { long, bytes, codec, level, size }, len as usize)?;
                }
                (content, _) => self.tasks.push(Task::Ready(long, content)),
            }
        }
        self.push_if_full()
    }

    fn push(&mut self, task: Task, load: usize) -> Result<()> {
        self.tasks.push(task);
        self.load += load;
        self.push_if_full()
    }

    fn push_if_full(&mut self) -> Result<()> {
        if self.load >= LOAD * pool::available() { self.round() } else { Ok(()) }
    }

    /// Write what has a place, and pack what comes next at the same time. The checksum of a block goes from its first
    /// byte to the last one, so only one thread can work on it.
    fn round(&mut self) -> Result<()> {
        enum Job<'a> {
            Sum(&'a mut Md5, Vec<&'a [u8]>),
            Put(&'a Part),
            Pack(Task, &'a mut Option<Part>),
        }
        let (tasks, parts) = (std::mem::take(&mut self.tasks), std::mem::take(&mut self.parts));
        self.load = 0;
        let mut packed: Vec<Option<Part>> = tasks.iter().map(|_| None).collect();
        let mut jobs = vec![];
        // The parts are in order, so those of one block follow each other.
        let first = parts.iter().find_map(|part| part.long).unwrap_or_default();
        let mut groups = parts.chunk_by(|one, next| one.long == next.long).filter(|group| group[0].long.is_some());
        let mut group = groups.next();
        for (long, i) in self.long[first..].iter_mut().zip(first..) {
            let Some(parts) = group.filter(|group| group[0].long == Some(i)) else { continue };
            group = groups.next();
            if let Some(sum) = &mut long.sum {
                jobs.push(Job::Sum(sum, parts.iter().filter_map(|part| part.held.bytes()).collect()));
            }
        }
        jobs.extend(parts.iter().map(Job::Put));
        jobs.extend(tasks.into_iter().zip(&mut packed).map(|(task, part)| Job::Pack(task, part)));
        pool::run_each(jobs, pool::available(), |job| {
            match job {
                Job::Sum(sum, bytes) => bytes.into_iter().for_each(|bytes| sum.update(bytes)),
                Job::Put(part) => match &part.held {
                    Held::Copy(open, range) => self.sink.copy(open, range.clone(), part.at)?,
                    held => self.sink.put(held.bytes().unwrap_or_default(), part.at)?,
                },
                Job::Pack(task, part) => {
                    let mut room = self.rooms.lock().pop().unwrap_or_default();
                    room.clear();
                    *part = Some(pack(task, room)?);
                }
            }
            Ok(())
        })?;
        let rooms = parts.into_iter().filter_map(|part| match part.held {
            Held::Made(room) => Some(room),
            _ => None,
        });
        self.rooms.lock().extend(rooms);
        packed.into_iter().flatten().for_each(|part| self.place(part));
        Ok(())
    }

    fn place(&mut self, mut part: Part) {
        part.at = self.at;
        let Some(long) = part.long else {
            self.places.push(self.at);
            self.at += part.held.len();
            // One write for many short blocks.
            if let (Held::Made(bytes), Some(Part { long: None, held: Held::Made(before), .. })) =
                (&part.held, self.parts.last_mut())
                && before.len() + bytes.len() <= PIECE
            {
                before.extend_from_slice(bytes);
            } else {
                self.parts.push(part);
            }
            return;
        };
        let long = &mut self.long[long];
        if long.at.is_none() {
            long.at = Some(self.at);
            self.places.push(self.at);
            self.at += HEAD as u64;
            part.at = self.at;
        }
        self.at += part.held.len();
        long.head.used += part.held.len();
        self.parts.push(part);
    }
}

fn no_level(codec: Codec, level: Option<i32>) -> Result<()> {
    match level {
        Some(_) => Err(Error::Argument(format!("{} has no levels", codec.name().unwrap_or("no compression")))),
        None => Ok(()),
    }
}

/// `room` is empty memory for the result.
fn pack(task: Task, mut room: Vec<u8>) -> Result<Part> {
    let (long, held) = match task {
        Task::Ready(long, held) => (Some(long), held),
        Task::Piece(long, bytes, range) => {
            pack_into(Codec::Lz4, None, 1, &(*bytes).as_ref()[range], &mut room)?;
            (Some(long), Held::Made(room))
        }
        Task::Whole { long, bytes, codec, level, size } => {
            pack_into(codec, level, size, (*bytes).as_ref(), &mut room)?;
            (Some(long), Held::Made(room))
        }
        Task::Small { content, mut about, codec, level, size, has_checksum } => {
            room.resize(HEAD, 0);
            match &content {
                Held::Copy(open, range) => room.extend_from_slice(&open.origin.read_range(range.clone())?),
                held => pack_into(codec, level, size, held.bytes().unwrap_or_default(), &mut room)?,
            }
            about.used = (room.len() - HEAD) as u64;
            if has_checksum {
                about.checksum = Md5::digest(&room[HEAD..]).into();
            }
            room[..HEAD].copy_from_slice(&about.bytes());
            (None, Held::Made(room))
        }
    };
    Ok(Part { long, held, at: 0 })
}

/// Adds packed bytes to others.
fn pack_into(codec: Codec, level: Option<i32>, size: usize, bytes: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let small = |level: i32| u8::try_from(level).map_err(|_| Error::Argument(format!("there is no level {level}")));
    ROOM.with_borrow_mut(|(encoder, buffer)| {
        let len = match codec {
            Codec::Plain => {
                no_level(codec, level)?;
                out.extend_from_slice(bytes);
                return Ok(());
            }
            Codec::Lz4 => {
                no_level(codec, level)?;
                for piece in bytes.chunks(PIECE) {
                    let len = encoder.lz4_block(piece, buffer)?;
                    out.extend((len as u32 + 4).to_be_bytes());
                    out.extend((piece.len() as u32).to_le_bytes());
                    out.extend_from_slice(&buffer.bytes()[..len]);
                }
                return Ok(());
            }
            Codec::Lz4Frame => {
                no_level(codec, level)?;
                let about = FrameInfo::new()
                    .block_size(BlockSize::Max4MB)
                    .block_mode(BlockMode::Independent)
                    .content_size(Some(bytes.len() as u64));
                let mut frame = FrameEncoder::with_frame_info(about, out);
                frame.write_all(bytes).map_err(failed)?;
                frame.finish().map_err(failed)?;
                return Ok(());
            }
            Codec::Zlib => encoder.zlib(small(level.unwrap_or(6))?, bytes, buffer)?,
            Codec::Bzip2 => encoder.bzip2(small(level.unwrap_or(9))?.into(), bytes, buffer)?,
            Codec::Zstd => encoder.zstd(level.unwrap_or(3), bytes, buffer)?,
            Codec::Blosc => {
                no_level(codec, level)?;
                let how = Blosc { codec: BloscCodec::Lz4, level: 5, sort: Sort::Bytes, size };
                encoder.blosc(&how, bytes, buffer)?
            }
        };
        out.extend_from_slice(&buffer.bytes()[..len]);
        // A long block is rare, and its memory could serve others.
        buffer.shrink(LOAD);
        Ok(())
    })
}

/// Add rows to an array whose block is open at the end of a file, and return how many there are now. `path` is that of
/// the array in the tree. If it is None, there has to be only one. `rows` gets what the file says about the array, and
/// gives the bytes of the new rows.
///
/// Whoever reads the file meanwhile gets the rows that were there before, or also the new ones. After an error, there
/// are none of them.
pub fn append(target: &Path, path: Option<&str>, rows: impl FnOnce(&Description) -> Result<Vec<u8>>) -> Result<u64> {
    const PATIENCE: Duration = Duration::from_secs(10);
    let wrong = |error: io::Error| Error::io(target, &error);
    // Some file systems do not show a change in a file that is open.
    files::forget(target);
    let change = changing::open(target, PATIENCE).map_err(wrong)?;
    let layout = Layout::of(&bolide_base::File::new(change.try_clone().map_err(wrong)?, target)?);
    let layout = layout.map_err(|error| error.at(target.display()))?;
    let last = layout.blocks.len().checked_sub(1).filter(|last| layout.blocks[*last].is_open);
    let Some(last) = last else {
        return Err(Error::Argument("the last block of this file has an end. Write it with stream".into()));
    };
    let tree = &layout.tree;
    let is_wanted = |id: usize| {
        let first = tree.get(id, "shape").and_then(|lens| tree.list(lens)).and_then(|lens| lens.first());
        is_array(tree, id) && first.is_some_and(|first| tree.text(*first) == Some("*"))
    };
    let mut found: Vec<usize> = match path {
        Some(path) => tree.find(path).into_iter().filter(|id| is_wanted(*id)).collect(),
        None => (0..tree.len()).filter(|id| is_wanted(*id)).collect(),
    };
    let (Some(id), None) = (found.pop(), found.pop()) else {
        return Err(Error::Argument(match path {
            Some(path) => format!("{path:?} is no array of any length"),
            None => "say which array gets the rows, because the file has none or several of any length".into(),
        }));
    };
    let of = Description::of(&layout, id)?;
    let row = crate::array::dense(&of.shape, of.of.size() as u64).filter(|dense| *dense == of.strides);
    let (Place::Block(number), Some(row @ 1..)) = (&of.place, row.and_then(|strides| strides.first().copied())) else {
        return Err(Error::Unsupported("the rows of this array do not follow each other without gaps".into()));
    };
    if *number != last {
        return Err(Error::Argument("this array is not in the last block of the file".into()));
    }
    let bytes = rows(&of)?;
    if !(bytes.len() as u64).is_multiple_of(row as u64) {
        return Err(Error::Internal("these are no whole rows".into()));
    }
    // Somebody could have stopped in the middle of a row. That one does not count, and the new ones begin there.
    let end = layout.blocks[last].at + of.offset + of.shape[0] * row as u64;
    let written = change.write_all_at(&bytes, end).and_then(|()| change.hand_over());
    if let Err(error) = written {
        let _ = change.set_len(end);
        return Err(wrong(error));
    }
    drop(change);
    files::changed(target);
    Ok(of.shape[0] + bytes.len() as u64 / row as u64)
}
