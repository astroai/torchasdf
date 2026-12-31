//! Files of FITS with an ASDF file in them, such as those of Webb. The tree of that one names arrays in the FITS file:
//! `fits:SCI,1` stands for the data of the HDU that has this name and version.
//!
//! This knows only as much about FITS as such a file needs. For compressed images, scaled numbers, and everything else
//! that FITS has, there is torchfits.

use std::collections::HashMap;
use std::ops::Range;

use bolide_base::{DType, Error, Result, Source};

use crate::array::{Field, Form, Kind, Type, product};
use crate::blocks::{LONGEST, MOST};

/// What the source of an array begins with that is in the FITS file.
pub const PREFIX: &str = "fits:";
/// The bytes of a FITS file come in blocks of this size.
const BLOCK: u64 = 2880;
const CARD: usize = 80;
/// Most headers are shorter.
const FIRST: u64 = 4 * BLOCK;
/// While there is so little between two headers, somebody who reads from a server asks for the next ones ahead of time.
const NEAR: u64 = 1 << 20;
const AHEAD: u64 = 32;
const MOST_AHEAD: u64 = 1 << 24;

/// The header of one HDU, and where its data are.
#[derive(Clone, Debug, Hash)]
pub struct Hdu {
    /// In capital letters.
    name: String,
    version: i64,
    /// Without the bytes that only fill up the last block.
    pub data: Range<u64>,
    /// Or why nobody can read it here.
    pub array: std::result::Result<Data, String>,
}

/// The array in an HDU: an image, or the rows of a table.
#[derive(Clone, Debug, Hash)]
pub struct Data {
    pub of: Type,
    pub shape: Vec<u64>,
}

/// The HDUs of a file.
#[derive(Default)]
pub struct Hdus {
    pub list: Vec<Hdu>,
    /// By name and version. None if there are several of them.
    names: HashMap<(String, i64), Option<usize>>,
}

fn damaged<T>(what: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("the file is damaged: {what}")))
}

/// Whether a file begins like one of FITS.
pub fn is_fits(first: &[u8]) -> bool {
    first.starts_with(b"SIMPLE  =")
}

impl Hdus {
    /// Go from header to header.
    pub fn of(file: &dyn Source) -> Result<Hdus> {
        let mut list: Vec<Hdu> = vec![];
        let mut at = 0;
        // Up to where the file is on its way.
        let mut asked = 0;
        while at < file.size() {
            if file.is_far()
                && let Some(step) = at.checked_div(list.len() as u64)
                && step < NEAR
            {
                // More and more at once, because a server takes about as long for a few bytes as for a million.
                let window = (AHEAD * step).max(at).min(MOST_AHEAD);
                if at + window / 2 > asked {
                    let end = file.size().min(at + window);
                    file.prepare(asked.clamp(at, end)..end);
                    asked = end;
                }
            }
            let Some(header) = header_at(file, at, list.is_empty())? else { break };
            let cards = Cards::of(&header);
            let start = at + header.len() as u64;
            let (size, array) = cards.data(list.is_empty())?;
            let Some(end) = start.checked_add(size) else { return damaged("the data of an HDU have no end") };
            let array = if end > file.size() { Err("the file ends before it does".into()) } else { array };
            let name = match cards.text("EXTNAME") {
                Some(name) => name.to_uppercase(),
                None if list.is_empty() => "PRIMARY".into(),
                None => String::new(),
            };
            let version = cards.int("EXTVER").unwrap_or(1);
            list.push(Hdu { name, version, data: start..end.min(file.size()), array });
            if list.len() > MOST {
                return Err(Error::Unsupported("this file has more than 65,536 HDUs".into()));
            }
            at = end.next_multiple_of(BLOCK);
        }
        let mut names = HashMap::new();
        for (i, hdu) in list.iter().enumerate() {
            let known = names.entry((hdu.name.clone(), hdu.version));
            known.and_modify(|known| *known = None).or_insert(Some(i));
        }
        Ok(Hdus { list, names })
    }

    /// About how many bytes this takes in memory.
    pub fn memory(&self) -> usize {
        let columns = |hdu: &Hdu| match &hdu.array {
            Ok(Data { of: Type::Record { fields, .. }, .. }) => fields.len(),
            _ => 0,
        };
        self.list.iter().map(|hdu| 300 + 100 * columns(hdu)).sum()
    }

    /// The bytes of the ASDF file, which are the only cell of a table, or an image.
    pub fn asdf(&self) -> Result<Range<u64>> {
        let Some(found) = self.list.iter().find(|hdu| hdu.name == "ASDF") else {
            return Err(Error::Unsupported("this FITS file has no ASDF in it. torchfits reads such files".into()));
        };
        match &found.array {
            Ok(_) => Ok(found.data.clone()),
            Err(trouble) => damaged(format!("the ASDF in this FITS file cannot be read: {trouble}")),
        }
    }

    /// The number of the HDU that a source stands for: a name and a version, or only a number if it has no name.
    pub fn find(&self, source: &str) -> Result<usize> {
        let (name, number) = match source.rsplit_once(',') {
            Some((name, number)) => (Some(name), number),
            None => (None, source),
        };
        let found = match (name, number.trim().parse::<i64>()) {
            (Some(name), Ok(version)) => match self.names.get(&(name.trim().to_uppercase(), version)) {
                Some(None) => {
                    return damaged(format!("an array is in the HDU {source}, and there are several of them"));
                }
                Some(found) => *found,
                None => None,
            },
            (None, Ok(number)) => usize::try_from(number).ok().filter(|number| *number < self.list.len()),
            _ => None,
        };
        found.map_or_else(|| damaged(format!("an array is in the HDU {source}, which the file does not have")), Ok)
    }
}

/// The header that begins here, with all of its blocks. None if there is something else behind the last HDU.
fn header_at(file: &dyn Source, at: u64, is_first: bool) -> Result<Option<Vec<u8>>> {
    let mut len = FIRST;
    loop {
        let end = file.size().min(at.saturating_add(len));
        let mut bytes = file.read_range(at..end)?;
        if !is_first && !bytes.starts_with(b"XTENSION") {
            return Ok(None);
        }
        let cards = bytes.as_chunks::<CARD>().0;
        if let Some(last) = cards.iter().position(|card| card.trim_ascii_end() == b"END") {
            let all = ((last + 1) * CARD).next_multiple_of(BLOCK as usize);
            if all > bytes.len() {
                return damaged("it ends within a header");
            }
            bytes.truncate(all);
            return Ok(Some(bytes));
        }
        if end == file.size() || len >= LONGEST {
            return damaged("a header has no end");
        }
        len *= 4;
    }
}

/// The values in a header, by their names. The first one counts if there are several.
struct Cards<'a>(HashMap<&'a [u8], &'a [u8]>);

impl<'a> Cards<'a> {
    fn of(header: &'a [u8]) -> Cards<'a> {
        let mut cards = HashMap::new();
        for card in header.as_chunks::<CARD>().0 {
            if &card[8..10] == b"= " {
                cards.entry(card[..8].trim_ascii_end()).or_insert(&card[10..]);
            }
        }
        Cards(cards)
    }

    /// What is in front of a comment.
    fn word(&self, name: &str) -> Option<&'a str> {
        let value = self.0.get(name.as_bytes())?;
        let end = value.iter().position(|&byte| byte == b'/').unwrap_or(value.len());
        str::from_utf8(value[..end].trim_ascii()).ok().filter(|word| !word.is_empty())
    }

    fn int(&self, name: &str) -> Option<i64> {
        self.word(name)?.parse().ok()
    }

    fn real(&self, name: &str) -> Option<f64> {
        self.word(name)?.replace(['D', 'd'], "E").parse().ok()
    }

    fn is_true(&self, name: &str) -> bool {
        self.word(name) == Some("T")
    }

    /// A text without the spaces behind it. Two quotes in it stand for one.
    fn text(&self, name: &str) -> Option<String> {
        let mut rest = self.0.get(name.as_bytes())?.trim_ascii_start().strip_prefix(b"'")?;
        let mut text = vec![];
        while let Some((&byte, after)) = rest.split_first() {
            rest = after;
            if byte == b'\'' {
                match rest.strip_prefix(b"'") {
                    Some(after) => rest = after,
                    None => break,
                }
            }
            text.push(byte);
        }
        Some(String::from_utf8_lossy(text.trim_ascii_end()).into_owned())
    }

    /// How many bytes the data have, and what they are.
    fn data(&self, is_first: bool) -> Result<(u64, std::result::Result<Data, String>)> {
        let bitpix = self.int("BITPIX");
        let axes = self.int("NAXIS").filter(|axes| (0..=999).contains(axes));
        let (Some(bitpix @ (8 | 16 | 32 | 64 | -32 | -64)), Some(axes)) = (bitpix, axes) else {
            return damaged("a header does not say what its data are");
        };
        // The first axis is the one whose elements follow each other.
        let lens = (1..=axes).rev().map(|i| self.int(&format!("NAXIS{i}")).and_then(|len| u64::try_from(len).ok()));
        let Some(mut shape) = lens.collect::<Option<Vec<_>>>() else {
            return damaged("a header does not say how long its axes are");
        };
        let count = |name, otherwise| match self.word(name) {
            None => Some(otherwise),
            Some(_) => self.int(name).and_then(|count| u64::try_from(count).ok()),
        };
        let (Some(extra), Some(groups)) = (count("PCOUNT", 0), count("GCOUNT", 1)) else {
            return damaged("a header does not say how many data it has");
        };
        let has_groups = is_first && shape.last() == Some(&0) && self.is_true("GROUPS");
        if has_groups {
            shape.pop();
        }
        let numbers = if shape.is_empty() { Some(0) } else { product(&shape) };
        let numbers = numbers.and_then(|numbers| numbers.checked_add(extra)?.checked_mul(groups));
        let Some(size) = numbers.and_then(|numbers| numbers.checked_mul(bitpix.unsigned_abs() / 8)) else {
            return damaged("the data of an HDU have no end");
        };
        let kind = if is_first { "IMAGE".into() } else { self.text("XTENSION").unwrap_or_default() };
        let array = match &*kind {
            _ if has_groups => Err("it has groups".into()),
            "IMAGE" if shape.is_empty() => Err("it has no data".into()),
            "IMAGE" => self.image(bitpix).map(|of| Data { of, shape }),
            "BINTABLE" if self.is_true("ZIMAGE") => Err("its image is compressed".into()),
            "BINTABLE" if self.is_true("ZTABLE") => Err("it is compressed".into()),
            "BINTABLE" if shape.len() == 2 && bitpix == 8 => {
                self.records(shape[1]).map(|of| Data { of, shape: vec![shape[0]] })
            }
            _ => Err(format!("nobody expects a {kind} there")),
        };
        Ok((size, array))
    }

    fn image(&self, bitpix: i64) -> std::result::Result<Type, String> {
        let dtype = match bitpix {
            8 => DType::UInt8,
            16 => DType::Int16,
            32 => DType::Int32,
            64 => DType::Int64,
            -32 => DType::Float32,
            _ => DType::Float64,
        };
        if bitpix > 0 && self.word("BLANK").is_some() {
            return Err("it says with BLANK that some of its pixels are missing".into());
        }
        shifted(dtype, self.scale(["BSCALE", "BZERO"]))
    }

    /// What to multiply numbers with, and what to add then.
    fn scale(&self, names: [&str; 2]) -> [Option<f64>; 2] {
        let [scale, zero] = names.map(|name| self.word(name).map(|_| self.real(name)));
        [scale.unwrap_or(Some(1.0)), zero.unwrap_or(Some(0.0))]
    }

    /// The rows of a table, each of which has so many bytes.
    fn records(&self, row: u64) -> std::result::Result<Type, String> {
        let count =
            self.int("TFIELDS").filter(|count| (0..=999).contains(count)).ok_or("it does not say what is in it")?;
        let mut fields = vec![];
        let mut at = 0;
        for i in 1..=count {
            let name = self.text(&format!("TTYPE{i}")).filter(|name| !name.is_empty());
            let name = name.unwrap_or_else(|| format!("col{i}"));
            let made = self.column(i).map_err(|trouble| format!("its column {name} {trouble}"))?;
            let (of, shape, repeat) = made;
            fields.push(Field { name, of, shape, at });
            at += repeat;
        }
        if at as u64 != row {
            return Err("its columns are not as long as its rows".into());
        }
        Ok(Type::Record { fields, size: at })
    }

    /// The type of a column, the shape of its cells, and how many bytes each of these has.
    fn column(&self, i: i64) -> std::result::Result<(Type, Vec<u64>, usize), String> {
        /// No row is longer, so that nothing overflows.
        const LONGEST: u64 = 1 << 32;
        let form = self.text(&format!("TFORM{i}")).ok_or("has no type")?;
        let letter = form.find(|c: char| !c.is_ascii_digit()).ok_or("has no type")?;
        let repeat = if letter == 0 { Ok(1) } else { form[..letter].parse::<u64>() };
        let repeat = repeat.ok().filter(|repeat| *repeat < LONGEST).ok_or("is too long")?;
        let dims = self.text(&format!("TDIM{i}")).and_then(|text| {
            let dims = text.trim().strip_prefix('(')?.strip_suffix(')')?.split(',');
            dims.rev().map(|len| len.trim().parse().ok()).collect::<Option<Vec<u64>>>()
        });
        // There can be more elements than that, which mean nothing. If there are fewer, this is no shape.
        let dims = dims.filter(|dims| product(dims).is_some_and(|count| count <= repeat));
        let mut shape = dims.clone().unwrap_or_else(|| if repeat == 1 { vec![] } else { vec![repeat] });
        let number = |dtype| shifted(dtype, self.scale([&format!("TSCAL{i}"), &format!("TZERO{i}")]));
        let usual = |kind, form| Ok(Type::One { kind, is_big: true, form });
        let of = match form.as_bytes()[letter] {
            b'L' => usual(Kind::Number(DType::Bool), Form::Letter),
            b'B' => number(DType::UInt8),
            b'I' => number(DType::Int16),
            b'J' => number(DType::Int32),
            b'K' => number(DType::Int64),
            b'E' => number(DType::Float32),
            b'D' => number(DType::Float64),
            b'C' => number(DType::Complex64),
            b'M' => number(DType::Complex128),
            b'A' => {
                // The first of these axes has the letters of a text.
                let len = shape.pop().unwrap_or(1);
                usual(Kind::Ascii(len as usize), Form::Spaces)
            }
            b'X' => Err("has single bits".into()),
            b'P' | b'Q' => Err("has arrays of any length".into()),
            _ => Err(format!("has an unknown type, {form}")),
        }?;
        let each = if let Type::One { kind: Kind::Ascii(_), .. } = of { 1 } else { of.size() };
        Ok((of, shape, repeat as usize * each))
    }
}

/// FITS has unsigned bytes, and signed numbers that are longer. It has the others as well, if half of their range is
/// subtracted.
fn shifted(dtype: DType, scale: [Option<f64>; 2]) -> std::result::Result<Type, String> {
    let made = |dtype, form| Ok(Type::One { kind: Kind::Number(dtype), is_big: true, form });
    match (dtype, scale) {
        (_, [Some(1.0), Some(0.0)]) => made(dtype, Form::Usual),
        (DType::UInt8, [Some(1.0), Some(-128.0)]) => made(DType::Int8, Form::Shifted),
        (DType::Int16, [Some(1.0), Some(32_768.0)]) => made(DType::UInt16, Form::Shifted),
        (DType::Int32, [Some(1.0), Some(2_147_483_648.0)]) => made(DType::UInt32, Form::Shifted),
        (DType::Int64, [Some(1.0), Some(9_223_372_036_854_775_808.0)]) => made(DType::UInt64, Form::Shifted),
        _ => Err("has numbers that are multiplied, or moved by adding something".into()),
    }
}
