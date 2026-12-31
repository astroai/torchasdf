//! Any bytes are a file, or an error. A part of an array has the same numbers as the whole one, also with a mask. What
//! was in a file is the same in a copy.
//!
//!     python fuzz/seeds.py fuzz/corpus/file
//!     cargo +nightly fuzz run file -- -max_len=20000 -rss_limit_mb=4000

#![no_main]

use bolide_base::Result;
use bolide_base::file::Bytes;
use libfuzzer_sys::fuzz_target;
use std::collections::HashSet;
use std::sync::Arc;
use torchasdf::array::{Description, Type, is_array};
use torchasdf::file::File;
use torchasdf::mask::read_masked;
use torchasdf::read::{Axis, Open, Wanted, check, read};
use torchasdf::tree::{Id, Tree, Value};
use torchasdf::yaml;

/// No array is read that is larger. A small file can have one that is packed well.
const MOST: u64 = 1 << 22;

fn leaves(about: Description, found: &mut Vec<Description>) {
    match &about.of {
        Type::Record { fields, .. } => {
            let fields: Vec<_> = fields.iter().map(|field| about.field(&field.name)).collect();
            fields.into_iter().flatten().for_each(|field| leaves(field, found));
        }
        _ => found.push(about),
    }
}

fn bytes_of(open: &Open, of: &Description, axes: Vec<Axis>) -> Result<Vec<u8>> {
    let shape = axes.iter().map(|axis| axis.count).collect();
    Ok(read(open, &[Wanted { of, boxes: vec![axes], shape }])?[0].bytes().to_vec())
}

/// Which elements have no value.
fn mask_of(open: &Open, of: &Description, axes: Vec<Axis>) -> Result<Option<Vec<u8>>> {
    let shape = axes.iter().map(|axis| axis.count).collect();
    let made = read_masked(open, &[Wanted { of, boxes: vec![axes], shape }])?;
    Ok(made[0].1.as_ref().map(|mask| mask.bytes().to_vec()))
}

/// Whether two trees say the same.
fn is_same(one: &Tree, other: &Tree) -> bool {
    let mut left: Vec<(Id, Id)> = vec![(one.root(), other.root())];
    let mut seen = HashSet::new();
    while let Some((a, b)) = left.pop() {
        if !seen.insert((a, b)) {
            continue;
        }
        let (a, b) = (one.node(a), other.node(b));
        let is_same = a.tag == b.tag
            && match (&a.value, &b.value) {
                (Value::List(a), Value::List(b)) => {
                    left.extend(a.iter().copied().zip(b.iter().copied()));
                    a.len() == b.len()
                }
                (Value::Map(a), Value::Map(b)) => {
                    left.extend(a.iter().zip(b).flat_map(|(a, b)| [(a.0, b.0), (a.1, b.1)]));
                    a.len() == b.len()
                }
                (Value::Float(a), Value::Float(b)) => a.0.to_bits() == b.0.to_bits() || a.0.is_nan() && b.0.is_nan(),
                (a, b) => format!("{a:?}") == format!("{b:?}"),
            };
        if !is_same {
            eprintln!("{a:?} is {b:?} in the copy");
            return false;
        }
    }
    true
}

fn look(open: &Open, seed: u64) -> Result<()> {
    let tree = &open.layout.tree;
    if let Ok(text) = yaml::lines(tree) {
        let text = format!("%YAML 1.1\n%TAG ! {}\n--- {text}...\n", yaml::STANDARD);
        let copy = Tree::parse(&text).unwrap_or_else(|error| panic!("{error}:\n{text}"));
        assert!(is_same(tree, &copy), "{text}");
    }
    let mut found = vec![];
    for id in (0..tree.len()).filter(|id| is_array(tree, *id)) {
        if let Ok(about) = Description::of(&open.layout, id) {
            leaves(about, &mut found);
        }
    }
    for about in found.iter().take(8) {
        let size = about.of.size();
        let count = about.shape.iter().product::<u64>();
        if count * size as u64 > MOST || count == 0 {
            continue;
        }
        let axes = about.shape.iter().map(|len| Axis { start: 0, count: *len as usize, step: 1 });
        let axes: Vec<Axis> = axes.collect();
        let Ok(all) = bytes_of(open, about, axes.clone()) else { continue };
        let mask = mask_of(open, about, axes);
        // A part that depends on the bytes of the file.
        let mut random = seed;
        let mut next = |below: u64| {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (random >> 33) % below
        };
        let part = about.shape.iter().map(|&len| {
            let (start, step) = (next(len), 1 + next(3));
            Axis { start, count: 1 + next((len - start).div_ceil(step)) as usize, step }
        });
        let part: Vec<Axis> = part.collect();
        let mut places = vec![0];
        for (axis, &len) in part.iter().zip(&about.shape) {
            let indices = (0..axis.count as u64).map(|i| axis.start + i * axis.step);
            places = places.iter().flat_map(|place| indices.clone().map(move |i| place * len + i)).collect();
        }
        let wanted: Vec<u8> = places.iter().flat_map(|&i| &all[i as usize * size..][..size]).copied().collect();
        assert!(bytes_of(open, about, part.clone()).expect("all of it could be read") == wanted);
        if let Ok(Some(mask)) = mask {
            let wanted: Vec<u8> = places.iter().map(|&i| mask[i as usize]).collect();
            assert!(mask_of(open, about, part).expect("all of it could be read") == Some(wanted));
        }
    }
    check(open).map(|_| ())
}

fuzz_target!(|bytes: &[u8]| {
    let seed = bytes.iter().fold(1u64, |all, byte| all.wrapping_mul(31).wrapping_add(u64::from(*byte)));
    let shared = Arc::new(bytes.to_vec());
    if let Ok(file) = File::of(Bytes(shared), "bytes") {
        let _ = file.with(|open| look(open, seed));
    }
});
