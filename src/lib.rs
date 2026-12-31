//! Reads arrays of ASDF files, and parts of them, straight into the memory of tensors, and writes such files, see
//! [`write::Document`].
//!
//! ```no_run
//! use torchasdf::array::Description;
//! use torchasdf::file::File;
//! use torchasdf::read::{Span, Wanted, read};
//!
//! let file = File::at("image.asdf");
//! let arrays = file.with(|open| {
//!     let id = open.layout.tree.find("roman/data").expect("it is there");
//!     let data = Description::of(&open.layout, id)?;
//!     // 256 rows and columns from the middle.
//!     let side = Span { start: 2000, count: 256, step: 1 };
//!     read(open, &[Wanted { of: &data, boxes: vec![vec![side; 2]], shape: vec![256; 2] }])
//! })?;
//! # Ok::<_, bolide_base::Error>(())
//! ```

pub mod array;
pub mod blocks;
pub mod file;
pub mod fits;
pub mod inline;
pub mod mask;
mod mend;
#[cfg(feature = "python")]
pub mod python;
pub mod read;
pub mod tree;
mod turn;
pub mod write;
pub mod yaml;
