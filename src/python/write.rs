//! Makes a [`Document`] of objects of Python.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::lock::Lock;
use bolide_base::publish::Draft;
use bolide_base::python::index::Selection;
use bolide_base::python::{Library, View, os_error};
use bolide_base::{Array, DType, Error};
use bolide_far::python::away;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple};

use super::give::{Wish, read_all};
use super::{Dataset, File, Inner, plain};
use crate::array::{Description, Field, Kind, Place, Type, dense, is_array};
use crate::blocks::Codec;
use crate::read::{Open, read_bytes, read_usual};
use crate::tree::{COMPLEX, Float, Id, Node, SET, Tree, Value, complex_text, is_time};
use crate::write::{Content, Document, NewBlock, Sink, append as append_rows};

/// Lists in lists are not deeper than this, so that everybody can read them.
const DEEPEST: usize = 100;
const NDARRAY: &str = "tag:stsci.edu:asdf/core/ndarray-1.1.0";
const ROOT: &str = "tag:stsci.edu:asdf/core/asdf-1.1.0";
const INTEGER: &str = "tag:stsci.edu:asdf/core/integer-1.1.0";

/// What somebody wants for all arrays, or for those at some paths and below them.
struct Rules<T> {
    all: Option<T>,
    /// And whether there was an array.
    paths: Vec<(String, T, Cell<bool>)>,
}

impl<T: Copy> Rules<T> {
    fn all(all: Option<T>) -> Rules<T> {
        Rules { all, paths: vec![] }
    }

    fn at(paths: Vec<(String, T)>) -> Rules<T> {
        Rules { all: None, paths: paths.into_iter().map(|(path, what)| (path, what, Cell::new(false))).collect() }
    }

    /// What somebody has said about this path. The longest one counts.
    fn named(&self, path: &str) -> Option<T> {
        let is_in = |rule: &str| {
            let rest = path.strip_prefix(rule);
            rest.is_some_and(|rest| rule.is_empty() || rest.is_empty() || rest.starts_with('/'))
        };
        let rules = self.paths.iter().filter(|(rule, ..)| is_in(rule));
        let rule = rules.max_by_key(|(rule, ..)| rule.len());
        rule.map(|(_, what, is_used)| {
            is_used.set(true);
            *what
        })
    }

    fn get(&self, path: &str) -> Option<T> {
        self.named(path).or(self.all)
    }

    fn check(&self) -> PyResult<()> {
        match self.paths.iter().find(|(.., is_used)| !is_used.get()) {
            Some((path, ..)) => Err(PyValueError::new_err(format!("there is no array at {path:?}"))),
            None => Ok(()),
        }
    }
}

/// `True`, or a list of paths.
#[derive(FromPyObject)]
pub enum Where {
    All(bool),
    Paths(Vec<String>),
}

impl Where {
    fn rules(self) -> Rules<bool> {
        match self {
            Where::All(all) => Rules::all(Some(all)),
            Where::Paths(paths) => Rules::at(paths.into_iter().map(|path| (path, true)).collect()),
        }
    }
}

/// The name of a codec, "input" to leave blocks of other files as they are, or None to pack nothing.
#[derive(FromPyObject)]
pub enum Packing {
    All(Option<String>),
    Paths(HashMap<String, Option<String>>),
}

impl Packing {
    fn rules(self) -> bolide_base::Result<Rules<Option<Codec>>> {
        let codec = |name: Option<String>| match name.as_deref() {
            None => Ok(Some(Codec::Plain)),
            Some("input") => Ok(None),
            Some(name) => Codec::named(name).map(Some),
        };
        match self {
            Packing::All(name) => Ok(Rules::all(Some(codec(name)?))),
            Packing::Paths(paths) => {
                let paths = paths.into_iter().map(|(path, name)| Ok((path, codec(name)?)));
                Ok(Rules::at(paths.collect::<bolide_base::Result<_>>()?))
            }
        }
    }
}

/// Bytes of Python, for as long as somebody needs them.
struct Seen(View);

impl AsRef<[u8]> for Seen {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes().unwrap_or(&[])
    }
}

/// Bytes that were read, or put in order.
struct Made(Array);

impl AsRef<[u8]> for Made {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes()
    }
}

/// An array that goes into the file.
struct New {
    content: Content,
    of: Type,
    shape: Vec<u64>,
    offset: u64,
    strides: Vec<i64>,
}

impl New {
    /// Elements without gaps.
    fn dense(bytes: Shared, of: Type, shape: Vec<u64>) -> bolide_base::Result<New> {
        let strides = dense(&shape, of.size() as u64);
        let strides = strides.ok_or_else(|| Error::Argument("an array is too large".into()))?;
        Ok(New { content: Content::Memory(bytes), of, shape, offset: 0, strides })
    }
}

struct Builder<'py> {
    py: Python<'py>,
    tree: Tree,
    blocks: Vec<NewBlock>,
    /// The blocks that go to files of their own, with the names of these.
    outside: Vec<(String, NewBlock)>,
    /// What the names of such files begin with, if there can be any.
    stem: Option<String>,
    /// The block at the end that others can go on with.
    open: Option<NewBlock>,
    /// The nodes of objects, by their addresses. The objects have to stay as long as this.
    made: HashMap<usize, (Id, Bound<'py, PyAny>)>,
    /// The addresses of those that somebody is just looking at, with a node if something in them leads back to them.
    around: Vec<(usize, Option<Id>)>,
    /// Whether the library asdf knows a class, by its address.
    classes: HashMap<usize, (bool, Bound<'py, PyAny>)>,
    /// Objects that only the library asdf knows, with the nodes that they get, and their paths.
    foreign: Vec<(Id, Bound<'py, PyAny>, String)>,
    /// Other files that have something in this one.
    files: Vec<(Arc<Inner>, Arc<Open>)>,
    /// Nodes of other files.
    copied: HashMap<(usize, Id), Id>,
    /// Blocks of other files, by the address of the file, the number of the block, and what is done with it.
    sources: HashMap<(usize, usize, Option<Codec>, bool), Id>,
    packing: Rules<Option<Codec>>,
    level: Option<i32>,
    inline: Rules<bool>,
    external: Rules<bool>,
    stream: Option<String>,
}

fn below(path: &str, name: &str) -> String {
    if path.is_empty() { name.into() } else { format!("{path}/{name}") }
}

impl<'py> Builder<'py> {
    fn new(py: Python<'py>) -> Builder<'py> {
        Builder {
            py,
            tree: Tree::default(),
            blocks: vec![],
            outside: vec![],
            stem: None,
            open: None,
            made: HashMap::new(),
            around: vec![],
            classes: HashMap::new(),
            foreign: vec![],
            files: vec![],
            copied: HashMap::new(),
            sources: HashMap::new(),
            packing: Rules::all(None),
            level: None,
            inline: Rules::all(None),
            external: Rules::all(None),
            stream: None,
        }
    }

    fn node(&mut self, value: Value) -> Id {
        self.tree.add(Node::new(value))
    }

    fn convert(&mut self, object: &Bound<'py, PyAny>, path: &str) -> PyResult<Id> {
        if object.is_none() {
            return Ok(self.node(Value::Null));
        }
        if object.is_instance_of::<PyBool>() {
            let value = Value::Bool(object.extract()?);
            return Ok(self.node(value));
        }
        if object.is_exact_instance_of::<PyInt>() {
            return self.int(object);
        }
        if object.is_exact_instance_of::<PyFloat>() {
            let value = Value::Float(Float(object.extract()?));
            return Ok(self.node(value));
        }
        if object.is_exact_instance_of::<PyString>() {
            let value = Value::Text(object.extract()?);
            return Ok(self.node(value));
        }
        if let Ok(bytes) = object.cast::<PyBytes>() {
            return Ok(self.node(Value::Bytes(bytes.as_bytes().into())));
        }
        if let Ok(number) = object.cast_exact::<PyComplex>() {
            let tag = Some(format!("{COMPLEX}1.0.0").into());
            let text = complex_text([number.real(), number.imag()]);
            return Ok(self.tree.add(Node { tag, value: Value::Text(text) }));
        }
        let address = object.as_ptr() as usize;
        if let Some((id, _)) = self.made.get(&address) {
            return Ok(*id);
        }
        if let Some((_, node)) = self.around.iter_mut().find(|(known, _)| *known == address) {
            return Ok(*node.get_or_insert_with(|| self.tree.add(Node::new(Value::Null))));
        }
        if self.around.len() >= DEEPEST {
            return Err(PyValueError::new_err(format!("{path:?} is too deep. ASDF has no more than 100 levels here")));
        }
        self.around.push((address, None));
        let id = self.build(object, path);
        let node = self.around.pop().and_then(|(_, node)| node);
        let mut id = id?;
        if let Some(node) = node {
            self.tree.set(node, self.tree.node(id).clone());
            id = node;
        }
        self.made.insert(address, (id, object.clone()));
        Ok(id)
    }

    fn int(&mut self, object: &Bound<'py, PyAny>) -> PyResult<Id> {
        if let Ok(number) = object.extract::<i64>() {
            return Ok(self.node(Value::Int(number)));
        }
        // The library asdf refuses longer numbers in the tree, but has this for them.
        let mut words = vec![];
        let mut left = object.call_method0("__abs__")?;
        while left.is_truthy()? {
            let word = left.call_method1("__and__", (u32::MAX,))?.extract()?;
            words.push(self.node(Value::Int(word)));
            left = left.call_method1("__rshift__", (32,))?;
        }
        let shape = self.tree.add_ints([words.len() as i64]);
        let words = self.node(Value::List(words));
        let datatype = self.tree.add_text("uint32");
        let pairs = vec![("data", words), ("datatype", datatype), ("shape", shape)];
        let words = self.tree.add_map(Some(NDARRAY), pairs);
        let sign = self.tree.add_text(if object.lt(0)? { "-" } else { "+" });
        let string = self.tree.add_text(object.str()?.to_cow()?.as_ref());
        let pairs = vec![("words", words), ("sign", sign), ("string", string)];
        Ok(self.tree.add_map(Some(INTEGER), pairs))
    }

    /// Anything but the simplest values.
    fn build(&mut self, object: &Bound<'py, PyAny>, path: &str) -> PyResult<Id> {
        let types = plain::types(self.py)?;
        let is = |name: &str| Ok::<_, PyErr>(object.get_type().is(&types.getattr(name)?));
        if is("TaggedDict")? || is("TaggedList")? || is("TaggedStr")? {
            let id = self.plain(object, path)?.expect("these are a dict, a list and a str");
            let tag = object.getattr("tag")?.extract::<Option<String>>()?;
            if tag.as_deref().is_some_and(|tag| tag.starts_with("tag:stsci.edu:asdf/core/ndarray-"))
                && self.tree.get(id, "source").is_some()
            {
                let text = format!("torchasdf cannot read the array {path:?}, so it cannot write it to another file");
                return Err(Error::Unsupported(text).into());
            }
            let value = self.tree.node(id).value.clone();
            return Ok(self.tree.add(Node { tag: tag.map(Arc::from), value }));
        }
        if is("Masked")? {
            let (values, mask): (Bound<'_, PyAny>, Bound<'_, PyAny>) = object.extract()?;
            if let Ok(dataset) = values.cast::<Dataset>() {
                let mask = self.mask(&mask, &dataset.get().about.shape, path)?;
                return self.dataset(dataset.get(), Some(mask), path);
            }
            let Taken::Array(new, _) = take(&values, path)? else {
                return Err(PyTypeError::new_err(format!("{path:?}: a mask is for an array")));
            };
            let mask = self.mask(&mask, &new.shape, path)?;
            return self.array(new, Some(mask), path);
        }
        if let Ok(dataset) = object.cast::<Dataset>() {
            return self.dataset(dataset.get(), None, path);
        }
        if let Some(text) = time(object)? {
            return Ok(self.node(Value::Time(text)));
        }
        if object.is_exact_instance_of::<PyDict>() || object.is_exact_instance_of::<PyList>() {
            return Ok(self.plain(object, path)?.expect("this is a dict or a list"));
        }
        match take(object, path)? {
            Taken::Array(new, mask) => {
                let mask = mask.map(|mask| self.mask(&mask, &new.shape, path)).transpose()?;
                self.array(new, mask, path)
            }
            Taken::Plain(value) => self.convert(&value, path),
            // Classes of others can mean more than what they are made of.
            Taken::Foreign => self.foreign(object, path),
            Taken::Unknown if self.is_foreign(object)? => self.foreign(object, path),
            Taken::Unknown => match self.plain(object, path)? {
                Some(id) => Ok(id),
                None => self.foreign(object, path),
            },
        }
    }

    /// What is in an object of a usual class of Python, or of one that stands on it. None if it is no such object.
    fn plain(&mut self, object: &Bound<'py, PyAny>, path: &str) -> PyResult<Option<Id>> {
        let value = if object.is_instance_of::<PyDict>() {
            let mut pairs = vec![];
            for item in object.call_method0("items")?.try_iter()? {
                let (key, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                let name = below(path, key.str()?.to_cow()?.as_ref());
                pairs.push((self.key(&key, &name)?, self.convert(&value, &name)?));
            }
            Value::Map(pairs)
        } else if object.is_instance_of::<PySet>() {
            // A set has another order each time, and a file should not.
            let mut keys = object.try_iter()?.map(|key| self.key(&key?, path)).collect::<PyResult<Vec<_>>>()?;
            keys.sort_by_cached_key(|key| format!("{:?}", self.tree.node(*key).value));
            let pairs = keys.into_iter().map(|key| (key, self.node(Value::Null))).collect();
            return Ok(Some(self.tree.add(Node { tag: Some(SET.into()), value: Value::Map(pairs) })));
        } else if object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>() {
            let mut items = vec![];
            for (i, item) in object.try_iter()?.enumerate() {
                items.push(self.convert(&item?, &below(path, &i.to_string()))?);
            }
            Value::List(items)
        } else if object.is_instance_of::<PyString>() {
            Value::Text(object.extract()?)
        } else if object.is_instance_of::<PyInt>() {
            return self.int(object).map(Some);
        } else if object.is_instance_of::<PyFloat>() {
            Value::Float(Float(object.extract()?))
        } else {
            return Ok(None);
        };
        Ok(Some(self.node(value)))
    }

    /// The key of a map, or something in a set, which is at `path`.
    fn key(&mut self, key: &Bound<'py, PyAny>, path: &str) -> PyResult<Id> {
        if key.is_instance_of::<PyString>() {
            let value = Value::Text(key.extract()?);
            return Ok(self.node(value));
        }
        let is_one = key.is_none()
            || key.is_instance_of::<PyInt>() && key.extract::<i64>().is_ok()
            || key.is_instance_of::<PyFloat>()
            || key.is_instance_of::<PyBytes>()
            || time(key)?.is_some();
        if !is_one {
            let what = "a str, a number of up to 64 bits, a day, bytes or None";
            let text = format!("{path:?}: a key, or a part of a set, is {what}, and not {}", key.repr()?);
            return Err(PyTypeError::new_err(text));
        }
        self.convert(key, path)
    }

    /// Whether this belongs to a class for which the library asdf has a converter. Nobody asks if nobody uses it.
    fn is_foreign(&mut self, object: &Bound<'py, PyAny>) -> PyResult<bool> {
        let class = object.get_type();
        let builtins = self.py.import("builtins")?;
        if class.getattr("__module__")?.eq("builtins")? && builtins.hasattr(class.name()?)? {
            return Ok(false);
        }
        let address = class.as_ptr() as usize;
        if let Some((is_known, _)) = self.classes.get(&address) {
            return Ok(*is_known);
        }
        let is_known = self.py.import("torchasdf._asdf")?.getattr("knows")?.call1((&class,))?.extract()?;
        self.classes.insert(address, (is_known, class.into_any()));
        Ok(is_known)
    }

    /// Something for the library asdf. All of them are written together, so that they can share what they have.
    fn foreign(&mut self, object: &Bound<'py, PyAny>, path: &str) -> PyResult<Id> {
        let id = self.node(Value::Null);
        self.foreign.push((id, object.clone(), path.into()));
        Ok(id)
    }

    /// The mask for an array with this path and shape.
    fn mask(&mut self, mask: &Bound<'py, PyAny>, shape: &[u64], path: &str) -> PyResult<Id> {
        let path = below(path, "mask");
        let found = match mask.cast::<Dataset>() {
            Ok(dataset) => Some(dataset.get().about.shape.clone()),
            Err(_) => match take(mask, &path)? {
                Taken::Array(new, _) => Some(new.shape),
                _ => None,
            },
        };
        // The standard allows others that fit, but the library asdf cannot read them.
        if found.is_some_and(|found| found != shape) {
            let text = format!("{path:?}: a mask is a number, or has the shape of its array. Expand it to {shape:?}");
            return Err(PyValueError::new_err(text));
        }
        self.convert(mask, &path)
    }

    /// The node of an array, whose block is in this file or in one of its own, or which is in the tree itself.
    fn array(&mut self, new: New, mask: Option<Id>, path: &str) -> PyResult<Id> {
        let New { mut content, of, mut shape, mut offset, mut strides } = new;
        let is_stream = self.stream.as_deref() == Some(path);
        // One number without a list around it is no array in the tree.
        let is_inline = self.inline.get(path).unwrap_or(false) && !is_stream && !shape.is_empty();
        let mut pairs = vec![];
        if let (true, Content::Block(open, number)) = (is_inline || is_stream, &content) {
            let from = Description {
                place: Place::Block(*number),
                of: of.clone(),
                shape: shape.clone(),
                offset,
                strides,
                mask: None,
                fields: vec![],
                outer: shape.len(),
            };
            content = Content::Memory(Arc::new(Made(away(self.py, || read_bytes(open, &from))?)));
            offset = 0;
            strides = dense(&shape, of.size() as u64).unwrap_or_default();
        }
        if let (true, Content::Memory(bytes)) = (is_inline, &content) {
            let data = lists(&mut self.tree, (**bytes).as_ref(), &of, &shape)?;
            pairs.push(("data", data));
        } else {
            let source = self.source(content, &of, is_stream, path)?;
            pairs.push(("source", source));
        }
        let (datatype, is_big) = datatype(&mut self.tree, &of);
        pairs.push(("datatype", datatype));
        if !is_inline {
            pairs.push(("byteorder", self.tree.add_text(if is_big { "big" } else { "little" })));
        }
        let is_dense = dense(&shape, of.size() as u64).as_ref() == Some(&strides);
        if is_stream {
            if shape.is_empty() {
                return Err(PyValueError::new_err("an array for a stream needs an axis for its rows"));
            }
            shape.remove(0);
        }
        let mut lens: Vec<Id> = shape.iter().map(|len| self.tree.add(Node::new(Value::Int(*len as i64)))).collect();
        if is_stream {
            lens.insert(0, self.tree.add_text("*"));
        }
        let shape = self.node(Value::List(lens));
        pairs.push(("shape", shape));
        if offset > 0 {
            let offset = self.node(Value::Int(offset as i64));
            pairs.push(("offset", offset));
        }
        if !is_dense {
            pairs.push(("strides", self.tree.add_ints(strides)));
        }
        pairs.extend(mask.map(|mask| ("mask", mask)));
        Ok(self.tree.add_map(Some(NDARRAY), pairs))
    }

    /// The number of a block, or the name of its file.
    fn source(&mut self, content: Content, of: &Type, is_stream: bool, path: &str) -> bolide_base::Result<Id> {
        let size = match of {
            Type::One { kind, .. } => kind.word(),
            Type::Record { size, .. } => *size,
        };
        if is_stream {
            self.open = Some(NewBlock { content, codec: None, level: None, size });
            return Ok(self.node(Value::Int(-1)));
        }
        let codec = self.packing.get(path).unwrap_or(None);
        let is_outside = self.external.get(path).unwrap_or(false);
        // Several arrays can be in the same block.
        let key = match &content {
            Content::Block(open, number) => Some((Arc::as_ptr(open) as usize, *number, codec, is_outside)),
            Content::Memory(_) => None,
        };
        if let Some(known) = key.and_then(|key| self.sources.get(&key)) {
            return Ok(*known);
        }
        let level = self.level.filter(|_| codec.is_some_and(|codec| codec != Codec::Plain));
        let block = NewBlock { content, codec, level, size };
        let id = if is_outside {
            let Some(stem) = &self.stem else {
                return Err(Error::Argument(
                    "external is for a file with a path, which can have others beside it".into(),
                ));
            };
            let name = format!("{stem}{:04}.asdf", self.outside.len());
            let id = self.tree.add_text(&quoted(&name));
            self.outside.push((name, block));
            id
        } else {
            self.blocks.push(block);
            self.node(Value::Int(self.blocks.len() as i64 - 1))
        };
        if let Some(key) = key {
            self.sources.insert(key, id);
        }
        Ok(id)
    }

    /// The file of a dataset, as it is now. All that comes from it has to be of the same version.
    fn pinned(&mut self, file: &Arc<Inner>) -> PyResult<Arc<Open>> {
        if let Some((_, open)) = self.files.iter().find(|(known, _)| Arc::ptr_eq(known, file)) {
            return Ok(open.clone());
        }
        let open = Arc::new(away(self.py, || file.file.open())?);
        if !Arc::ptr_eq(&open.layout, &file.layout) && !super::is_same(&open.layout, &file.layout) {
            let text = format!("{}: the file has changed since it was opened. Open it again", file.file.name());
            return Err(Error::File(text).into());
        }
        self.files.push((file.clone(), open.clone()));
        Ok(open)
    }

    fn dataset(&mut self, dataset: &Dataset, mask: Option<Id>, path: &str) -> PyResult<Id> {
        let about = &dataset.about;
        let mask = match (mask, about.mask) {
            (Some(mask), _) => Some(mask),
            (None, Some(_)) if about.shape.len() > about.outer => {
                // It can be one for whole records, and has fewer axes then.
                let all = Selection::of(self.py.Ellipsis().bind(self.py), &about.shape)?;
                let wish = Wish::new(Library::Nobody.into(), true, None)?;
                let parts = read_all(&dataset.file, self.py, &[(dataset, all)], &wish)?;
                let mask = parts.into_iter().flatten().find_map(|(_, mask)| mask);
                let mask = mask.ok_or_else(|| Error::Internal("the mask was not read".into()))?;
                let of = Type::one(Kind::Number(DType::Bool), false);
                let new = New::dense(Arc::new(Made(mask)), of, about.shape.clone())?;
                Some(self.array(new, None, &below(path, "mask"))?)
            }
            (None, Some(_)) => {
                let mask = dataset.mask(self.py)?;
                Some(self.convert(&mask, &below(path, "mask"))?)
            }
            _ => None,
        };
        self.described(&dataset.file, about, mask, path)
    }

    /// An array of another file.
    fn described(&mut self, file: &Arc<Inner>, about: &Description, mask: Option<Id>, path: &str) -> PyResult<Id> {
        let open = self.pinned(file)?;
        let content = match &about.place {
            Place::Block(_) if !about.of.is_usual() => {
                let (bytes, of) = away(self.py, || read_usual(&open, about))?;
                let new = New::dense(Arc::new(Made(bytes)), of, about.shape.clone())?;
                return self.array(new, mask, path);
            }
            Place::Block(number) => Content::Block(open, *number),
            Place::Outside(name) => {
                let other = away(self.py, || {
                    let other = open.outside.open(name)?;
                    match other.layout.first() {
                        Some(block) => about.check(block.size)?,
                        None => return Err(Error::File(format!("{name} should have a block, and has none"))),
                    }
                    Ok(other)
                })?;
                Content::Block(other, 0)
            }
            Place::Inline(inline) => {
                let is_block = !self.inline.get(path).unwrap_or(true)
                    || about.shape.is_empty()
                    || self.external.get(path).unwrap_or(false)
                    || self.packing.named(path).flatten().is_some()
                    || self.stream.as_deref() == Some(path);
                if about.fields.is_empty() && !is_block {
                    // It is in the tree, and stays there with everything that the file says about it.
                    return self.inline(file, inline.data, about, mask);
                }
                let bytes = away(self.py, || read_bytes(&open, about))?;
                let new = New::dense(Arc::new(Made(bytes)), about.of.clone(), about.shape.clone())?;
                return self.array(new, mask, path);
            }
        };
        let (shape, strides) = (about.shape.clone(), about.strides.clone());
        let new = New { content, of: about.of.clone(), shape, offset: about.offset, strides };
        self.array(new, mask, path)
    }

    fn inline(&mut self, file: &Arc<Inner>, data: Id, about: &Description, mask: Option<Id>) -> PyResult<Id> {
        let tree = &file.layout.tree;
        let data = match &tree.node(data).value {
            // An array that is only a list, without a map around it.
            Value::List(items) if is_array(tree, data) => {
                let items = items.iter().map(|item| self.copy(file, *item, "")).collect::<PyResult<_>>()?;
                self.node(Value::List(items))
            }
            _ => self.copy(file, data, "")?,
        };
        let (datatype, _) = datatype(&mut self.tree, &about.of);
        let shape = self.tree.add_ints(about.shape.iter().map(|len| *len as i64));
        let mut pairs = vec![("data", data), ("datatype", datatype), ("shape", shape)];
        pairs.extend(mask.map(|mask| ("mask", mask)));
        Ok(self.tree.add_map(Some(NDARRAY), pairs))
    }

    /// A node of another file, with everything below it.
    fn copy(&mut self, file: &Arc<Inner>, id: Id, path: &str) -> PyResult<Id> {
        let key = (Arc::as_ptr(file) as usize, id);
        if let Some(known) = self.copied.get(&key) {
            return Ok(*known);
        }
        // It is there before what is in it, because that can lead back to it.
        let made = self.node(Value::Null);
        self.copied.insert(key, made);
        let tree = &file.layout.tree;
        let node = tree.node(id);
        // The elements of an array in the tree have no path, and are no arrays either.
        let new = if is_array(tree, id) {
            let about = Description::of(&file.layout, id)?;
            let mask = about.mask.map(|mask| self.copy(file, mask, &below(path, "mask"))).transpose()?;
            let id = self.described(file, &about, mask, path)?;
            self.tree.node(id).clone()
        } else {
            let value = match &node.value {
                Value::List(items) => {
                    let items = items.iter().enumerate();
                    let items = items.map(|(i, item)| self.copy(file, *item, &below(path, &i.to_string())));
                    Value::List(items.collect::<PyResult<_>>()?)
                }
                Value::Map(pairs) => {
                    let mut made = vec![];
                    for (key, value) in pairs {
                        let value = self.copy(file, *value, &below(path, &tree.name(*key)))?;
                        made.push((self.copy(file, *key, "")?, value));
                    }
                    Value::Map(made)
                }
                value => value.clone(),
            };
            Node { tag: node.tag.clone(), value }
        };
        self.tree.set(made, new);
        Ok(made)
    }

    /// Let the library asdf write what only it knows, and take it from there. The answer has the extensions that it
    /// has used.
    fn take_foreign(&mut self) -> PyResult<Vec<Id>> {
        let foreign = std::mem::take(&mut self.foreign);
        if foreign.is_empty() {
            return Ok(vec![]);
        }
        let objects: Vec<_> = foreign.iter().map(|(_, object, _)| object).collect();
        let data = self.py.import("torchasdf._asdf")?.getattr("dump")?.call1((objects, self.tree.is_old()))?;
        let file = File::new(&data, Library::Nobody.into())?.0;
        let tree = &file.layout.tree;
        let lost = || Error::Internal("the library asdf has written something else".into());
        let objects = tree.find("objects").and_then(|id| tree.list(id)).ok_or_else(lost)?;
        for ((id, _, path), object) in foreign.iter().zip(objects) {
            let made = self.copy(&file, *object, path)?;
            // The place was there before anybody knew what comes there. A shared one is there twice then.
            self.tree.set(*id, self.tree.node(made).clone());
        }
        let extensions = tree.find("history/extensions").and_then(|id| tree.list(id)).unwrap_or_default();
        extensions.iter().map(|id| self.copy(&file, *id, "")).collect()
    }

    /// The root of the file: what somebody has given, who has written it, and the extensions that are needed.
    fn finish(&mut self, root: Id, extensions: Vec<Id>) {
        let tree = &mut self.tree;
        let software = vec![
            ("name", tree.add_text("torchasdf")),
            ("version", tree.add_text(env!("CARGO_PKG_VERSION"))),
            ("homepage", tree.add_text("https://github.com/astroai/torchasdf")),
            ("author", tree.add_text("The astroai developers")),
        ];
        let software = tree.add_map(Some("tag:stsci.edu:asdf/core/software-1.0.0"), software);
        let mut pairs = vec![(tree.add_text("asdf_library"), software)];
        let is = |tree: &Tree, key: Id, name: &str| tree.text(key) == Some(name);
        pairs.extend(tree.pairs(root).iter().filter(|(key, _)| !is(tree, *key, "asdf_library")));
        if !extensions.is_empty() {
            let place = pairs.iter().position(|(key, _)| is(tree, *key, "history"));
            let mut history = place.map(|i| tree.pairs(pairs[i].1).to_vec()).unwrap_or_default();
            let known = history.iter().position(|(key, _)| is(tree, *key, "extensions"));
            let mut all = known.and_then(|i| tree.list(history[i].1)).map(<[Id]>::to_vec).unwrap_or_default();
            let name = |tree: &Tree, id: Id| {
                ["extension_uri", "extension_class"]
                    .map(|key| tree.get(id, key).and_then(|id| tree.text(id)).map(str::to_owned))
            };
            for new in extensions {
                if all.iter().all(|id| name(tree, *id) != name(tree, new)) {
                    all.push(new);
                }
            }
            let all = tree.add(Node::new(Value::List(all)));
            match known {
                Some(i) => history[i].1 = all,
                None => history.push((tree.add_text("extensions"), all)),
            }
            let history = tree.add(Node::new(Value::Map(history)));
            match place {
                Some(i) => pairs[i].1 = history,
                None => pairs.push((tree.add_text("history"), history)),
            }
        }
        let tag = Some("tag:stsci.edu:asdf/core/asdf-1.1.0".into());
        let root = tree.add(Node { tag, value: Value::Map(pairs) });
        tree.set_root(root);
        if tree.is_old() {
            tree.rename(NDARRAY, "tag:stsci.edu:asdf/core/ndarray-1.0.0");
            tree.rename(INTEGER, "tag:stsci.edu:asdf/core/integer-1.0.0");
        }
    }
}

/// What an object of another library is.
enum Taken<'py> {
    /// And its mask.
    Array(New, Option<Bound<'py, PyAny>>),
    /// The same as an object of Python.
    Plain(Bound<'py, PyAny>),
    /// Something that is more than its numbers.
    Foreign,
    Unknown,
}

fn take<'py>(object: &Bound<'py, PyAny>, path: &str) -> PyResult<Taken<'py>> {
    let py = object.py();
    if object.is_instance_of::<PyByteArray>() {
        let text = format!("{path:?}: numpy.frombuffer(data, 'u1') makes an array of a bytearray, bytes(data) a value");
        return Err(PyTypeError::new_err(text));
    }
    let mut memory = object.clone();
    let mut mask = None;
    let taken = py.import("torchasdf._take")?.getattr("take")?.call1((object,))?;
    if taken.is(py.NotImplemented()) {
        return Ok(Taken::Foreign);
    }
    if let Ok(parts) = taken.cast::<PyTuple>() {
        type About<'py> = Option<(Bound<'py, PyAny>, bool, Vec<u64>)>;
        let (bytes, about, own): (Bound<'_, PyAny>, About, Option<Bound<'_, PyAny>>) = parts.extract()?;
        if let Some((of, is_big, shape)) = about {
            return Ok(Taken::Array(New::dense(shared(View::of(&bytes)?)?, type_of(&of, is_big)?, shape)?, own));
        }
        (memory, mask) = (bytes, own);
    } else if !taken.is_none() {
        return Ok(Taken::Plain(taken));
    }
    let view = match View::fetch(&memory) {
        Ok(view) => view,
        Err(error) if error.is_instance_of::<PyTypeError>(py) && mask.is_none() => return Ok(Taken::Unknown),
        Err(error) => return Err(error),
    };
    if view.dtype() == DType::BFloat16 {
        let text = format!("{path:?}: ASDF has no type for bfloat16. float32 has all of its numbers");
        return Err(PyTypeError::new_err(text));
    }
    let of = Type::one(Kind::Number(view.dtype()), view.is_swapped() != cfg!(target_endian = "big"));
    let shape = view.shape().iter().map(|len| *len as u64).collect();
    Ok(Taken::Array(New::dense(shared(view)?, of, shape)?, mask))
}

/// The type that `_take.py` describes.
fn type_of(about: &Bound<'_, PyAny>, is_big: bool) -> PyResult<Type> {
    let unknown = |name: &str| PyTypeError::new_err(format!("ASDF has no type for {name}"));
    if let Ok(name) = about.extract::<String>() {
        let kind = Kind::Number(DType::named(&name).ok_or_else(|| unknown(&name))?);
        return Ok(Type::one(kind, is_big));
    }
    if let Ok((name, len)) = about.extract::<(String, usize)>() {
        return Ok(Type::one(if name == "ascii" { Kind::Ascii(len) } else { Kind::Ucs4(len) }, is_big));
    }
    let (mut fields, mut size) = (vec![], 0);
    for field in about.try_iter()? {
        let (name, of, is_big, shape): (String, Bound<'_, PyAny>, bool, Vec<u64>) = field?.extract()?;
        let of = type_of(&of, is_big)?;
        let len = shape.iter().product::<u64>() as usize * of.size();
        fields.push(Field { name, of, shape, at: size });
        size += len;
    }
    Ok(Type::Record { fields, size })
}

/// A day or a moment as YAML has it.
fn time(object: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
    let module = object.py().import("datetime")?;
    let class = object.get_type();
    let text: String = if class.is(&module.getattr("datetime")?) {
        object.call_method1("isoformat", (" ",))?.extract()?
    } else if class.is(&module.getattr("date")?) {
        object.call_method0("isoformat")?.extract()?
    } else {
        return Ok(None);
    };
    if !is_time(&text) {
        return Err(PyValueError::new_err(format!("YAML has no way to write {text}")));
    }
    Ok(Some(text))
}

/// The bytes that an object shares, or a copy if there are gaps between them.
fn shared(view: View) -> bolide_base::Result<Shared> {
    if view.is_contiguous() {
        return Ok(Arc::new(Seen(view)));
    }
    let count: usize = view.shape().iter().product();
    let mut array = Array::new(DType::UInt8, &[count * view.dtype().size()])?;
    view.copy_to(array.bytes_mut());
    Ok(Arc::new(Made(array)))
}

/// A name as it is in an address.
fn quoted(name: &str) -> String {
    let is_usual = |byte: u8| byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte);
    let letters = name.bytes().map(|b| if is_usual(b) { char::from(b).to_string() } else { format!("%{b:02X}") });
    letters.collect()
}

/// The node for a type, and whether its bytes have the highest one first.
fn datatype(tree: &mut Tree, of: &Type) -> (Id, bool) {
    match of {
        Type::One { kind, is_big, .. } => {
            let id = match kind {
                Kind::Number(DType::Bool) => tree.add_text("bool8"),
                Kind::Number(dtype) => tree.add_text(dtype.name()),
                Kind::Ascii(len) | Kind::Ucs4(len) => {
                    let name = tree.add_text(if matches!(kind, Kind::Ascii(_)) { "ascii" } else { "ucs4" });
                    let len = tree.add(Node::new(Value::Int(*len as i64)));
                    tree.add(Node::new(Value::List(vec![name, len])))
                }
            };
            (id, *is_big)
        }
        Type::Record { fields, .. } => {
            let mut items = vec![];
            for field in fields {
                let (of, is_big) = datatype(tree, &field.of);
                let name = tree.add_text(&field.name);
                let order = tree.add_text(if is_big { "big" } else { "little" });
                let mut pairs = vec![("name", name), ("datatype", of), ("byteorder", order)];
                if !field.shape.is_empty() {
                    pairs.push(("shape", tree.add_ints(field.shape.iter().map(|len| *len as i64))));
                }
                items.push(tree.add_map(None, pairs));
            }
            (tree.add(Node::new(Value::List(items))), cfg!(target_endian = "big"))
        }
    }
}

/// Elements as lists in the tree.
fn lists(tree: &mut Tree, bytes: &[u8], of: &Type, shape: &[u64]) -> bolide_base::Result<Id> {
    let Some((&len, rest)) = shape.split_first() else { return element(tree, bytes, of) };
    let mut items = vec![];
    if len > 0 {
        for i in 0..len as usize {
            let size = bytes.len() / len as usize;
            items.push(lists(tree, &bytes[i * size..][..size], of, rest)?);
        }
    }
    Ok(tree.add(Node::new(Value::List(items))))
}

fn element(tree: &mut Tree, bytes: &[u8], of: &Type) -> bolide_base::Result<Id> {
    let (kind, is_big) = match of {
        Type::One { kind, is_big, .. } => (*kind, *is_big),
        Type::Record { fields, .. } => {
            let mut items = vec![];
            for field in fields {
                let count: u64 = field.shape.iter().product();
                let bytes = &bytes[field.at..][..count as usize * field.of.size()];
                items.push(lists(tree, bytes, &field.of, &field.shape)?);
            }
            return Ok(tree.add(Node::new(Value::List(items))));
        }
    };
    let mut bytes = bytes.to_vec();
    if is_big != cfg!(target_endian = "big") {
        bytes.chunks_mut(kind.word()).for_each(<[u8]>::reverse);
    }
    let node = match kind {
        Kind::Number(dtype) => crate::inline::value(dtype, &bytes)?,
        _ => Node::new(Value::Text(plain::text(&bytes, kind)?)),
    };
    Ok(tree.add(node))
}

/// The object that the library asdf makes of a part of a file.
pub fn object<'py>(py: Python<'py>, file: &Arc<Inner>, id: Id, path: &str) -> PyResult<Bound<'py, PyAny>> {
    // The library asdf unpacks only what its own extensions know.
    let mut builder = Builder { packing: Rules::all(Some(Some(Codec::Plain))), ..Builder::new(py) };
    let mut pairs = vec![("object", builder.copy(file, id, path)?)];
    if let Some(history) = file.layout.tree.find("history") {
        pairs.push(("history", builder.copy(file, history, "history")?));
    }
    let root = builder.tree.add_map(Some(ROOT), pairs);
    builder.finish(root, vec![]);
    let Builder { tree, blocks, files, .. } = builder;
    let document = Document { tree, blocks, is_open: false, has_checksums: false };
    let data = in_memory(py, &document, || check(&files))?;
    py.import("torchasdf._asdf")?.getattr("load")?.call1((data,))
}

/// All bytes of a file, as something that Python can write.
fn in_memory<'py>(
    py: Python<'py>,
    document: &Document,
    check: impl Fn() -> bolide_base::Result<()> + Send + Sync,
) -> PyResult<Bound<'py, PyAny>> {
    let array = away(py, || {
        let sink = Sink::Memory(Lock::default());
        document.write(&sink)?;
        let Sink::Memory(memory) = sink else { unreachable!("it was one") };
        let bytes = std::mem::take(&mut *memory.lock());
        check()?;
        let len = bytes.len();
        Array::shared(Arc::new(bytes), 0, DType::UInt8, &[len])
    })?;
    py.import("builtins")?.getattr("memoryview")?.call1((array.into_python(py, Library::Nobody)?,))
}

/// Whether all files are still what they were when they gave something.
fn check(files: &[(Arc<Inner>, Arc<Open>)]) -> bolide_base::Result<()> {
    files.iter().try_for_each(|(_, open)| open.outside.check_all())
}

/// Write a new file. `target` is a path, an address such as "s3://…", or a file that is open for writing.
///
/// `tree` is a dict of whatever ASDF has: numbers, texts, lists and dicts, tensors and arrays, `Dataset`s of other
/// files, whose blocks are copied as they are, and all objects that the library asdf knows, if it is installed.
/// `file.tree` of another file is one, also with changes.
///
/// `compression` is "lz4", "zlib", "bzp2", "lz4f", "zstd", "blsc", None, or "input", which leaves the blocks of other
/// files as they are, and packs nothing else. It can also be a dict of them by paths in the tree. `inline` and
/// `external` are True or a list of paths, and put arrays into the tree, or into files of their own. The array at the
/// path `stream` can get more rows later, with `append`.
#[pyfunction]
#[pyo3(signature = (target, tree, *, compression=Packing::All(Some("input".into())), level=None,
    inline=None, external=Where::All(false), stream=None, overwrite=false, checksums=true),
    text_signature = "(target, tree, *, compression='input', level=None, inline=None, external=False, stream=None, overwrite=False, checksums=True)")]
#[expect(clippy::too_many_arguments)]
pub fn write<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    tree: &Bound<'py, PyAny>,
    compression: Packing,
    level: Option<i32>,
    inline: Option<Where>,
    external: Where,
    stream: Option<String>,
    overwrite: bool,
    checksums: bool,
) -> PyResult<()> {
    if !tree.is_instance_of::<PyDict>() {
        return Err(PyTypeError::new_err("the tree of a file is a dict"));
    }
    let path =
        match target.hasattr("write")? {
            true => None,
            false => Some(target.extract::<PathBuf>().map_err(|_| {
                PyTypeError::new_err("write takes a path, an address, or a file that is open for writing")
            })?),
        };
    let stem = path.as_ref().and_then(|path| path.file_stem()).map(|stem| stem.to_string_lossy().into_owned());
    let mut builder = Builder {
        stem,
        packing: compression.rules()?,
        level,
        inline: inline.map_or_else(|| Rules::all(None), Where::rules),
        external: external.rules(),
        stream,
        ..Builder::new(py)
    };
    let root = builder.convert(tree, "")?;
    let extensions = builder.take_foreign()?;
    builder.finish(root, extensions);
    builder.packing.check()?;
    builder.inline.check()?;
    builder.external.check()?;
    if let (Some(path), None) = (&builder.stream, &builder.open) {
        return Err(PyValueError::new_err(format!("there is no array at {path:?}")));
    }
    let Builder { tree, mut blocks, outside, open, files, .. } = builder;
    let is_open = open.is_some();
    blocks.extend(open);
    // The other files come first, so that nobody finds one that leads nowhere.
    let mut documents = vec![];
    for (name, block) in outside {
        let mut tree = Tree::default();
        let root = tree.add_map(Some(ROOT), vec![]);
        tree.set_root(root);
        let blocks = vec![block];
        documents.push((Some(name), Document { tree, blocks, is_open: false, has_checksums: checksums }));
    }
    documents.push((None, Document { tree, blocks, is_open, has_checksums: checksums }));

    let is_far = path.as_ref().is_none_or(|path| path.to_str().is_some_and(|path| path.contains("://")));
    if let (Some(path), false) = (&path, is_far) {
        let mut drafts = vec![];
        for (name, _) in &documents {
            let path = name.as_ref().map_or(path.clone(), |name| path.with_file_name(name));
            let (draft, file) = Draft::new(&path, overwrite, ".tmp").map_err(|error| os_error(&path, error))?;
            drafts.push((path, draft, file));
        }
        away(py, || {
            for ((path, _, file), (_, document)) in drafts.iter().zip(&documents) {
                let done = document.write(&Sink::File(file));
                done.map_err(|error| if let Error::Argument(_) = error { error } else { error.at(path.display()) })?;
            }
            check(&files)
        })?;
        // One of the new files can take the place of one that is still open, which Windows does not like.
        drop((documents, files));
        for (path, draft, file) in drafts {
            py.detach(|| draft.publish(file, false)).map_err(|error| os_error(&path, error))?;
        }
        return Ok(());
    }
    let parts = documents.iter().map(|(name, document)| Ok((name, in_memory(py, document, || check(&files))?)));
    let parts = parts.collect::<PyResult<Vec<_>>>()?;
    py.import("torchasdf._put")?.getattr("put")?.call1((target, parts, overwrite))?;
    Ok(())
}

/// Add rows to the array of a file that was written with `stream`, and return how many it has now. `path` is where the
/// array is in the tree, if there can be several.
#[pyfunction]
#[pyo3(signature = (target, rows, path=None))]
pub fn append(py: Python<'_>, target: PathBuf, rows: &Bound<'_, PyAny>, path: Option<&str>) -> PyResult<u64> {
    let Taken::Array(New { content: Content::Memory(bytes), of, shape, .. }, None) = take(rows, "rows")? else {
        return Err(PyTypeError::new_err("the rows are an array without a mask"));
    };
    away(py, || {
        append_rows(&target, path, |there| {
            if shape.len() != there.shape.len() || shape[1..] != there.shape[1..] {
                let text = format!("rows of the shape {shape:?} do not fit an array of the shape {:?}", there.shape);
                return Err(Error::Argument(text));
            }
            let bytes = (*bytes).as_ref().to_vec();
            match (&of, &there.of) {
                (one, other) if one == other => Ok(bytes),
                (Type::One { kind, .. }, Type::One { kind: other, .. }) if kind == other => {
                    let mut bytes = bytes;
                    bytes.chunks_mut(kind.word()).for_each(<[u8]>::reverse);
                    Ok(bytes)
                }
                _ => Err(Error::Argument("the rows have another type than the array in the file".into())),
            }
        })
    })
}
