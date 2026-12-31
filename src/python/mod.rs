//! The classes for Python.

mod give;
mod plain;
mod write;

use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::python::index::Selection;
use bolide_base::python::{Goal, Library};
use bolide_base::{Error, recent};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyPermissionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

use crate::array::{Description, Kind, Place, Type};
use crate::blocks::Layout;
use crate::file::{File as Source, Finder, Found};
use crate::read::check;
use give::{Giver, Wish, describe, read_all};

struct Inner {
    file: Source,
    /// What the file was when somebody opened it. Whoever asks for an array looks whether it still is.
    layout: Arc<Layout>,
    /// What was given to `open`, for another process.
    source: Py<PyAny>,
    goal: Goal,
}

/// An ASDF file. `file["roman/data"]` is an array, of which nothing is read yet, or whatever else is there.
#[pyclass(frozen, module = "torchasdf")]
struct File(Arc<Inner>);

/// An array in a file. An index such as `array[100:200, 50]` reads that part of it.
#[pyclass(frozen, module = "torchasdf")]
struct Dataset {
    file: Arc<Inner>,
    /// They lead to it from the root.
    names: Vec<String>,
    about: Description,
}

impl Dataset {
    fn new(file: &Arc<Inner>, names: Vec<String>, fields: &[String]) -> bolide_base::Result<Dataset> {
        let about = describe(&file.layout, &names, fields)?;
        Ok(Dataset { file: file.clone(), names, about })
    }

    fn get<'py>(&self, py: Python<'py>, selection: Selection, wish: &Wish) -> PyResult<Bound<'py, PyAny>> {
        let parts = read_all(&self.file, py, &[(self, selection)], wish)?;
        let mut giver = Giver::new(py, wish, parts.into_iter().flatten());
        let made = giver.give(&self.about.of)?;
        giver.finish()?;
        Ok(made)
    }
}

/// `dtype` of a type: a name, or a dict of the fields.
fn name_of<'py>(py: Python<'py>, of: &Type) -> PyResult<Bound<'py, PyAny>> {
    Ok(match of {
        Type::One { kind: Kind::Number(dtype), .. } => PyString::new(py, dtype.name()).into_any(),
        Type::One { .. } => PyString::new(py, "str").into_any(),
        Type::Record { fields, .. } => {
            let dict = PyDict::new(py);
            for field in fields {
                dict.set_item(&field.name, name_of(py, &field.of)?)?;
            }
            dict.into_any()
        }
    })
}

#[pymethods]
impl Dataset {
    /// Where it is in the file, such as "roman/data".
    #[getter]
    fn path(&self) -> String {
        self.names.join("/")
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.about.shape)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.about.shape.len()
    }

    /// The name of the type, such as "float32", "str" for texts, or a dict with the types of the fields of records.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        name_of(py, &self.about.of)
    }

    /// How its bytes are packed: "lz4", "zlib", "bzp2", "lz4f", "zstd", "blsc" or None.
    #[getter]
    fn compression(&self, py: Python<'_>) -> PyResult<Option<&'static str>> {
        match &self.about.place {
            Place::Block(number) => Ok(self.file.layout.blocks[*number].codec()?.name()),
            Place::Outside(name) => away(py, || {
                self.file.file.with(|open| match open.outside.open(name)?.layout.first() {
                    Some(block) => Ok(block.codec()?.name()),
                    None => Ok(None),
                })
            }),
            Place::Inline(_) => Ok(None),
        }
    }

    /// What says which elements have no value: a number that stands for that, an array which is true there, or None.
    /// `read` with `masked` or `fill` does something with it.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let Some(id) = self.about.mask else { return Ok(py.None().into_bound(py)) };
        let names: Vec<_> = self.names.iter().cloned().chain(["mask".into()]).collect();
        // The mask of records can have the same fields.
        if crate::array::is_array(&self.file.layout.tree, id)
            && let Ok(mask) = Dataset::new(&self.file, names.clone(), &self.about.fields)
        {
            return Ok(Bound::new(py, mask)?.into_any());
        }
        plain::object(py, &self.file, id, names)
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.about.shape.first().ok_or_else(|| PyTypeError::new_err("an array without axes has no length"));
        first.map(|len| *len as usize)
    }

    /// Read a part. A name gives a field of the records instead, of which nothing is read yet.
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        if let Ok(name) = key.extract::<String>() {
            let about = self.about.field(&name)?;
            return Ok(
                Bound::new(py, Dataset { file: self.file.clone(), names: self.names.clone(), about })?.into_any()
            );
        }
        self.get(py, Selection::of(key, &self.about.shape)?, &self.file.goal.clone().into())
    }

    /// Read a part for another library, or to another device, than the file has. Without an index it is everything.
    ///
    /// If it is `masked`, the answer has the numbers and a mask, which is true where the file says that there is no
    /// value. `fill` is a number to have in all of these places.
    #[pyo3(signature = (index=None, *, library=None, device=None, masked=false, fill=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        masked: bool,
        fill: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let selection = Selection::of(&index, &self.about.shape)?;
        self.get(py, selection, &Wish::new(self.file.goal.or(library, device)?, masked, fill)?)
    }

    /// Many boxes of the same size, for example random crops of an image, as one tensor with a new first axis.
    ///
    /// `starts` has a row for each box, with its first index on the first axes of the array. `size` is how long the box
    /// is on the last of these axes. The others are gone in the result. Of axes behind them, all is read. The rest is
    /// as in `read`.
    #[pyo3(signature = (starts, size, *, library=None, device=None, masked=false, fill=None))]
    fn crops<'py>(
        &self,
        starts: &Bound<'py, PyAny>,
        size: Vec<usize>,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        masked: bool,
        fill: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let selection = Selection::crops(starts, &size, &self.about.shape)?;
        self.get(starts.py(), selection, &Wish::new(self.file.goal.or(library, device)?, masked, fill)?)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let me = slf.get();
        let name = me.about.fields.iter().fold(format!("{:?}", me.path()), |all, field| format!("{all}[{field:?}]"));
        let (shape, dtype) = (me.shape(slf.py())?.repr()?, me.dtype(slf.py())?);
        Ok(format!("<torchasdf.Dataset {name}: shape {shape}, dtype {dtype}>"))
    }

    /// For another process, which opens the file again.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let find = py.import("torchasdf._native")?.getattr("_dataset")?;
        let arguments = (File(self.file.clone()), &self.names, &self.about.fields);
        (find, arguments.into_pyobject(py)?).into_pyobject(py)
    }
}

/// The array of a file that has come from another process.
#[pyfunction]
fn _dataset(file: &File, names: Vec<String>, fields: Vec<String>) -> PyResult<Dataset> {
    Ok(Dataset::new(&file.0, names, &fields)?)
}

impl File {
    fn new(source: &Bound<'_, PyAny>, goal: Goal) -> PyResult<File> {
        let given = Given::of(source)?;
        let (file, Kept(layout)) = away(source.py(), || {
            let file = match given {
                Given::Path(path) => Source::at(path),
                Given::Bytes(bytes) => Source::of(Bytes(bytes), "bytes")?,
                Given::Store(store, name) => Source::from_store(store, &name)?,
            };
            let layout = file.with(|open| Ok(Kept(open.layout.clone())))?;
            Ok((file, layout))
        })?;
        let file = file.with_finder(Arc::new(Beside(source.clone().unbind())));
        Ok(File(Arc::new(Inner { file, layout, source: source.clone().unbind(), goal })))
    }

    fn find(&self, path: &str) -> PyResult<usize> {
        self.0.layout.tree.find(path).ok_or_else(|| PyKeyError::new_err(path.to_owned()))
    }

    fn datasets(&self, paths: &[String]) -> PyResult<Vec<Dataset>> {
        let missing = |path: &str| Error::Argument(format!("there is no {path:?} in the file"));
        let names = |path| self.0.layout.tree.names(path).ok_or_else(|| missing(path));
        Ok(paths.iter().map(|path| Dataset::new(&self.0, names(path)?, &[])).collect::<Result<_, _>>()?)
    }

    /// The same part of several arrays, by their paths.
    fn read_parts<'py>(
        &self,
        py: Python<'py>,
        datasets: &[Dataset],
        parts: Vec<Selection>,
        wish: &Wish,
    ) -> PyResult<Bound<'py, PyDict>> {
        let wanted: Vec<_> = datasets.iter().zip(parts).collect();
        let dict = PyDict::new(py);
        let parts = read_all(&self.0, py, &wanted, wish)?;
        let mut giver = Giver::new(py, wish, parts.into_iter().flatten());
        for dataset in datasets {
            dict.set_item(dataset.path(), giver.give(&dataset.about.of)?)?;
        }
        giver.finish()?;
        Ok(dict)
    }
}

#[pymethods]
impl File {
    /// Everything that the file says, as dicts and lists. Arrays are not read, but each is a `Dataset`.
    #[getter]
    fn tree<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        plain::object(py, &self.0, self.0.layout.tree.root(), vec![])
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let tree = &self.0.layout.tree;
        let keys = tree.pairs(tree.root()).iter().map(|(key, _)| tree.name(*key));
        PyList::new(py, keys.collect::<Vec<_>>())
    }

    /// What is at a path such as "roman/data" or "history/extensions/0/software".
    fn __getitem__<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
        let id = self.find(path)?;
        let names = self.0.layout.tree.names(path).unwrap_or_default();
        if crate::array::is_array(&self.0.layout.tree, id) {
            return Ok(Bound::new(py, Dataset::new(&self.0, names, &[])?)?.into_any());
        }
        plain::object(py, &self.0, id, names)
    }

    fn __contains__(&self, path: &str) -> bool {
        self.0.layout.tree.find(path).is_some()
    }

    /// What the file calls the kind of something, such as "tag:stsci.edu:asdf/core/ndarray-1.1.0", or None.
    fn tag(&self, path: &str) -> PyResult<Option<&str>> {
        Ok(self.0.layout.tree.node(self.find(path)?).tag.as_deref())
    }

    /// All arrays by their paths.
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::arrays(py, &self.0)
    }

    /// What a reference `{"$ref": "other.asdf#/a/path"}` stands for, which can be in another file.
    fn follow<'py>(slf: &Bound<'py, Self>, path: &str) -> PyResult<Bound<'py, PyAny>> {
        let (py, me) = (slf.py(), slf.get());
        let tree = &me.0.layout.tree;
        let id = me.find(path)?;
        let Some(name) = tree.get(id, "$ref").and_then(|id| tree.text(id)) else {
            return Err(PyValueError::new_err(format!("{path:?} is no reference to something else")));
        };
        let (other, pointer) = name.split_once('#').unwrap_or((name, ""));
        let file = if other.is_empty() {
            slf.clone()
        } else {
            let source = match me.0.file.path_beside(other) {
                Some(path) => path?.into_pyobject(py)?.into_any(),
                None => beside(me.0.source.bind(py), other)?,
            };
            Bound::new(py, File::new(&source, me.0.goal.clone())?)?
        };
        // In such a path, `~1` is a slash in a name.
        let unquote = py.import("urllib.parse")?.getattr("unquote")?;
        let pointer: String = unquote.call1((pointer.trim_start_matches('/'),))?.extract()?;
        file.get().__getitem__(py, &pointer.replace("~1", "/").replace("~0", "~"))
    }

    /// What the library asdf makes of something in the file, such as a `Time`, a `Quantity` or a `WCS` of Astropy. It
    /// has to be installed, with the extension for that object.
    fn object<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
        write::object(py, &self.0, self.find(path)?, path)
    }

    /// Read the same part of several arrays at once, such as an image with its errors: a dict with a tensor for each
    /// path. The rest is as in `Dataset.read`.
    #[pyo3(signature = (paths, index=None, *, library=None, device=None, masked=false, fill=None))]
    #[expect(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        paths: Vec<String>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        masked: bool,
        fill: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let datasets = self.datasets(&paths)?;
        let parts = datasets.iter().map(|dataset| Selection::of(&index, &dataset.about.shape));
        let parts = parts.collect::<PyResult<_>>()?;
        self.read_parts(py, &datasets, parts, &Wish::new(self.0.goal.or(library, device)?, masked, fill)?)
    }

    /// The same boxes of several arrays, as `Dataset.crops` has them.
    #[pyo3(signature = (paths, starts, size, *, library=None, device=None, masked=false, fill=None))]
    #[expect(clippy::too_many_arguments)]
    fn crops<'py>(
        &self,
        paths: Vec<String>,
        starts: &Bound<'py, PyAny>,
        size: Vec<usize>,
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        masked: bool,
        fill: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let datasets = self.datasets(&paths)?;
        let parts = datasets.iter().map(|dataset| Selection::crops(starts, &size, &dataset.about.shape));
        let parts = parts.collect::<PyResult<_>>()?;
        self.read_parts(starts.py(), &datasets, parts, &Wish::new(self.0.goal.or(library, device)?, masked, fill)?)
    }

    /// Compare all blocks with their checksums. The answer has the numbers of those that are not as they were written.
    fn check(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        away(py, || self.0.file.with(check))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let source = self.0.source.bind(py);
        // The bytes of a whole file are no name.
        match source.cast::<PyBytes>() {
            Ok(bytes) => Ok(format!("<torchasdf.File {} bytes>", bytes.as_bytes().len())),
            Err(_) => Ok(format!("<torchasdf.File {}>", source.repr()?)),
        }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let open = py.import("torchasdf._native")?.getattr("open")?;
        let (library, device) = self.0.goal.names(py)?;
        (open, (&self.0.source, library, device).into_pyobject(py)?).into_pyobject(py)
    }
}

/// Open a path, an address such as "https://…" or "s3://…", a file that is open in Python, or bytes. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch and
/// JAX can have them on another `device`, such as "cuda:1", which for JAX can also be one of `jax.devices()` or a
/// sharding.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None))]
fn open(source: &Bound<'_, PyAny>, library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<File> {
    File::new(source, Goal::new(library, device)?)
}

/// Finds the files that another one names, by what somebody has given for that one.
struct Beside(Py<PyAny>);

impl Finder for Beside {
    fn find(&self, name: &str) -> bolide_base::Result<Found> {
        let found = Python::attach(|py| match Given::of(&beside(self.0.bind(py), name)?)? {
            Given::Path(path) => Ok(Found::Path(path)),
            Given::Store(store, name) => Ok(Found::Store(store, name)),
            Given::Bytes(_) => Err(PyTypeError::new_err("bytes have no name")),
        });
        found.map_err(|error: PyErr| {
            Python::attach(|py| match error.value(py).to_string() {
                text if error.is_instance_of::<PyFileNotFoundError>(py) => Error::Missing(text),
                text if error.is_instance_of::<PyPermissionError>(py) => Error::Forbidden(text),
                text => Error::Unsupported(text),
            })
        })
    }
}

fn beside<'py>(source: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    source.py().import("torchasdf._beside")?.getattr("beside")?.call1((source, name))
}

/// The tree and the places of the blocks, of which two readings are compared.
struct Kept(Arc<Layout>);

impl std::hash::Hash for Kept {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.tree.hash(state);
        self.0.blocks.hash(state);
        self.0.hdus.as_ref().map(|hdus| &hdus.list).hash(state);
    }
}

/// Whether both say the same about a file.
fn is_same(one: &Arc<Layout>, other: &Arc<Layout>) -> bool {
    use std::hash::{BuildHasher, RandomState};
    let state = RandomState::new();
    Arc::ptr_eq(one, other) || state.hash_one(Kept(one.clone())) == state.hash_one(Kept(other.clone()))
}

/// Unpacked pieces stay in memory, so that the next cutout from the same place takes no time. This sets how many bytes
/// they can take, which are 256 MB otherwise.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Adds everything to a module. It relies on `gil_used` for the tensors.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<File>()?;
    module.add_class::<Dataset>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    module.add_function(wrap_pyfunction!(write::write, module)?)?;
    module.add_function(wrap_pyfunction!(write::append, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_dataset, module)?)
}
