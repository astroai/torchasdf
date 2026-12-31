//! Opens files, and reads them again if another program writes to them meanwhile.

use std::collections::HashMap;
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::lock::{Lock, Once};
use bolide_base::slow::Timed;
use bolide_base::steady::steady;
use bolide_base::{Error, Result, files};
use bolide_far::{FarFile, Store};
use bolide_gather::{Disk, Origin};

use crate::blocks::Layout;
use crate::read::{Open, Unpacked};

/// What is known about a file on a disk for as long as it does not change.
#[derive(Default)]
struct Facts {
    layout: Once<Arc<Layout>>,
    unpacked: Arc<Unpacked>,
}

impl Fact for Facts {
    fn memory(&self) -> usize {
        self.layout.get().map_or(0, |layout| layout.memory())
    }
}

/// A file, wherever it is.
pub struct File {
    place: Place,
    finder: Option<Arc<dyn Finder>>,
    /// The files on servers that this one names.
    far: Arc<Known>,
}

type Known = Lock<HashMap<String, Arc<Open>>>;

enum Place {
    /// Each request looks at the file that is there now.
    Path(PathBuf),
    /// Bytes in memory, or a file on a server, which stay as they are.
    Kept { origin: Arc<dyn Origin>, layout: Arc<Layout>, unpacked: Arc<Unpacked>, name: String },
}

/// Knows where the files are that another file names, if that is no path from one file on a disk to another.
pub trait Finder: Send + Sync {
    /// `name` is what the file says. A file that has come through a network must not lead to one on a disk of this
    /// machine, because it could name any of them.
    fn find(&self, name: &str) -> Result<Found>;
}

/// What a [`Finder`] has found.
pub enum Found {
    Path(PathBuf),
    /// A file on a server, and what to call it.
    Store(Arc<dyn Store>, String),
}

/// The files that another file names, during one request.
#[derive(Default)]
pub struct Outside {
    /// Where that file is, if it is on a disk.
    folder: Option<PathBuf>,
    finder: Option<Arc<dyn Finder>>,
    far: Arc<Known>,
    near: Known,
    /// Those on a disk, which can change meanwhile.
    disks: Lock<Vec<Arc<bolide_base::File>>>,
}

impl File {
    fn new(place: Place) -> File {
        File { place, finder: None, far: Arc::default() }
    }

    /// A file on a disk. This opens nothing yet.
    pub fn at(path: impl Into<PathBuf>) -> File {
        File::new(Place::Path(path.into()))
    }

    /// Bytes that somebody has, such as [`bolide_base::file::Bytes`].
    pub fn of(origin: impl Origin + 'static, name: &str) -> Result<File> {
        let origin: Arc<dyn Origin> = Arc::new(origin);
        let layout = Arc::new(Layout::of(&*origin).map_err(|error| error.at(name))?);
        Ok(File::new(Place::Kept { origin, layout, unpacked: Arc::default(), name: name.into() }))
    }

    /// A file on a server.
    pub fn from_store(store: Arc<dyn Store>, name: &str) -> Result<File> {
        File::of(from_afar(store, name)?, name)
    }

    /// Somebody who finds files that this one names.
    pub fn with_finder(self, finder: Arc<dyn Finder>) -> File {
        File { finder: Some(finder), ..self }
    }

    /// Make something of the file, and again if another program writes to it meanwhile, or to another file that it
    /// names.
    pub fn with<T: Hash>(&self, work: impl Fn(&Open) -> Result<T>) -> Result<T> {
        let made = steady(|| {
            let outside = self.outside();
            let made = self.open_with(&outside).and_then(|open| work(&open));
            // This comes last, and also after an error, because half of a new file looks like a damaged one.
            outside.disks.lock().iter().try_for_each(|file| file.check())?;
            made
        });
        made.map_err(|error| at(error, &self.name()))
    }

    /// The file as it is now, for somebody who makes another one from it. They ask [`Outside::check_all`] at the end
    /// whether everything was of the same version.
    pub fn open(&self) -> Result<Open> {
        // A file that somebody writes at this moment is not taken.
        self.with(|_| Ok(()))?;
        self.open_with(&self.outside()).map_err(|error| at(error, &self.name()))
    }

    fn outside(&self) -> Arc<Outside> {
        let folder = match &self.place {
            Place::Path(path) => Some(folder_of(path).into()),
            Place::Kept { .. } => None,
        };
        let (finder, far) = (self.finder.clone(), self.far.clone());
        Arc::new(Outside { folder, finder, far, ..Outside::default() })
    }

    fn open_with(&self, outside: &Arc<Outside>) -> Result<Open> {
        match &self.place {
            Place::Path(path) => on_disk(path, outside),
            Place::Kept { origin, layout, unpacked, .. } => Ok(Open {
                origin: origin.clone(),
                layout: layout.clone(),
                unpacked: unpacked.clone(),
                outside: outside.clone(),
                disk: None,
            }),
        }
    }

    /// The path that a name in the file stands for, if the file is on a disk, and the name is one of files there.
    pub fn path_beside(&self, name: &str) -> Option<Result<PathBuf>> {
        match &self.place {
            Place::Path(path) => Some(path_of(name)?.map(|name| folder_of(path).join(name))),
            Place::Kept { .. } => None,
        }
    }

    /// What to call it when something is wrong.
    pub fn name(&self) -> String {
        match &self.place {
            Place::Path(path) => path.display().to_string(),
            Place::Kept { name, .. } => name.clone(),
        }
    }
}

/// `Timed` finds out how long its answers take, so that whoever needs many of them asks for all at once.
fn from_afar(store: Arc<dyn Store>, name: &str) -> Result<Timed<FarFile>> {
    Ok(Timed(FarFile::open(store).map_err(|error| error.at(name))?))
}

/// Open a file for one request, which looks at the end whether it has changed.
fn on_disk(path: &Path, outside: &Arc<Outside>) -> Result<Open> {
    // If somebody has read this file before, it is still open, and its tree is known.
    let file = files::open(path)?;
    outside.disks.lock().push(file.clone());
    let known = file.known::<Facts>();
    let origin: Arc<dyn Origin> = Arc::new(Disk::from(file.clone()));
    let layout = known.layout.get_or_try_init(|| Layout::of(&*origin).map(Arc::new))?.clone();
    Ok(Open { origin, layout, unpacked: known.unpacked.clone(), outside: outside.clone(), disk: Some(file) })
}

impl Outside {
    /// It is an error if a file on a disk has changed since it was opened here.
    pub fn check_all(&self) -> Result<()> {
        self.disks.lock().iter().try_for_each(|file| file.check_all())
    }

    /// The file with this name, seen from the one that has the name.
    pub fn open(&self, name: &str) -> Result<Arc<Open>> {
        for known in [&self.near, &*self.far] {
            if let Some(open) = known.lock().get(name) {
                return Ok(open.clone());
            }
        }
        // Without the lock, because this can wait for a server.
        let found = match (path_of(name), &self.folder, &self.finder) {
            (Some(path), Some(folder), _) => Found::Path(folder.join(path?)),
            (_, _, Some(finder)) => finder.find(name)?,
            _ => {
                let text = format!("the file has an array in another file, {name}, and nobody knows where that is");
                return Err(Error::Unsupported(text));
            }
        };
        let (open, known) = match found {
            Found::Path(path) => {
                // The files that are named there do not matter, because the array is in a block of this one.
                let nothing = Arc::new(Outside::default());
                let open = on_disk(&path, &nothing);
                self.disks.lock().append(&mut nothing.disks.lock());
                (open.map_err(|error| at(error, &path.display().to_string()))?, &self.near)
            }
            Found::Store(store, name) => {
                let origin: Arc<dyn Origin> = Arc::new(from_afar(store, &name)?);
                let layout = Arc::new(Layout::of(&*origin).map_err(|error| error.at(&name))?);
                (Open { origin, layout, unpacked: Arc::default(), outside: Arc::default(), disk: None }, &*self.far)
            }
        };
        Ok(known.lock().entry(name.into()).or_insert_with(|| Arc::new(open)).clone())
    }
}

fn folder_of(path: &Path) -> &Path {
    path.parent().unwrap_or(Path::new(""))
}

/// The path that a name stands for, or None if it is an address of anything but a file on a disk.
fn path_of(name: &str) -> Option<Result<PathBuf>> {
    let name = name.split_once('#').map_or(name, |(name, _)| name);
    let is_letter = |c: char| c.is_ascii_alphanumeric() || "+-.".contains(c);
    let path = match name.split_once(':') {
        // `C:` is a disk of Windows.
        Some((scheme, rest)) if scheme.len() > 1 && scheme.chars().all(is_letter) => {
            if !scheme.eq_ignore_ascii_case("file") {
                return None;
            }
            let path = rest.strip_prefix("//").map_or(rest, |rest| rest.strip_prefix("localhost").unwrap_or(rest));
            if cfg!(windows) { path.trim_start_matches('/') } else { path }
        }
        _ => name,
    };
    // `%20` stands for a space.
    let mut bytes = Vec::with_capacity(path.len());
    let mut rest = path.as_bytes();
    while let Some((&byte, after)) = rest.split_first() {
        let code = after.first_chunk::<2>().filter(|_| byte == b'%').and_then(|code| str::from_utf8(code).ok());
        let code = code.filter(|code| !code.starts_with('+')).and_then(|code| u8::from_str_radix(code, 16).ok());
        bytes.push(code.unwrap_or(byte));
        rest = if code.is_some() { &after[2..] } else { after };
    }
    let path = String::from_utf8(bytes).map(PathBuf::from);
    Some(path.map_err(|_| Error::File(format!("the file names another one, {name}, in no known alphabet"))))
}

/// What somebody has asked for in the wrong way is not a matter of the file.
fn at(error: Error, name: &str) -> Error {
    match error {
        Error::Missing(_) | Error::Forbidden(_) | Error::Argument(_) => error,
        error => error.at(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_other_files() {
        let path = |name: &str| path_of(name).map(|path| path.unwrap().to_str().unwrap().to_owned());
        assert_eq!(path("a%20b.asdf"), Some("a b.asdf".into()));
        assert_eq!(path("../c/100%.asdf#x/y"), Some("../c/100%.asdf".into()));
        assert_eq!(path("%+1%C3%A9%2"), Some("%+1é%2".into()));
        assert_eq!(path("c:x"), Some("c:x".into()));
        assert_eq!(path("https://a.org/b.asdf"), None);
        assert_eq!(path("s3://a/b"), None);
        assert!(path_of("%ff").unwrap().is_err());
        if cfg!(unix) {
            assert_eq!(path("file:///a/b%23"), Some("/a/b#".into()));
            assert_eq!(path("file://localhost/a"), Some("/a".into()));
        }
    }
}
