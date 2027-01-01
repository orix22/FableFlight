//! FlightGear's scenery objects: the one-off models (landmarks, terminals,
//! towers) of its TerraSync `Objects` tiles, stood in the world. Off by
//! default (Settings, Graphics). On, a thread of its own downloads the tiles
//! round the aircraft (fgsync.rs), reads them and puts them on the GPU; `step`
//! takes the finished set, and world.rs makes the building tiles under it
//! again. `--fg-scenery DIR` reads one folder instead, for tests.
//!
//! A folder holds a tile as FlightGear serves it, for example
//! <https://flightgear.sourceforge.net/scenery/Objects/e000n40/e002n41/>:
//! `.stg` files saying what stands where, the AC3D models and their textures.
//! FlightGear's scenery is under the GNU GPL v2 or later, the game under MIT:
//! the models are the player's own download and never part of the repository.
//!
//! Frames: a model is x, y, z with z up (fgmodel.rs `AC_TO_FG`); an `.stg`
//! heading H turns it anticlockwise from x south, y east, so its x axis points
//! to the true bearing 180 - H and its y axis to 90 - H.
//!
//! OpenStreetMap's building gives way where a model stands over it
//! (`masked`), and the aircraft can fly into it (`Set::hit`). Of the shared
//! models (`OBJECT_SHARED`) only tanks, airport buildings and equipment, and
//! ships are taken (`shared`): the game has trees, cars, lamps and the like of
//! its own. Not done: animations and lights, and night textures.

use crate::fgmodel::{offsets, parse_ac, read_texture, srgb_to_linear, AC_TO_FG};
use crate::render::{Inst, Renderer, SceneryGpu};
use crate::scenery::{Pack, PackMesh, SceneryMat, SceneryVertex};
use crate::fgsync::{self, Tile};
use glam::{DVec3, Mat4, Vec3};
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// `--fg-scenery`: the folder to read.
pub static DIR: OnceLock<PathBuf> = OnceLock::new();

/// `--fg-scenery` was given.
pub static ASKED: AtomicBool = AtomicBool::new(false);
pub fn asked() -> bool {
    ASKED.load(Ordering::Relaxed)
}

/// Side of a texture layer (px), and how many fit in the array every GPU offers.
const TEX: u32 = 512;
const MAX_LAYERS: usize = 256;
/// How far away the models are drawn (m).
const REACH: f64 = 20_000.0;
/// A model whose stated height is this close to our ground stands on our
/// ground (the two terrains differ a little); farther off, its height was
/// meant (a model sunk into the ground, or on something) and is kept (m).
const SNAP: f64 = 15.0;
/// The mask's cells (m), what counts as standing over a place (m above the
/// ground), and the share of a footprint covered for its building to go.
const CELL: f32 = 2.0;
const MASK_H: f32 = 3.0;
const MASK_SHARE: f32 = 0.4;

/// Shared models are small and many: each is drawn out to this many times its
/// radius (and never beyond `REACH`).
const SHARED_REACH: f64 = 400.0;
/// The cells the faces are sorted into for collisions (m).
const HIT_CELL: f32 = 16.0;

/// One `OBJECT_STATIC` line, or an `OBJECT_SHARED` one we take.
#[derive(Clone, Debug, PartialEq)]
struct Line {
    file: String,
    /// `file` is a path under `Models/`, not in the tile's own folder
    shared: bool,
    lon: f64,
    lat: f64,
    elev: f64,
    heading: f64,
}

/// The path under `Models/` of a shared model that we draw: fuel and other
/// tanks, airports' buildings and equipment, ships. Not what the game already
/// puts there itself: lamps, runway lights, jetways, ramp vehicles.
fn shared(path: &str) -> Option<&str> {
    let p = path.strip_prefix("Models/")?;
    if p.contains(['\\', ':']) || p.split('/').any(|s| s.is_empty() || s.starts_with('.')) {
        return None;
    }
    let low = p.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| low.contains(w));
    let ours = match low.split('/').next()? {
        "industrial" => has(&["tank", "pressurevessel"]),
        "airport" => !has(&["light", "lamp", "papi", "/jetway/", "/vehicle/", "/pushback/"]),
        "maritime" => has(&["/civilian/", "/military/"]) && !has(&["lighthouse"]),
        _ => false,
    };
    (ours && p.contains('/')).then_some(p)
}

/// The mesh that a model's XML names.
fn mesh_of(doc: &roxmltree::Document) -> Option<String> {
    Some(doc.root_element().children().find(|c| c.has_tag_name("path"))?.text()?.trim().to_string())
}

/// The files that a model's file names: an XML's mesh, a mesh's textures.
fn parts(name: &str, data: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(data);
    let low = name.to_ascii_lowercase();
    if low.ends_with(".xml") {
        roxmltree::Document::parse(&text).ok().and_then(|d| mesh_of(&d)).into_iter().collect()
    } else if low.ends_with(".ac") {
        text.lines().filter_map(|l| Some(l.trim().strip_prefix("texture ")?.trim().trim_matches('"').to_string())).collect()
    } else {
        Vec::new()
    }
}

fn parse_stg(text: &str) -> Vec<Line> {
    let line = |l: &str| {
        let w: Vec<&str> = l.split_whitespace().collect();
        let (file, shared) = match *w.first()? {
            "OBJECT_STATIC" => (*w.get(1)?, false),
            "OBJECT_SHARED" => (shared(w.get(1)?)?, true),
            _ => return None,
        };
        let n = |i: usize| w.get(i).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite());
        Some(Line { file: file.into(), shared, lon: n(2)?, lat: n(3)?, elev: n(4)?, heading: n(5)? })
    };
    text.lines().filter_map(line).collect()
}

/// A file of the folder by its bare name: a model cannot point out of it.
fn within(dir: &Path, name: &str) -> Option<PathBuf> {
    let name = name.trim();
    let bare = Path::new(name).file_name()?.to_str()? == name;
    let p = dir.join(name);
    (bare && p.is_file()).then_some(p)
}

struct Placed {
    /// the model's folder and file, to tell one set's objects from another's
    file: PathBuf,
    mesh: u32,
    lat: f64,
    lon: f64,
    elev: f64,
    /// where that is (at `elev`)
    at: DVec3,
    /// how far off it is drawn (m)
    reach: f64,
    /// true bearings of the model's x and y axes (rad)
    ax: f64,
    ay: f64,
}

impl Placed {
    /// The height it stands at (m): on our ground, if that was meant.
    fn height(&self, world: &crate::world::World) -> f64 {
        world.terrain_ground(self.lat.to_radians(), self.lon.to_radians()).map(|g| g.h).filter(|h| (h - self.elev).abs() < SNAP).unwrap_or(self.elev)
    }

    /// Its x, y and z axes in the world.
    fn axes(&self) -> [DVec3; 3] {
        let (e, n, u) = crate::geo::enu(self.at);
        let along = |a: f64| e * a.sin() + n * a.cos();
        [along(self.ax), along(self.ay), u]
    }

    /// A place in the model's own x, y (m), taking the ground as flat around it.
    fn local(&self, lat: f64, lon: f64) -> [f32; 2] {
        let north = (lat - self.lat).to_radians() * crate::geo::R;
        let east = (lon - self.lon).to_radians() * crate::geo::R * self.lat.to_radians().cos();
        [(east * self.ax.sin() + north * self.ax.cos()) as f32, (east * self.ay.sin() + north * self.ay.cos()) as f32]
    }
}

pub struct Set {
    pub pack: Pack,
    placed: Vec<Placed>,
    /// per mesh: the cells it stands over
    cover: Vec<HashSet<(i32, i32)>>,
    /// per mesh: the faces (by their first index) over each cell of `HIT_CELL`
    faces: Vec<HashMap<(i32, i32), Vec<u32>>>,
}

/// Collects the models' materials and textures as they are read.
#[derive(Default)]
struct Builder {
    layers: Vec<(Vec<u8>, Vec<u8>)>,
    mats: Vec<SceneryMat>,
    tex: HashMap<PathBuf, Option<(usize, bool)>>,
    mat_ids: HashMap<[u32; 5], u32>,
    warn: Vec<String>,
}

impl Builder {
    /// A texture's layer, and whether it has holes.
    fn texture(&mut self, dir: &Path, name: &str) -> Option<(usize, bool)> {
        let key = dir.join(name);
        if let Some(t) = self.tex.get(&key) {
            return *t;
        }
        let img = within(dir, name).and_then(|p| read_texture(&p));
        let got = match img {
            Some(img) if self.layers.len() < MAX_LAYERS => {
                let img = image::imageops::resize(&img, TEX, TEX, image::imageops::FilterType::Triangle);
                let holes = img.pixels().filter(|p| p[3] < 128).count() > (TEX * TEX / 200) as usize;
                self.layers.push((img.into_raw(), Vec::new()));
                Some((self.layers.len() - 1, holes))
            }
            Some(_) => {
                self.warn.push(format!("{name}: no room for more textures"));
                None
            }
            None => {
                self.warn.push(format!("{name}: texture missing or unreadable"));
                None
            }
        };
        self.tex.insert(key, got);
        got
    }

    fn material(&mut self, rgb: Vec3, tex: Option<(usize, bool)>) -> u32 {
        let layer = tex.map_or(-1.0, |t| t.0 as f32);
        // (a texture is drawn as it is: one material each)
        let c = if tex.is_some() { Vec3::ONE } else { rgb };
        let flags = if tex.is_some_and(|t| t.1) { 2.0f32 } else { 0.0 };
        let key = [c.x.to_bits(), c.y.to_bits(), c.z.to_bits(), layer.to_bits(), flags.to_bits()];
        if let Some(m) = self.mat_ids.get(&key) {
            return *m;
        }
        if self.mats.len() >= crate::render::SC_MATS {
            return 0;
        }
        let lin = |v: f32| srgb_to_linear(v.clamp(0.0, 1.0));
        self.mats.push(SceneryMat { base: [lin(c.x), lin(c.y), lin(c.z), 1.0], p: [0.8, 0.0, 1.0, layer], emit: [0.0; 4], q: [0.0, flags, 0.0, 0.0] });
        self.mat_ids.insert(key, self.mats.len() as u32 - 1);
        self.mats.len() as u32 - 1
    }

    /// A model file: the AC3D mesh, or the XML that names one.
    fn model(&mut self, dir: &Path, file: &str) -> Result<PackMesh, String> {
        let path = within(dir, file).ok_or("not in the folder")?;
        let (ac_path, xf) = if file.to_ascii_lowercase().ends_with(".xml") {
            let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let doc = roxmltree::Document::parse(&text).map_err(|e| e.to_string())?;
            let ac = mesh_of(&doc).ok_or("names no mesh")?;
            let off = doc.root_element().children().find(|c| c.has_tag_name("offsets"));
            (within(dir, &ac).ok_or_else(|| format!("{ac} is not in the folder"))?, offsets(off))
        } else {
            (path, Mat4::IDENTITY)
        };
        let bytes = std::fs::read(&ac_path).map_err(|e| e.to_string())?;
        let ac = parse_ac(&String::from_utf8_lossy(&bytes))?;
        let xf = xf * AC_TO_FG;
        let (mut verts, mut idx) = (Vec::new(), Vec::new());
        for o in &ac.objs {
            let pts: Vec<Vec3> = o.verts.iter().map(|v| xf.transform_point3(*v)).collect();
            let tex = o.texture.as_deref().filter(|t| !t.is_empty()).and_then(|t| self.texture(dir, t));
            let usable = |s: &&(usize, u32, Vec<(usize, f32, f32)>)| s.1 & 0xf == 0 && s.2.len() >= 3 && s.2.iter().all(|r| r.0 < pts.len());
            let mut smooth = vec![Vec3::ZERO; pts.len()];
            for (_, flags, refs) in o.surfs.iter().filter(usable) {
                if flags & 0x10 != 0 {
                    let n = normal(&pts, refs);
                    refs.iter().for_each(|r| smooth[r.0] += n);
                }
            }
            let cos_crease = o.crease.clamp(0.0, 180.0).to_radians().cos();
            for (mi, flags, refs) in o.surfs.iter().filter(usable) {
                let face = normal(&pts, refs);
                if face == Vec3::ZERO {
                    continue;
                }
                let mat = self.material(ac.mats.get(*mi).map_or(Vec3::ONE, |m| m.rgb), tex);
                let base = verts.len() as u32;
                for r in refs {
                    let s = smooth[r.0].normalize_or_zero();
                    let n = if flags & 0x10 != 0 && s.dot(face) >= cos_crease { s } else { face };
                    let b = |v: f32| (v * 127.0).round() as i8;
                    let uv = [r.1 * o.texrep[0] + o.texoff[0], 1.0 - (r.2 * o.texrep[1] + o.texoff[1])];
                    // (no tangent: the shader then keeps the vertex normal)
                    verts.push(SceneryVertex { pos: pts[r.0].into(), nrm: [b(n.x), b(n.y), b(n.z), 127], tan: [0; 4], uv, mat });
                }
                idx.extend(triangles(&pts, refs, face).into_iter().map(|i| base + i as u32));
            }
        }
        if idx.is_empty() {
            return Err("has nothing in it".into());
        }
        let radius = verts.iter().map(|v| Vec3::from(v.pos).length()).fold(0.0, f32::max);
        Ok(PackMesh { name: file.into(), radius, verts, idx })
    }
}

/// A polygon's normal (Newell).
fn normal(pts: &[Vec3], refs: &[(usize, f32, f32)]) -> Vec3 {
    let n = (0..refs.len()).fold(Vec3::ZERO, |n, i| {
        let (p, q) = (pts[refs[i].0], pts[refs[(i + 1) % refs.len()].0]);
        n + Vec3::new((p.y - q.y) * (p.z + q.z), (p.z - q.z) * (p.x + q.x), (p.x - q.x) * (p.y + q.y))
    });
    n.normalize_or_zero()
}

/// A polygon's triangles, as places in `refs`; it need not be convex.
fn triangles(pts: &[Vec3], refs: &[(usize, f32, f32)], n: Vec3) -> Vec<usize> {
    if refs.len() > 3 {
        let (u, v) = n.any_orthonormal_pair();
        let flat: Vec<f32> = refs.iter().flat_map(|r| [pts[r.0].dot(u), pts[r.0].dot(v)]).collect();
        if let Ok(t) = earcutr::earcut(&flat, &[], 2)
            && !t.is_empty()
        {
            return t;
        }
    }
    (1..refs.len() - 1).flat_map(|k| [0, k, k + 1]).collect()
}

fn cell(p: [f32; 2]) -> (i32, i32) {
    ((p[0] / CELL).floor() as i32, (p[1] / CELL).floor() as i32)
}

/// The cells under a mesh's faces that stand clear of the ground.
fn cover(m: &PackMesh) -> HashSet<(i32, i32)> {
    let mut out = HashSet::new();
    for t in m.idx.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.verts[t[k] as usize].pos));
        if a.z.max(b.z).max(c.z) < MASK_H {
            continue;
        }
        let area = (b - a).truncate().perp_dot((c - a).truncate());
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        // (upright, or absurdly large: a wall, a backdrop)
        if area.abs() < 1e-3 || (hi - lo).truncate().max_element() > 2_000.0 {
            continue;
        }
        let ((x0, y0), (x1, y1)) = (cell([lo.x, lo.y]), cell([hi.x, hi.y]));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5) * CELL;
                let w = |q: Vec3, r: Vec3| (r - q).truncate().perp_dot(p - q.truncate()) / area;
                if w(a, b) >= 0.0 && w(b, c) >= 0.0 && w(c, a) >= 0.0 {
                    out.insert((x, y));
                }
            }
        }
    }
    out
}

/// The faces over each cell, but for those down on the ground (aprons, kerbs).
fn faces(m: &PackMesh) -> HashMap<(i32, i32), Vec<u32>> {
    let mut out: HashMap<_, Vec<u32>> = HashMap::new();
    for (k, t) in m.idx.chunks_exact(3).enumerate() {
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.verts[t[k] as usize].pos));
        let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
        if hi.z < MASK_H || (hi - lo).truncate().max_element() > 2_000.0 {
            continue;
        }
        for y in hit_cell(lo.y)..=hit_cell(hi.y) {
            for x in hit_cell(lo.x)..=hit_cell(hi.x) {
                out.entry((x, y)).or_default().push(k as u32 * 3);
            }
        }
    }
    out
}

fn hit_cell(v: f32) -> i32 {
    (v / HIT_CELL).floor() as i32
}

/// Where along a to b (0..1) a line goes through a triangle (Moller, Trumbore).
fn through(a: Vec3, b: Vec3, t: [Vec3; 3]) -> Option<f32> {
    let (d, e1, e2) = (b - a, t[1] - t[0], t[2] - t[0]);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-9 {
        return None;
    }
    let s = a - t[0];
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let (v, k) = (d.dot(q) / det, e2.dot(q) / det);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&k)).then_some(k)
}

/// The lists of objects in a tile's folder.
fn lists(dir: &Path) -> Vec<Line> {
    // (a tile of open sea has no folder)
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut stgs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("stg"))).collect();
    stgs.sort();
    stgs.iter().filter_map(|p| std::fs::read(p).ok()).flat_map(|b| parse_stg(&String::from_utf8_lossy(&b))).collect()
}

/// Read the folders' models, the landmarks before the shared ones (`models`
/// is their folder), and the ones nearest `near` (lat, lon in degrees) first:
/// they get the texture layers if there are too few for all.
fn load(dirs: &[PathBuf], models: &Path, near: (f64, f64)) -> Result<Set, String> {
    let t0 = std::time::Instant::now();
    let mut lines: Vec<(PathBuf, Line)> = Vec::new();
    for dir in dirs {
        for mut l in lists(dir) {
            let dir = match l.file.rsplit_once('/').filter(|_| l.shared) {
                Some((folder, name)) => {
                    let d = models.join(folder);
                    l.file = name.to_string();
                    d
                }
                None => dir.clone(),
            };
            // (the same model listed twice on the same spot would flicker)
            if !lines.iter().any(|(_, k)| k.file == l.file && (k.lat - l.lat).abs() < 1e-5 && (k.lon - l.lon).abs() < 1e-5) {
                lines.push((dir, l));
            }
        }
    }
    let off = |l: &Line| (l.lat - near.0).hypot((l.lon - near.1) * near.0.to_radians().cos());
    lines.sort_by(|a, b| a.1.shared.cmp(&b.1.shared).then(off(&a.1).total_cmp(&off(&b.1))));
    let mut b = Builder::default();
    let mut ids: HashMap<PathBuf, Option<u32>> = HashMap::new();
    let (mut meshes, mut placed) = (Vec::<PackMesh>::new(), Vec::new());
    for (dir, l) in &lines {
        let id = *ids.entry(dir.join(&l.file)).or_insert_with(|| match b.model(dir, &l.file) {
            Ok(m) => {
                meshes.push(m);
                Some(meshes.len() as u32 - 1)
            }
            Err(e) => {
                b.warn.push(format!("{}: {e}", l.file));
                None
            }
        });
        if let Some(mesh) = id {
            let at = crate::geo::lla_to_pos(l.lat.to_radians(), l.lon.to_radians(), l.elev);
            let reach = if l.shared { (meshes[mesh as usize].radius as f64 * SHARED_REACH).min(REACH) } else { REACH };
            placed.push(Placed { at, reach, file: dir.join(&l.file), mesh, lat: l.lat, lon: l.lon, elev: l.elev, ax: (180.0 - l.heading).to_radians(), ay: (90.0 - l.heading).to_radians() });
        }
    }
    for w in &b.warn {
        log::warn!("FlightGear scenery: {w}");
    }
    if meshes.is_empty() {
        return Err("no models found".into());
    }
    let tris: usize = meshes.iter().map(|m| m.idx.len() / 3).sum();
    log::info!("FlightGear scenery: {} objects of {} models, {tris} triangles, {} textures, {} materials, read in {:.0} ms", placed.len(), meshes.len(), b.layers.len(), b.mats.len(), t0.elapsed().as_secs_f64() * 1000.0);
    let cover = meshes.iter().map(cover).collect();
    let faces = meshes.iter().map(faces).collect();
    let pack = Pack { icao: "fg", lat: 0.0, lon: 0.0, elev: 0.0, flags: 0, tex_size: TEX, layers: b.layers, mats: b.mats, meshes, insts: Vec::new(), floods: Vec::new(), masks: Vec::new(), ground: Vec::new(), mesh_base: 0 };
    Ok(Set { pack, placed, cover, faces })
}

/// The models standing in the world now (the renderer holds the same set).
static SET: RwLock<Option<Arc<Set>>> = RwLock::new(None);

pub fn set() -> Option<Arc<Set>> {
    SET.read().clone()
}

/// Tiles this near the aircraft are read in (m); those read stay until they
/// are `LEAVE` away, so that turning about on a border does not swap them.
const COME: f64 = 30_000.0;
const LEAVE: f64 = 50_000.0;
/// How long until files that did not come are asked for again (s).
const AGAIN: u64 = 60;

/// The tiles within `r` metres of a place, its own first.
fn tiles_near(lat: f64, lon: f64, r: f64) -> Vec<Tile> {
    let dlat = (r / crate::geo::R).to_degrees();
    let dlon = (dlat / lat.to_radians().cos().max(0.05)).min(2.0);
    let mut out = vec![Tile::at(lat, lon)];
    for i in -2..=2 {
        for j in -2..=2 {
            let t = Tile::at((lat + dlat * i as f64 / 2.0).clamp(-89.9, 89.9), lon + dlon * j as f64 / 2.0);
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out
}

#[derive(Default)]
struct Want {
    /// counts the changes, so that work begun for an older wish is dropped
    n: u64,
    tiles: Vec<Tile>,
    near: (f64, f64),
}

type Made = Option<(Set, SceneryGpu)>;

/// Asks a thread for the models round the aircraft and hands over what it made.
pub struct Stream {
    want: Arc<(Mutex<Want>, Condvar)>,
    rx: crossbeam_channel::Receiver<(u64, Made)>,
    asked: Vec<Tile>,
    n: u64,
}

impl Stream {
    pub fn new(r: &Renderer, net: crate::fetch::Fetcher) -> Stream {
        let want: Arc<(Mutex<Want>, Condvar)> = Default::default();
        let (tx, rx) = crossbeam_channel::unbounded();
        let (w, maker) = (want.clone(), r.scenery_maker());
        let spawned = std::thread::Builder::new().name("fg scenery".into()).spawn(move || work(&w, &net, &tx, |s| maker.make(&[&s.pack])));
        if let Err(e) = spawned {
            log::error!("FlightGear scenery: {e}");
        }
        Stream { want, rx, asked: Vec::new(), n: 0 }
    }

    /// Once a frame: ask for the tiles round `pos` (`None`: switched off), and
    /// take a finished set. Returns the places (position, radius in m) where a
    /// model came or went: the buildings there are to be made again.
    pub fn step(&mut self, r: &mut Renderer, pos: Option<DVec3>) -> Vec<(DVec3, f64)> {
        let (mut tiles, mut near) = (Vec::new(), (0.0, 0.0));
        if let Some(p) = pos {
            let (lat, lon, _) = crate::geo::pos_to_lla(p);
            near = (lat.to_degrees(), lon.to_degrees());
            tiles = tiles_near(near.0, near.1, COME);
            let keep = tiles_near(near.0, near.1, LEAVE);
            tiles.extend(self.asked.iter().filter(|t| keep.contains(t)).filter(|t| !tiles.contains(t)).copied().collect::<Vec<_>>());
        }
        let same = tiles.len() == self.asked.len() && tiles.iter().all(|t| self.asked.contains(t));
        if !same {
            self.n += 1;
            self.asked = tiles.clone();
            *self.want.0.lock() = Want { n: self.n, tiles, near };
            self.want.1.notify_all();
        }
        let mut changed = Vec::new();
        while let Ok((n, made)) = self.rx.try_recv() {
            // (made for a wish since changed: the next is on its way)
            if n != self.n {
                continue;
            }
            let old = set();
            let (new, gpu) = match made {
                Some((s, g)) => (Some(Arc::new(s)), Some(g)),
                None => (None, None),
            };
            changed.extend(differences(old.as_deref(), new.as_deref()));
            r.set_fg(gpu);
            *SET.write() = new;
        }
        changed
    }
}

/// Where the objects of only one of two sets stand, and their radii (m).
fn differences(a: Option<&Set>, b: Option<&Set>) -> Vec<(DVec3, f64)> {
    let spots = |s: Option<&Set>| -> HashMap<(PathBuf, u64, u64), (DVec3, f64)> {
        s.iter().flat_map(|s| s.placed.iter().map(|p| {
            ((p.file.clone(), p.lat.to_bits(), p.lon.to_bits()), (p.at, s.pack.meshes[p.mesh as usize].radius as f64))
        })).collect()
    };
    let (a, b) = (spots(a), spots(b));
    a.iter().filter(|(k, _)| !b.contains_key(*k)).chain(b.iter().filter(|(k, _)| !a.contains_key(*k))).map(|(_, v)| *v).collect()
}

/// The thread: waits for a wish, brings its tiles up to date, reads them all.
fn work(want: &(Mutex<Want>, Condvar), net: &crate::fetch::Fetcher, tx: &crossbeam_channel::Sender<(u64, Made)>, gpu: impl Fn(&Set) -> Option<SceneryGpu>) {
    let mut done = 0;
    let mut synced: HashSet<Tile> = HashSet::new();
    let mut servers: Vec<String> = Vec::new();
    let mut common = fgsync::Shared::default();
    // the tiles whose files did not all come
    let mut retry = false;
    loop {
        let (n, tiles, near) = {
            let mut w = want.0.lock();
            while w.n == done {
                if !retry {
                    want.1.wait(&mut w);
                } else if want.1.wait_for(&mut w, std::time::Duration::from_secs(AGAIN)).timed_out() {
                    break;
                }
            }
            (w.n, w.tiles.clone(), w.near)
        };
        let again = n == done;
        done = n;
        retry = false;
        let current = || want.0.lock().n == n;
        let make = |dirs: &[PathBuf], models: &Path| -> Made {
            let mut s = load(dirs, models, near).map_err(|e| log::info!("FlightGear scenery: {e}")).ok()?;
            let g = gpu(&s)?;
            // (on the GPU now: hundreds of MB not to hold twice)
            s.pack.layers = Vec::new();
            Some((s, g))
        };
        if tiles.is_empty() {
            if tx.send((n, None)).is_err() {
                return;
            }
            continue;
        }
        if let Some(dir) = DIR.get() {
            if tx.send((n, make(std::slice::from_ref(dir), &dir.join("Models")))).is_err() {
                return;
            }
            continue;
        }
        let mut news = !again;
        for t in &tiles {
            if synced.contains(t) || !current() {
                continue;
            }
            // (asked for until the domain answers: the reserve alone is one)
            if servers.len() < 2 && !net.offline {
                servers = fgsync::servers();
            }
            match fgsync::sync(net, &servers, *t, &current) {
                Ok(true) => {
                    synced.insert(*t);
                    news = true;
                }
                Ok(false) => retry = true,
                Err(e) => {
                    // (what an earlier flight downloaded is used as it is)
                    log::warn!("FlightGear scenery {}: {e}", t.path());
                    retry = true;
                }
            }
        }
        let dirs: Vec<PathBuf> = tiles.iter().map(|t| fgsync::folder(&net.root, *t)).collect();
        if !net.offline && current() {
            let mut files: Vec<String> = dirs.iter().flat_map(|d| lists(d)).filter(|l| l.shared).map(|l| l.file).collect();
            files.sort();
            files.dedup();
            let (new, whole) = common.sync(net, &servers, &files, &current, &parts);
            news |= new;
            retry |= !whole;
        }
        retry &= !net.offline;
        if !news || !current() {
            continue;
        }
        if tx.send((n, make(&dirs, &fgsync::models(&net.root)))).is_err() {
            return;
        }
    }
}

impl Set {
    /// The share of an outline (lat, lon in degrees) that the models stand over.
    fn covered(&self, ring: &[(f64, f64)]) -> f32 {
        let lo = ring.iter().fold((f64::MAX, f64::MAX), |a, p| (a.0.min(p.0), a.1.min(p.1)));
        let hi = ring.iter().fold((f64::MIN, f64::MIN), |a, p| (a.0.max(p.0), a.1.max(p.1)));
        let mid = ((lo.0 + hi.0) * 0.5, (lo.1 + hi.1) * 0.5);
        let half = (hi.0 - lo.0).max(hi.1 - lo.1).to_radians() * crate::geo::R;
        let near: Vec<&Placed> = self.placed.iter().filter(|p| {
            // (thousands of them: most are ruled out by latitude alone)
            if (mid.0 - p.lat).abs().to_radians() * crate::geo::R > self.pack.meshes[p.mesh as usize].radius as f64 + half {
                return false;
            }
            let [x, y] = p.local(mid.0, mid.1);
            (x.hypot(y) as f64) < self.pack.meshes[p.mesh as usize].radius as f64 + half
        }).collect();
        if near.is_empty() {
            return 0.0;
        }
        let flat: Vec<[f32; 2]> = ring.iter().map(|p| [((p.1 - lo.1) / (hi.1 - lo.1).max(1e-12)) as f32, ((p.0 - lo.0) / (hi.0 - lo.0).max(1e-12)) as f32]).collect();
        const N: usize = 16;
        let (mut all, mut hit) = (0, 0);
        for k in 0..N * N {
            let (u, v) = (((k % N) as f32 + 0.5) / N as f32, ((k / N) as f32 + 0.5) / N as f32);
            if !crate::buildings::point_in_ring([u, v], &flat) {
                continue;
            }
            all += 1;
            let (la, lo) = (lo.0 + (hi.0 - lo.0) * v as f64, lo.1 + (hi.1 - lo.1) * u as f64);
            hit += near.iter().any(|p| self.cover[p.mesh as usize].contains(&cell(p.local(la, lo)))) as usize;
        }
        hit as f32 / all.max(1) as f32
    }

    /// Whether OSM's building with this outline (lat, lon in degrees) gives way to a model.
    pub fn masked(&self, ring: &[(f64, f64)]) -> bool {
        self.covered(ring) > MASK_SHARE
    }

    /// Where any of these lines goes through a model. `height`: what a model
    /// stands at (`Placed::height` in the game).
    fn hit_at(&self, lines: &[(DVec3, DVec3)], height: impl Fn(&Placed) -> f64) -> Option<(DVec3, &str)> {
        let c = lines.first()?.0;
        let size = lines.iter().map(|l| (l.0 - c).length().max((l.1 - c).length())).fold(0.0, f64::max);
        for p in &self.placed {
            let m = &self.pack.meshes[p.mesh as usize];
            if (p.at - c).length() > m.radius as f64 + size + SNAP {
                continue;
            }
            let ax = p.axes();
            let foot = p.at + ax[2] * (height(p) - p.elev);
            let local = |q: DVec3| Vec3::from(ax.map(|a| (q - foot).dot(a) as f32));
            for &(from, to) in lines {
                let (a, b) = (local(from), local(to));
                let (lo, hi) = (a.min(b), a.max(b));
                for y in hit_cell(lo.y)..=hit_cell(hi.y) {
                    for x in hit_cell(lo.x)..=hit_cell(hi.x) {
                        for &f in self.faces[p.mesh as usize].get(&(x, y)).into_iter().flatten() {
                            let t = [0, 1, 2].map(|k| Vec3::from(m.verts[m.idx[f as usize + k] as usize].pos));
                            if let Some(k) = through(a, b, t) {
                                return Some((from + (to - from) * k as f64, &m.name));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Where an aircraft at `pos` has flown into a model: along its fuselage,
    /// its wing or its fin, or on the way its ends took since the last step
    /// (`moved`). `hard`: its ends in the body frame (`Spec::hard`).
    pub fn hit(&self, pos: DVec3, rot: glam::DQuat, moved: DVec3, hard: &[DVec3; 7], world: &crate::world::World) -> Option<DVec3> {
        let [nose, left, right, tail, fin, belly, _] = hard.map(|p| pos + rot * p);
        let (p, name) = self.hit_at(&[(pos - moved, pos), (nose, tail), (left, pos), (pos, right), (tail, fin), (nose - moved, nose), (left - moved, left), (right - moved, right), (fin - moved, fin), (belly - moved, belly)], |p| p.height(world))?;
        log::info!("flew into FlightGear's {name}");
        Some(p)
    }
}

/// The models in view, for `Frame::fg`.
pub fn instances(cam: DVec3, world: &crate::world::World, out: &mut Vec<(u32, Inst)>) {
    let Some(s) = set() else { return };
    for (k, p) in s.placed.iter().enumerate() {
        let r = s.pack.meshes[p.mesh as usize].radius as f64;
        if (p.at - cam).length() > p.reach + r || !world.in_view(p.at - cam, r + SNAP) {
            continue;
        }
        let ax = p.axes();
        let o = (p.at + ax[2] * (p.height(world) - p.elev) - cam).as_vec3();
        let [x, y, z] = ax.map(|a| a.as_vec3());
        let rnd = ((k as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / 16_777_216.0;
        out.push((p.mesh, Inst { m: [[x.x, y.x, z.x, o.x], [x.y, y.y, z.y, o.y], [x.z, y.z, z.z, o.z]], tint: [1.0, 1.0, 1.0, 0.0], ext: [0.0, rnd, 0.0, 1.0] }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stg_lines() {
        let l = parse_stg("# x\r\nOBJECT_STATIC a.xml 2.17 41.40 45.81 40\r\nOBJECT_SHARED Models/b.ac 1 2 3 4\nOBJECT_SHARED Models/Industrial/Tank.ac 1 2 3 4\nOBJECT_STATIC bad.ac 1 2\n");
        assert_eq!(l, vec![Line { file: "a.xml".into(), shared: false, lon: 2.17, lat: 41.40, elev: 45.81, heading: 40.0 }, Line { file: "Industrial/Tank.ac".into(), shared: true, lon: 1.0, lat: 2.0, elev: 3.0, heading: 4.0 }]);
    }

    #[test]
    fn only_tanks_airports_and_ships_are_shared() {
        for yes in ["Industrial/KOFF_Tank_10M.xml", "Industrial/GenericPressureVessel20m.xml", "Airport/silo_tank_10m.ac", "Airport/hangar3.ac", "Maritime/Civilian/SuperTanker.xml"] {
            assert_eq!(shared(&format!("Models/{yes}")), Some(yes));
        }
        for no in ["Models/Trees/tilleul.ac", "Models/Industrial/Industrial10x20.ac", "Models/Airport/Jetway/jetway-movable.xml", "Models/Airport/Vehicle/tank1.xml", "Models/Airport/KSFO_light.xml", "Models/Airport/PAPI2.ac", "Models/Maritime/Misc/Buoy-Safe-Water.ac", "Models/Maritime/Civilian/Lighthouse.xml", "Models/Airport/../../x.ac", "Models/Airport/C:x.ac", "Airport/hangar3.ac"] {
            assert_eq!(shared(no), None, "{no}");
        }
    }

    #[test]
    fn a_model_names_its_parts() {
        assert_eq!(parts("a.xml", b"<PropertyList><path> a.ac </path></PropertyList>"), ["a.ac"]);
        assert_eq!(parts("a.AC", b"AC3Db\r\ntexture \"b c.png\"\r\ntexrep 1 1\r\n"), ["b c.png"]);
        assert!(parts("a.png", b"texture \"b.png\"").is_empty());
    }

    #[test]
    fn models_stay_in_the_folder() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(within(dir, "Cargo.toml").is_some());
        assert!(within(dir, "src/main.rs").is_none() && within(dir, "../Cargo.toml").is_none() && within(dir, "nothing.ac").is_none());
    }

    fn slab(heading: f64) -> Set {
        // 40 m along x, 10 m along y, 20 m up
        let v = |x: f32, y: f32| SceneryVertex { pos: [x, y, 20.0], nrm: [0, 0, 127, 127], tan: [0; 4], uv: [0.0; 2], mat: 0 };
        let m = PackMesh { name: "slab".into(), radius: 30.0, verts: vec![v(-20.0, -5.0), v(20.0, -5.0), v(20.0, 5.0), v(-20.0, 5.0)], idx: vec![0, 1, 2, 0, 2, 3] };
        let (cover, faces) = (vec![cover(&m)], vec![faces(&m)]);
        let pack = Pack { icao: "fg", lat: 0.0, lon: 0.0, elev: 0.0, flags: 0, tex_size: TEX, layers: vec![], mats: vec![], meshes: vec![m], insts: vec![], floods: vec![], masks: vec![], ground: vec![], mesh_base: 0 };
        Set { pack, placed: vec![Placed { at: crate::geo::lla_to_pos(41.4f64.to_radians(), 2.17f64.to_radians(), 0.0), reach: REACH, file: PathBuf::new(), mesh: 0, lat: 41.4, lon: 2.17, elev: 0.0, ax: (180.0 - heading).to_radians(), ay: (90.0 - heading).to_radians() }], cover, faces }
    }

    #[test]
    fn a_line_through_a_model_hits_it() {
        // (the slab lies 20 m up; heading 90: 40 m east and west, 10 m north and south)
        let s = slab(90.0);
        let (e, n, u) = crate::geo::enu(s.placed[0].at);
        let at = |x: f64, y: f64, z: f64| s.placed[0].at + e * x + n * y + u * z;
        let hit = |a, b, h: f64| s.hit_at(&[(a, b)], |_| h).map(|p| p.0);
        let p = hit(at(18.0, 0.0, 25.0), at(18.0, 0.0, 15.0), 0.0).expect("down through it");
        assert!((p - at(18.0, 0.0, 20.0)).length() < 0.01);
        assert!(hit(at(0.0, 18.0, 25.0), at(0.0, 18.0, 15.0), 0.0).is_none(), "beside it");
        assert!(hit(at(0.0, 0.0, 30.0), at(0.0, 0.0, 21.0), 0.0).is_none(), "over it");
        assert!(hit(at(0.0, 0.0, 30.0), at(0.0, 0.0, 21.0), 5.0).is_some(), "it stands 5 m higher");
    }

    #[test]
    fn a_model_covers_the_building_under_it() {
        // An outline of `e` by `n` metres round the model's place, moved east.
        let ring = |e: f64, n: f64, east: f64| {
            let d = |m: f64| (m / crate::geo::R).to_degrees();
            let k = 41.4f64.to_radians().cos();
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| (41.4 + d(a * n * 0.5), 2.17 + d(b * e * 0.5 + east) / k))
        };
        // Heading 0: x runs north and south; heading 90: east and west.
        assert!(slab(0.0).covered(&ring(10.0, 40.0, 0.0)) > 0.9);
        assert!(slab(0.0).covered(&ring(40.0, 10.0, 0.0)) < 0.4);
        assert!(slab(90.0).covered(&ring(40.0, 10.0, 0.0)) > 0.9);
        assert_eq!(slab(0.0).covered(&ring(10.0, 40.0, 200.0)), 0.0);
    }

    #[test]
    fn a_hollow_corner_stays_open() {
        let pts = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (1.0, 1.0), (1.0, 4.0), (0.0, 4.0)].map(|(x, y)| Vec3::new(x, y, 0.0));
        let refs: Vec<_> = (0..6).map(|i| (i, 0.0, 0.0)).collect();
        let n = normal(&pts, &refs);
        assert!((n - Vec3::Z).length() < 1e-5);
        let area: f32 = triangles(&pts, &refs, n).chunks(3).map(|t| (pts[t[1]] - pts[t[0]]).cross(pts[t[2]] - pts[t[0]]).length() * 0.5).sum();
        assert!((area - 7.0).abs() < 1e-4);
    }
}
