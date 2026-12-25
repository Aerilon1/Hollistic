//! Linked aspect-ratio versions of a composition (Composition ▸ Make Versions…).
//!
//! A version is a comp at its own size that nests the master with Collapse Transformations, so
//! every edit in the master shows in every version and nothing is cropped at the master's frame.
//! What a version does differently are **overrides**: the master's "Version Controls" null holds
//! three Slider Controls per overridden layer (X / Y offset in pixels, Scale %) that expressions on
//! the layer's Position and Scale read (0 / 0 / 100 % in the master, which renders as before); the
//! sliders are Essential Graphics controls of the master, so each version sets its own values on
//! the nesting layer's Essential Properties. A `Fit` layer (a title) keeps its place in the frame
//! and fits the version's width; a `Fill` layer (a background, a full-frame solid) covers it.
//!
//! A collapsed precomp's 3D layers see through the comp they collapse into (its camera and
//! lights, `effectcraft_render` `Collapse3d`), so each version holds linked copies of the master's
//! cameras and lights (and of their parents, hidden): every Transform and Options property an
//! expression on the master's, the root ones moved to the version's frame (Point of Interest too,
//! as the Position move). A 3D master without a camera gets the master's default camera.
//!
//! The engine's `cmd/comp_versions.rs` holds the command specs, the parsing and the session code.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use effectcraft_geom::{Mat4, vec3};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::edit_sequence;
use effectcraft_project::essential::{self, EgControl, EgKind, EssentialGraphics};
use effectcraft_project::{Comp, Expression, GroupKind, ItemId, ItemKind, Layer, LayerId, LayerSource, Layers, Project, Uid, Value};
use effectcraft_render::EvalCtx;
use effectcraft_time::Tick;

/// Name of the master's null that holds the version sliders.
pub const CONTROLS: &str = "Version Controls";
/// Name of the master's Essential Graphics group of version controls.
pub const EG_GROUP: &str = "Versions";
const SLIDER: &str = "ec.control.slider";
/// The groups of a camera / light (and its parents) a version's copy links to the master's.
const LINKED: [&str; 3] = ["transform", "cameraOptions", "lightOptions"];

/// What a master layer does in the versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The master's placement in every version.
    Shared,
    /// Its own place: the same spot in the frame, scaled to fit the version's frame (titles).
    Fit,
    /// Its own place, scaled to cover the version's frame (backgrounds, full-frame solids).
    Fill,
}

impl Role {
    pub fn parse(s: &str) -> Option<Role> {
        match s.trim().to_ascii_lowercase().as_str() {
            "shared" => Some(Role::Shared),
            "fit" => Some(Role::Fit),
            "fill" => Some(Role::Fill),
            _ => None,
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Role::Shared => "shared",
            Role::Fit => "fit",
            Role::Fill => "fill",
        }
    }
}

/// One version to make: its comp name, aspect label (`9:16`) and frame size.
#[derive(Clone, Debug)]
pub struct VersionSpec {
    pub name: String,
    pub aspect: String,
    pub width: u32,
    pub height: u32,
}

/// What [`make`] made: the version comps (in `specs` order) and the master layers overridden.
#[derive(Clone, Debug, Default)]
pub struct Made {
    pub comps: Vec<ItemId>,
    pub overrides: Vec<LayerId>,
    /// Camera / light layers copied into each version.
    pub linked: usize,
}

/// The comp time a layer's place is read at: the middle of its span (a title animating in and
/// out rests there).
pub fn reference_time(l: &Layer) -> Tick {
    Tick(l.in_point.0 / 2 + l.out_point.0 / 2)
}

/// What Make Versions writes in the comment of each version's nesting layer
/// (`Version of <master>`): the mark `versions_of` / `master_of` read. The name after it isn't read.
const NEST_MARK: &str = "Version of ";

/// Whether `l` nests `master` collapsed (a candidate nesting layer).
fn nests(l: &Layer, master: ItemId) -> bool {
    l.switches.collapse && matches!(l.source, LayerSource::Comp { item } if item == master)
}

/// Whether `comp`'s nesting layer `nest` of `master` makes it one of Make Versions'
/// versions: it carries the mark, or (a version made before the mark) the nesting layer has a
/// Version Controls override, or the comp holds a linked copy of a master layer. A comp of the
/// user's that merely nests the master at another size has none of these.
fn is_version_nest(project: &Project, master: ItemId, comp: &Comp, nest: &Layer) -> bool {
    if nest.comment.starts_with(NEST_MARK) {
        return true;
    }
    let (Some(item), Some(m)) = (project.item(master), project.comp(master)) else { return false };
    // An override of a Versions control only: one of the user's own
    // Essential Graphics controls set on their comp's nesting layer doesn't make it a version.
    let ours: Vec<u64> = m
        .essential
        .as_ref()
        .map(|e| {
            e.controls
                .iter()
                .filter_map(|g| match &g.kind {
                    EgKind::Group { children } if g.name == EG_GROUP => Some(children.iter().map(|k| k.id)),
                    _ => None,
                })
                .flatten()
                .collect()
        })
        .unwrap_or_default();
    if let Some(g) = nest.props.sub(essential::GROUP)
        && let GroupKind::Essential { overridden } = &g.kind
    {
        let mut hit = false;
        g.walk("", &mut |_, p| hit |= overridden.contains(&p.uid) && essential::control_of(&p.match_id).is_some_and(|c| ours.contains(&c)));
        if hit {
            return true;
        }
    }
    let ids = rig(m);
    comp.layers.iter().any(|l| ids.iter().filter_map(|id| m.layer(*id)).any(|ml| copy_of(l, &item.name, ml)))
}

/// The master a version comp nests (a collapsed precomp of another frame size, made by Make
/// Versions), if it is one.
pub fn master_of(project: &Project, comp: ItemId) -> Option<ItemId> {
    let c = project.comp(comp)?;
    c.layers.iter().rev().find_map(|l| match l.source {
        LayerSource::Comp { item }
            if l.switches.collapse
                && project.comp(item).is_some_and(|m| (m.width, m.height) != (c.width, c.height))
                && is_version_nest(project, item, c, l) =>
        {
            Some(item)
        }
        _ => None,
    })
}

/// The versions of `master`: comps Make Versions made, that nest it collapsed at
/// another frame size, in project order.
pub fn versions_of(project: &Project, master: ItemId) -> Vec<ItemId> {
    let Some(m) = project.comp(master) else { return vec![] };
    let mut out: Vec<ItemId> = project
        .comps()
        .filter(|(id, c)| {
            **id != master && (c.width, c.height) != (m.width, m.height) && c.layers.iter().any(|l| nests(l, master) && is_version_nest(project, master, c, l))
        })
        .map(|(id, _)| *id)
        .collect();
    out.sort_by_key(|i| i.0);
    out
}

/// Whether the layer's frame-space quad covers the whole `w`×`h` frame at its reference time.
fn covers(project: &Project, master: ItemId, comp: &Comp, l: &Layer) -> bool {
    let (sw, sh) = effectcraft_render::eval::source_size(project, l);
    if sw == 0 || sh == 0 {
        return false;
    }
    let ctx = EvalCtx::new(project, master, comp, reference_time(l));
    let m = ctx.world_matrix(l);
    let q: Vec<[f64; 2]> = [(0.0, 0.0), (sw as f64, 0.0), (sw as f64, sh as f64), (0.0, sh as f64)]
        .iter()
        .map(|(x, y)| {
            let p = m.apply(vec3(*x, *y, 0.0));
            [p.x, p.y]
        })
        .collect();
    let (w, h) = (comp.width as f64, comp.height as f64);
    // Every frame corner inside the (convex) quad, half a pixel of slack.
    let inside = |c: [f64; 2]| {
        let mut sign = 0.0f64;
        for i in 0..4 {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-9);
            let cross = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / len;
            if cross.abs() <= 0.5 {
                continue;
            }
            if sign == 0.0 {
                sign = cross.signum();
            } else if cross.signum() != sign {
                return false;
            }
        }
        true
    };
    [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].into_iter().all(inside)
}

/// The roles Make Versions picks when none are given: text layers keep their own place (Fit),
/// layers covering the whole frame (backgrounds, full-frame solids) Fill, the rest are shared.
/// Locked, caption and guide layers stay shared.
pub fn default_roles(project: &Project, master: ItemId) -> Vec<(LayerId, Role)> {
    let Some(c) = project.comp(master) else { return vec![] };
    c.layers
        .iter()
        .map(|l| {
            let role = if !overridable(l) || l.switches.locked || l.switches.guide || l.caption.is_some() {
                Role::Shared
            } else if matches!(l.source, LayerSource::Text) {
                Role::Fit
            } else if l.has_video() && covers(project, master, c, l) {
                Role::Fill
            } else {
                Role::Shared
            };
            (l.id, role)
        })
        .collect()
}

/// Whether a layer can take an override (it has a Position and a Scale to offset).
pub fn overridable(l: &Layer) -> bool {
    !matches!(l.source, LayerSource::Camera | LayerSource::Light { .. }) && l.name != CONTROLS && l.transform().is_some_and(|t| t.get("scale").is_some())
}

/// The version's offset (frame pixels) and scale (%) for a layer whose anchor sits at `p` in the
/// master's frame: the same spot of the version's frame, scaled to fit or fill it. The version
/// nests the master centred, so its frame starts `(vw - mw) / 2, (vh - mh) / 2` into the master's.
pub fn placement(p: [f64; 2], master: (u32, u32), version: (u32, u32), role: Role) -> (f64, f64, f64) {
    let (mw, mh) = (master.0.max(1) as f64, master.1.max(1) as f64);
    let (vw, vh) = (version.0.max(1) as f64, version.1.max(1) as f64);
    let (ox, oy) = ((vw - mw) / 2.0, (vh - mh) / 2.0);
    let (tx, ty) = (p[0] / mw * vw - ox, p[1] / mh * vh - oy);
    let k = match role {
        Role::Fill => (vw / mw).max(vh / mh),
        _ => (vw / mw).min(vh / mh),
    };
    (tx - p[0], ty - p[1], k * 100.0)
}

/// An overridden layer's three controls (Essential Graphics control ids) and where it sits.
#[derive(Clone, Debug)]
struct Override {
    layer: LayerId,
    role: Role,
    controls: [u64; 3],
    /// The layer's anchor in the master's frame (world space) at its reference time.
    at: [f64; 3],
    /// That anchor in its parent's space (its Position there) in the master.
    local: [f64; 3],
}

fn quote(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

fn num(v: f64) -> String {
    let v = if v.abs() < 1e-9 { 0.0 } else { v };
    format!("{}", (v * 1e6).round() / 1e6)
}

/// The effect names a version expression reads, in order.
fn effect_names(expr: &str) -> Vec<String> {
    let mut out = vec![];
    let mut rest = expr;
    while let Some(i) = rest.find(".effect(") {
        rest = &rest[i + ".effect(".len()..];
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        if let Some(Ok(name)) = de.next() {
            out.push(name);
        }
    }
    out
}

/// The expressions an overridden layer gets: Position (or X / Y Position) plus the offset sliders,
/// Scale times the scale slider.
fn layer_exprs(null_name: &str, names: &[String; 3]) -> (String, String, String, String) {
    let c = format!("thisComp.layer({})", quote(null_name));
    let slider = |n: &str| format!("{c}.effect({})(\"Slider\")", quote(n));
    let pos = format!("value + [{}, {}]", slider(&names[0]), slider(&names[1]));
    let px = format!("value + {}", slider(&names[0]));
    let py = format!("value + {}", slider(&names[1]));
    let scale = format!("value * ({} / 100)", slider(&names[2]));
    (pos, px, py, scale)
}

/// The names of the layers a version expression reads its sliders from
/// (`thisComp.layer("<name>").effect(`), in order.
fn controls_refs(expr: &str) -> Vec<String> {
    const PRE: &str = "thisComp.layer(";
    let mut out = vec![];
    let mut rest = expr;
    while let Some(i) = rest.find(PRE) {
        rest = &rest[i + PRE.len()..];
        let mut de = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        if let Some(Ok(name)) = de.next() {
            let after = &rest[de.byte_offset()..];
            if after.starts_with(").effect(") {
                out.push(name);
            }
        }
    }
    out
}

/// The controls null a version expression reads, when `text` is exactly one
/// [`layer_exprs`] writes (a user's own expression reading a null of theirs isn't one).
fn version_expr(text: &str) -> Option<String> {
    let null = controls_refs(text).into_iter().next()?;
    let names = match effect_names(text).as_slice() {
        [a, b] => [a.clone(), b.clone(), String::new()],
        [a] => [a.clone(), a.clone(), a.clone()],
        _ => return None,
    };
    let (pos, px, py, sc) = layer_exprs(&null, &names);
    [pos, px, py, sc].iter().any(|e| e == text).then_some(null)
}

/// The master's controls null: the null its Essential Graphics ▸ Versions
/// controls drive (under whatever name the user gave it), else the null named `Version Controls`.
fn our_null(c: &Comp) -> Option<LayerId> {
    let is_null = |id: &LayerId| c.layer(*id).is_some_and(|l| matches!(l.source, LayerSource::Null));
    let eg = c.essential.as_ref().and_then(|e| {
        e.controls.iter().find_map(|g| match &g.kind {
            EgKind::Group { children } if g.name == EG_GROUP => children.iter().find_map(|k| match k.kind {
                EgKind::Property { layer, .. } => Some(layer),
                _ => None,
            }),
            _ => None,
        })
    });
    eg.filter(is_null).or_else(|| c.layer_by_name(CONTROLS).map(|l| l.id).filter(is_null))
}

/// Whether `e` is a version expression of this master: exactly one Make Versions writes, reading
/// the master's controls null (`Version Controls`, or the name the user gave it).
fn is_ours(c: &Comp, e: &Option<Expression>) -> bool {
    e.as_ref().and_then(|e| version_expr(&e.text)).is_some_and(|n| n == CONTROLS || our_null(c).and_then(|id| c.layer(id)).is_some_and(|l| l.name == n))
}

/// The master's controls null: the one its Versions controls drive (so a renamed one is found),
/// else the layer named `Version Controls`, else a new one (made at the bottom of the stack, so no
/// layer index moves).
fn controls_null(project: &mut Project, master: ItemId) -> Result<LayerId, String> {
    let comp = project.comp(master).ok_or("the master composition is gone")?.clone();
    // Found by the Versions controls, not by any null an expression names
    // (a user's own null isn't taken).
    if let Some(id) = our_null(&comp) {
        return Ok(id);
    }
    // The expressions read the first layer of that name.
    if let Some(l) = comp.layer_by_name(CONTROLS) {
        return match l.source {
            LayerSource::Null => Ok(l.id),
            _ => Err(format!("a layer of this composition is named `{CONTROLS}`: rename it (Make Versions keeps its sliders on a null of that name)")),
        };
    }
    let mut l = build::layer(project, &comp, CONTROLS, LayerSource::Null, (100, 100), None);
    l.switches.shy = true;
    l.comment = "Make Versions: each version's offsets and scales (Essential Graphics ▸ Versions)".into();
    let id = l.id;
    project.comp_mut(master).ok_or("the master composition is gone")?.layers.push(l);
    Ok(id)
}

/// A Slider Control on the controls null: its name (unique on the null) and its Slider's uid.
fn add_slider(project: &mut Project, master: ItemId, null: LayerId, base: &str, value: f64) -> Result<(String, Uid), String> {
    let spec = effectcraft_effects::lookup(SLIDER).ok_or("no Slider Control effect")?;
    let mut next = project.next_id;
    let c = project.comp_mut(master).ok_or("the master composition is gone")?;
    let l = c.layer_mut(null).ok_or("the Version Controls null is gone")?;
    let fx = l.props.sub_mut("effects").ok_or("the Version Controls null has no effects")?;
    let taken = |n: &str| fx.groups().any(|g| g.name == n);
    let mut name = base.to_string();
    let mut k = 2;
    while taken(&name) {
        name = format!("{base} {k}");
        k += 1;
    }
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), &name, [100.0, 100.0]);
    let mut uid = 0;
    g.walk_mut(&mut |p| {
        if p.match_id == "slider" {
            p.value = Value::Scalar(value);
            uid = p.uid;
        }
    });
    fx.children.push(g.into());
    project.next_id = next;
    Ok((name, uid))
}

/// The Slider uid of the controls null's effect `name`.
fn slider_uid(c: &Comp, null: LayerId, name: &str) -> Option<Uid> {
    c.layer(null)?.effects()?.groups().find(|g| g.name == name)?.get("slider").map(|p| p.uid)
}

/// The master's Essential Graphics control for `(null, uid)` in the Versions group, made if
/// missing.
fn eg_control(project: &mut Project, master: ItemId, null: LayerId, uid: Uid, name: &str) -> Result<u64, String> {
    if let Some(c) = project.comp(master).and_then(|c| c.essential.as_ref()).and_then(|e| e.control_for(null, uid)) {
        return Ok(c.id);
    }
    let group_id = project.alloc();
    let id = project.alloc();
    let master_name = project.item(master).map(|i| i.name.clone()).unwrap_or_default();
    let c = project.comp_mut(master).ok_or("the master composition is gone")?;
    let eg = c.essential.get_or_insert_with(|| EssentialGraphics { name: master_name, controls: vec![] });
    let control = EgControl { id, name: name.to_string(), kind: EgKind::Property { layer: null, prop: uid, links: vec![] }, as_type: None };
    match eg.controls.iter_mut().find(|c| c.name == EG_GROUP && matches!(c.kind, EgKind::Group { .. })) {
        Some(EgControl { kind: EgKind::Group { children }, .. }) => children.push(control),
        _ => eg.controls.push(EgControl { id: group_id, name: EG_GROUP.into(), kind: EgKind::Group { children: vec![control] }, as_type: None }),
    }
    Ok(id)
}

/// Give master layer `lid` its version controls (or find the ones it has).
fn set_up_override(project: &mut Project, master: ItemId, null: LayerId, lid: LayerId, role: Role) -> Result<Override, String> {
    let comp = project.comp(master).ok_or("the master composition is gone")?.clone();
    let l = comp.layer(lid).ok_or_else(|| format!("no layer {} in the master", lid.0))?;
    if !overridable(l) {
        return Err(format!("`{}` has no Position and Scale of its own a version could change", l.name));
    }
    let tr = l.transform().ok_or_else(|| format!("`{}` has no Transform", l.name))?;
    let separate = tr.get("positionX").is_some();
    let pos_props: Vec<&effectcraft_project::Property> =
        if separate { ["positionX", "positionY"].iter().filter_map(|m| tr.get(m)).collect() } else { tr.get("position").into_iter().collect() };
    let scale = tr.get("scale").ok_or_else(|| format!("`{}` has no Scale", l.name))?;
    let watched: Vec<&effectcraft_project::Property> = pos_props.iter().copied().chain(std::iter::once(scale)).collect();
    // An expression of the user's own can't take the offset: say so rather than replace it.
    if let Some(p) = watched.iter().find(|p| p.has_expression() && !is_ours(&comp, &p.expr)) {
        return Err(format!("`{}`: its {} has an expression; remove it or leave the layer shared", l.name, p.name));
    }
    let names: [String; 3] = match watched.iter().all(|p| is_ours(&comp, &p.expr)) {
        // Set up by an earlier Make Versions: the effects its expressions read.
        true => {
            let mut n: Vec<String> = pos_props.iter().flat_map(|p| p.expr.as_ref().map(|e| effect_names(&e.text)).unwrap_or_default()).collect();
            n.extend(scale.expr.as_ref().map(|e| effect_names(&e.text)).unwrap_or_default());
            match <[String; 3]>::try_from(n) {
                Ok(n) if n.iter().all(|e| slider_uid(&comp, null, e).is_some()) => n,
                _ => return Err(format!("`{}`: its version expressions read controls the Version Controls null no longer has", l.name)),
            }
        }
        false => {
            let base = l.name.clone();
            let x = add_slider(project, master, null, &format!("{base} X"), 0.0)?.0;
            let y = add_slider(project, master, null, &format!("{base} Y"), 0.0)?.0;
            let s = add_slider(project, master, null, &format!("{base} Scale"), 100.0)?.0;
            let names = [x, y, s];
            let (pos, px, py, sc) = layer_exprs(&comp.layer(null).map(|n| n.name.clone()).unwrap_or_else(|| CONTROLS.into()), &names);
            let c = project.comp_mut(master).ok_or("the master composition is gone")?;
            let tr = c.layer_mut(lid).and_then(|l| l.transform_mut()).ok_or("the layer is gone")?;
            let mut set = |m: &str, text: &str| {
                if let Some(p) = tr.get_mut(m) {
                    p.expr = Some(Expression { text: text.to_string(), enabled: true });
                }
            };
            if separate {
                set("positionX", &px);
                set("positionY", &py);
            } else {
                set("position", &pos);
            }
            set("scale", &sc);
            names
        }
    };
    let c = project.comp(master).ok_or("the master composition is gone")?.clone();
    let uids: Vec<Uid> = names.iter().filter_map(|n| slider_uid(&c, null, n)).collect();
    let [ux, uy, us] = <[Uid; 3]>::try_from(uids).map_err(|_| "a version slider is missing".to_string())?;
    let layer_name = l.name.clone();
    let controls = [
        eg_control(project, master, null, ux, &format!("{layer_name} X"))?,
        eg_control(project, master, null, uy, &format!("{layer_name} Y"))?,
        eg_control(project, master, null, us, &format!("{layer_name} Scale"))?,
    ];
    // Where the layer sits: its anchor in the frame, without the version offset (the sliders
    // are 0 / 100 in the master) and without expressions.
    let ctx = EvalCtx::new(project, master, &comp, reference_time(l));
    let anchor = tr.get("anchor").map(|p| p.value_at(l.layer_time(ctx.time)).as_vec3()).unwrap_or([0.0; 3]);
    let at = ctx.world_matrix(l).apply(vec3(anchor[0], anchor[1], anchor[2]));
    let parent = l.parent.and_then(|p| comp.layer(p)).map(|p| ctx.world_matrix(p)).unwrap_or(Mat4::IDENTITY);
    let local = parent.inverse().unwrap_or(Mat4::IDENTITY).apply(at);
    Ok(Override { layer: lid, role, controls, at: [at.x, at.y, at.z], local: [local.x, local.y, local.z] })
}

/// The version values of every override, parents first: a layer under an
/// overridden parent is placed through its parent's version place (offset and scale), so it
/// isn't moved and scaled twice. `m` is the master as set up (no expressions are evaluated).
fn version_values(project: &Project, master: ItemId, m: &Comp, overrides: &[Override], size: (u32, u32)) -> Vec<(u64, f64)> {
    let depth = |lid: LayerId| {
        let (mut n, mut cur) = (0usize, m.layer(lid).and_then(|l| l.parent));
        while let Some(p) = cur.filter(|_| n < 64) {
            n += 1;
            cur = m.layer(p).and_then(|l| l.parent);
        }
        n
    };
    let mut order: Vec<&Override> = overrides.iter().collect();
    order.sort_by_key(|o| depth(o.layer));
    let mut vc = m.clone();
    // Each overridden layer's own scale factor in this version.
    let mut own: HashMap<LayerId, f64> = HashMap::new();
    let mut values = vec![];
    for o in order {
        let Some(l) = vc.layer(o.layer).cloned() else { continue };
        let (dx, dy, k) = placement([o.at[0], o.at[1]], (m.width, m.height), size, o.role);
        let t = reference_time(&l);
        let ctx = EvalCtx::new(project, master, &vc, t);
        let parent = l.parent.and_then(|p| vc.layer(p)).map(|p| ctx.world_matrix(p)).unwrap_or(Mat4::IDENTITY);
        let want = parent.inverse().unwrap_or(Mat4::IDENTITY).apply(vec3(o.at[0] + dx, o.at[1] + dy, o.at[2]));
        let (ox, oy) = (want.x - o.local[0], want.y - o.local[1]);
        // The overridden parents' scales already apply to this layer.
        let (mut inherited, mut cur, mut guard) = (1.0f64, l.parent, 0);
        while let Some(p) = cur.filter(|_| guard < 64) {
            guard += 1;
            inherited *= own.get(&p).copied().unwrap_or(1.0);
            cur = vc.layer(p).and_then(|x| x.parent);
        }
        let f = if inherited.abs() > 1e-9 { k / 100.0 / inherited } else { k / 100.0 };
        own.insert(o.layer, f);
        values.extend([(o.controls[0], ox), (o.controls[1], oy), (o.controls[2], f * 100.0)]);
        // This layer's place in the version, for the layers under it.
        let lt = l.layer_time(t);
        if let Some(tr) = vc.layer_mut(o.layer).and_then(|l| l.transform_mut()) {
            let mut fix = |id: &str, g: &dyn Fn(Value) -> Value| {
                if let Some(p) = tr.get_mut(id) {
                    let v = p.value_at(lt);
                    p.keys.clear();
                    p.value = g(v);
                }
            };
            if tr_has(&l, "positionX") {
                fix("positionX", &|v| Value::Scalar(v.as_f64() + ox));
                fix("positionY", &|v| Value::Scalar(v.as_f64() + oy));
            } else {
                fix("position", &|v| shifted(&v, ox, oy));
            }
            fix("scale", &|v| match v {
                Value::Vec2(a) => Value::Vec2([a[0] * f, a[1] * f]),
                Value::Vec3(a) => Value::Vec3([a[0] * f, a[1] * f, a[2] * f]),
                other => other,
            });
        }
    }
    values
}

fn tr_has(l: &Layer, id: &str) -> bool {
    l.transform().is_some_and(|t| t.get(id).is_some())
}

/// The master's cameras, lights and environment layers, with their parents (in stack order).
fn rig(comp: &Comp) -> Vec<LayerId> {
    let mut want: HashSet<LayerId> = HashSet::new();
    for l in comp.layers.iter().filter(|l| l.is_camera() || l.is_light() || l.environment || l.environment_background) {
        let mut cur = Some(l.id);
        let mut guard = 0;
        while let Some(id) = cur {
            guard += 1;
            if guard > 64 || !want.insert(id) {
                break;
            }
            cur = comp.layer(id).and_then(|x| x.parent);
        }
    }
    comp.layers.iter().filter(|l| want.contains(&l.id)).map(|l| l.id).collect()
}

/// `v` moved by `(dx, dy)`.
fn shifted(v: &Value, dx: f64, dy: f64) -> Value {
    match v {
        Value::Vec2(a) => Value::Vec2([a[0] + dx, a[1] + dy]),
        Value::Vec3(a) => Value::Vec3([a[0] + dx, a[1] + dy, a[2]]),
        other => other.clone(),
    }
}

/// A version's linked copy of master layer `l`: new ids, every Transform / Options property an
/// expression on the master's (a root layer's Position and Point of Interest moved by `(dx, dy)`,
/// its own values too, so it stays aimed with expressions off). A parent that isn't a camera or
/// light is hidden (it only carries its children).
fn linked_copy(project: &mut Project, master_name: &str, l: &Layer, root: bool, (dx, dy): (f64, f64)) -> Layer {
    let mut c = l.clone();
    c.id = LayerId(project.alloc());
    // The master property each leaf links to, by match path (portable between the copies).
    let mut paths: Vec<(Uid, String)> = vec![];
    for g in LINKED {
        if let Some(sub) = l.props.sub(g) {
            sub.walk("", &mut |_, p| {
                if !p.static_only
                    && !matches!(p.value, Value::Layer(_))
                    && let Some(path) = l.props.match_path_of(p.uid)
                {
                    paths.push((p.uid, path));
                }
            });
        }
    }
    let old = essential::uids_in_order(&l.props);
    let mut next = project.next_id;
    c.props.reassign_uids(&mut next);
    project.next_id = next + 1;
    let map: HashMap<Uid, Uid> = old.into_iter().zip(essential::uids_in_order(&c.props)).collect();
    let src = format!("comp({}).layer({})", quote(master_name), quote(&l.name));
    for (uid, path) in paths {
        if path.contains('#') {
            continue;
        }
        let Some(p) = map.get(&uid).and_then(|u| c.props.find_mut(*u)) else { continue };
        let reference: String = std::iter::once(src.clone()).chain(path.split('/').map(|s| format!("({})", quote(s)))).collect();
        let moved = root && matches!(p.match_id.as_str(), "position" | "poi" | "positionX" | "positionY");
        let text = match (moved, p.match_id.as_str(), &p.value) {
            (false, ..) => reference,
            (true, "positionX", _) => format!("{reference} + {}", num(dx)),
            (true, "positionY", _) => format!("{reference} + {}", num(dy)),
            (true, _, Value::Vec2(_)) => format!("{reference} + [{}, {}]", num(dx), num(dy)),
            (true, ..) => format!("{reference} + [{}, {}, 0]", num(dx), num(dy)),
        };
        if moved {
            let (ddx, ddy) = match p.match_id.as_str() {
                "positionX" => (dx, 0.0),
                "positionY" => (0.0, dy),
                _ => (dx, dy),
            };
            let one = |v: &Value| match v {
                Value::Scalar(x) => Value::Scalar(x + ddx + ddy),
                v => shifted(v, ddx, ddy),
            };
            p.value = one(&p.value);
            for k in &mut p.keys {
                k.value = one(&k.value);
            }
        }
        p.expr = Some(Expression { text, enabled: true });
    }
    c.track_matte = None;
    c.markers_locked = false;
    if !(l.is_camera() || l.is_light() || l.environment || l.environment_background) {
        c.switches.video = false;
        c.switches.audio = false;
    }
    c
}

/// Make the versions `specs` of `master`, with `roles` for its layers (missing ones: shared).
/// Every edit is to `project`; on an error the caller drops it.
pub fn make(project: &mut Project, master: ItemId, specs: &[VersionSpec], roles: &[(LayerId, Role)]) -> Result<Made, String> {
    let m = project.comp(master).ok_or("no such composition")?.clone();
    if specs.is_empty() {
        return Err("no version to make".into());
    }
    let master_item = project.item(master).ok_or("no such composition")?.clone();
    // Overrides first: the controls null, its sliders, the layers' expressions, the EG controls.
    let wanted: Vec<(LayerId, Role)> = roles.iter().copied().filter(|(_, r)| *r != Role::Shared).collect();
    for (lid, _) in &wanted {
        let l = m.layer(*lid).ok_or_else(|| format!("no layer {} in the master", lid.0))?;
        if l.switches.locked {
            return Err(format!("`{}` is locked", l.name));
        }
    }
    let mut overrides = vec![];
    if !wanted.is_empty() {
        let null = controls_null(project, master)?;
        for (lid, role) in &wanted {
            overrides.push(set_up_override(project, master, null, *lid, *role)?);
        }
    }
    // The cameras and lights each version links to.
    let m = project.comp(master).ok_or("no such composition")?.clone();
    let rig_ids = rig(&m);
    // The copies read the master and their layer by name: a name that
    // isn't unique would link to another comp or layer.
    if !rig_ids.is_empty() {
        let comps = project.items.values().filter(|i| matches!(i.kind, ItemKind::Comp(_)) && i.name == master_item.name).count();
        if comps > 1 {
            return Err(format!(
                "{comps} compositions are named `{}`: rename the others (the versions' cameras and lights link to it by name)",
                master_item.name
            ));
        }
        if let Some(l) = rig_ids.iter().filter_map(|id| m.layer(*id)).find(|l| m.layer_by_name(&l.name).map(|x| x.id) != Some(l.id)) {
            return Err(format!("two layers are named `{}`: rename one (the versions' cameras and lights link to theirs by name)", l.name));
        }
    }
    let three_d = m.layers.iter().any(|l| l.switches.three_d && l.has_video());
    let has_camera = m.layers.iter().any(Layer::is_camera);
    let mut made = Made { overrides: wanted.iter().map(|(l, _)| *l).collect(), ..Default::default() };
    let mut nesting: Vec<(ItemId, LayerId, (u32, u32))> = vec![];
    for spec in specs {
        let mut v = m.clone();
        v.width = spec.width.max(1);
        v.height = spec.height.max(1);
        v.layers = Layers::default();
        v.essential = None;
        v.captions = None;
        // A version is a sequence, its tracks made from its stack below.
        let layout = v.edit.take().map_or_else(Default::default, |e| edit_sequence::nested_layout(&e, &[]));
        v.guides.clear();
        let (dx, dy) = ((v.width as f64 - m.width as f64) / 2.0, (v.height as f64 - m.height as f64) / 2.0);
        let mut nest = build::layer(project, &v, &master_item.name, LayerSource::Comp { item: master }, (m.width, m.height), Some(m.duration));
        nest.switches.collapse = true;
        nest.comment = format!("{NEST_MARK}{}", master_item.name);
        let nest_id = nest.id;
        let mut layers = vec![];
        if three_d && !has_camera {
            // The master's default camera (its zoom, at its centre), in the version's frame.
            let mut cam = build::layer(project, &m, "Camera", LayerSource::Camera, (m.width, m.height), Some(m.duration));
            if let Some(tr) = cam.transform_mut() {
                for k in ["position", "poi"] {
                    if let Some(p) = tr.get_mut(k) {
                        p.value = shifted(&p.value, dx, dy);
                    }
                }
            }
            layers.push(cam);
        }
        let in_rig: HashSet<LayerId> = rig_ids.iter().copied().collect();
        let mut ids: HashMap<LayerId, LayerId> = HashMap::new();
        let mut copies = vec![];
        for id in &rig_ids {
            let Some(l) = m.layer(*id) else { continue };
            let root = !l.parent.is_some_and(|p| in_rig.contains(&p));
            let c = linked_copy(project, &master_item.name, l, root, (dx, dy));
            ids.insert(l.id, c.id);
            copies.push(c);
        }
        for c in &mut copies {
            c.parent = c.parent.and_then(|p| ids.get(&p).copied());
            // An Environment light's Source names a master layer: its copy here, else none.
            c.props.walk_mut(&mut |p| {
                if let Value::Layer(Some(id)) = p.value {
                    p.value = Value::Layer(ids.get(&LayerId(id)).map(|l| l.0));
                }
            });
        }
        made.linked = copies.len();
        layers.extend(copies);
        layers.push(nest);
        for l in layers {
            v.layers.push(l);
        }
        edit_sequence::adopt_comp(project, &mut v, layout);
        let vid = project.add_item(&spec.name, master_item.label, master_item.parent, ItemKind::Comp(Arc::new(v)));
        made.comps.push(vid);
        nesting.push((vid, nest_id, (spec.width.max(1), spec.height.max(1))));
    }
    // The nesting layers' Essential Properties, then each version's own values on them.
    let before = project.clone();
    essential::sync_project(&before, project);
    for (vid, nest_id, size) in nesting {
        let values = version_values(project, master, &m, &overrides, size);
        let l = project.comp_mut(vid).and_then(|c| c.layer_mut(nest_id)).ok_or("a version's nesting layer is gone")?;
        let g = l.props.sub_mut(essential::GROUP).ok_or("the version has no Essential Properties")?;
        let mut set: Vec<Uid> = vec![];
        g.walk_mut(&mut |p| {
            if let Some((_, v)) = essential::control_of(&p.match_id).and_then(|c| values.iter().find(|(id, _)| *id == c)) {
                p.value = Value::Scalar(*v);
                p.keys.clear();
                set.push(p.uid);
            }
        });
        if let GroupKind::Essential { overridden } = &mut g.kind {
            for u in set {
                if !overridden.contains(&u) {
                    overridden.push(u);
                }
            }
        }
    }
    Ok(made)
}

/// The versions' linked cameras and lights read the master by its name and
/// theirs (`comp("Ad").layer("Light 1")(…)`): after an edit that renamed the master or one of
/// its layers, the links are rewritten (they would read nothing and keep their values silently).
/// The copy of a renamed layer takes the new name too. Called by the engine after every edit.
pub fn follow_renames(before: &Project, after: &mut Project) {
    follow_names(before, after);
    follow_controls(before, after);
    sync_rig(before, after);
}

fn follow_names(before: &Project, after: &mut Project) {
    let mut comps: Vec<(ItemId, String, String)> = vec![];
    let mut layers: Vec<(ItemId, String, String)> = vec![];
    for (id, it) in &after.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        let Some(old) = before.items.get(id) else { continue };
        let ItemKind::Comp(oc) = &old.kind else { continue };
        if old.name != it.name {
            comps.push((*id, old.name.clone(), it.name.clone()));
        }
        if !Arc::ptr_eq(c, oc) {
            for l in c.layers.iter() {
                if let Some(ol) = oc.layer(l.id)
                    && ol.name != l.name
                {
                    layers.push((*id, ol.name.clone(), l.name.clone()));
                }
            }
        }
    }
    if comps.is_empty() && layers.is_empty() {
        return;
    }
    // (version, old prefix, new prefix, the copy's rename)
    let mut rewrites: Vec<(ItemId, String, String, Option<(String, String)>)> = vec![];
    for (m, old, new) in &comps {
        for v in versions_of(after, *m) {
            rewrites.push((v, format!("comp({}).layer(", quote(old)), format!("comp({}).layer(", quote(new)), None));
        }
    }
    for (m, old, new) in &layers {
        let Some(name) = after.item(*m).map(|i| i.name.clone()) else { continue };
        let at = |n: &str| format!("comp({}).layer({})(", quote(&name), quote(n));
        for v in versions_of(after, *m) {
            rewrites.push((v, at(old), at(new), Some((old.clone(), new.clone()))));
        }
    }
    for (v, from, to, rename) in rewrites {
        let links = |l: &Layer| {
            let mut hit = false;
            l.props.walk("", &mut |_, p| hit |= p.expr.as_ref().is_some_and(|e| e.text.starts_with(&from)));
            hit
        };
        if !after.comp(v).is_some_and(|c| c.layers.iter().any(links)) {
            continue;
        }
        let Some(c) = after.comp_mut(v) else { continue };
        for l in c.layers.iter_mut_where(links) {
            l.props.walk_mut(&mut |p| {
                if let Some(e) = &mut p.expr
                    && let Some(rest) = e.text.strip_prefix(&from)
                {
                    e.text = format!("{to}{rest}");
                }
            });
            if let Some((old, new)) = &rename
                && l.name == *old
            {
                l.name = new.clone();
            }
        }
    }
}

/// The master's overridden layers read the controls null and its sliders by name
/// (`thisComp.layer("Version Controls").effect("Logo X")(…)`): after an edit that renamed the null
/// or one of its sliders, those expressions are rewritten (they would error and every version would
/// show the master's placement).
fn follow_controls(before: &Project, after: &mut Project) {
    let slider_names = |l: &Layer| -> Vec<(Uid, String)> {
        l.effects().map(|e| e.groups().filter_map(|g| g.get("slider").map(|p| (p.uid, g.name.clone()))).collect()).unwrap_or_default()
    };
    // (comp, the null's old name, the text swaps)
    let mut work: Vec<(ItemId, String, Vec<(String, String)>)> = vec![];
    for (id, it) in &after.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        let Some(old) = before.items.get(id) else { continue };
        let ItemKind::Comp(oc) = &old.kind else { continue };
        if Arc::ptr_eq(c, oc) {
            continue;
        }
        // Only Make Versions' own null: a user's null and their expressions
        // are theirs.
        let Some(nid) = our_null(oc) else { continue };
        let (Some(ol), Some(l)) = (oc.layer(nid), c.layer(nid)) else { continue };
        let mut swaps: Vec<(String, String)> = vec![];
        if ol.name != l.name {
            let (o, n) = (quote(&ol.name), quote(&l.name));
            swaps.push((format!("thisComp.layer({o}).effect("), format!("thisComp.layer({n}).effect(")));
        }
        let was = slider_names(ol);
        for (uid, name) in slider_names(l) {
            if let Some((_, o)) = was.iter().find(|(u, n)| *u == uid && *n != name) {
                let at = format!("thisComp.layer({}).effect(", quote(&l.name));
                swaps.push((format!("{at}{})", quote(o)), format!("{at}{})", quote(&name))));
            }
        }
        if !swaps.is_empty() {
            work.push((*id, ol.name.clone(), swaps));
        }
    }
    for (id, old, swaps) in work {
        // Only the expressions Make Versions wrote, reading that null.
        let ours = |e: &Expression| version_expr(&e.text).is_some_and(|n| n == old);
        let hits = |l: &Layer| {
            let mut hit = false;
            l.props.walk("", &mut |_, p| hit |= p.expr.as_ref().is_some_and(ours));
            hit
        };
        let Some(c) = after.comp_mut(id) else { continue };
        for l in c.layers.iter_mut_where(hits) {
            l.props.walk_mut(&mut |p| {
                if let Some(e) = &mut p.expr
                    && ours(e)
                {
                    for (from, to) in &swaps {
                        e.text = e.text.replace(from.as_str(), to);
                    }
                }
            });
        }
    }
}

/// Whether version layer `l` is the linked copy of master layer `ml`: of its
/// kind, and every link it has reads that layer (so a copy the user renamed is still found).
fn copy_of(l: &Layer, master_name: &str, ml: &Layer) -> bool {
    if std::mem::discriminant(&l.source) != std::mem::discriminant(&ml.source) {
        return false;
    }
    let at = format!("comp({}).layer({})(", quote(master_name), quote(&ml.name));
    let (mut all, mut hits) = (0usize, 0usize);
    for g in LINKED {
        if let Some(sub) = l.props.sub(g) {
            sub.walk("", &mut |_, p| {
                if let Some(e) = &p.expr {
                    all += 1;
                    hits += usize::from(e.text.starts_with(&at));
                }
            });
        }
    }
    hits > 0 && hits == all
}

/// A layer's `Value::Layer` properties (an Environment light's Source) by match path.
fn layer_refs(l: &Layer) -> Vec<(String, Option<u64>)> {
    let mut out = vec![];
    l.props.walk("", &mut |_, p| {
        if let Value::Layer(v) = p.value
            && let Some(path) = l.props.match_path_of(p.uid)
        {
            out.push((path, v));
        }
    });
    out
}

/// A version holds linked copies of the master's cameras, lights and environment
/// layers (and their parents): an edit that added a rig layer to a master gives every version a
/// copy (with the version's offset), one that removed one takes its copies away, and one that
/// moved a rig layer to another parent makes its copy again (under that parent's copy). A new copy sits under the copy of the rig layer above it in the master, else on
/// top, so the master's topmost camera is the versions' camera too.
fn sync_rig(before: &Project, after: &mut Project) {
    // The rig layers with their parents, so a layer joining or leaving the rig, or moving to
    // another parent, is seen.
    let shape = |c: &Comp| {
        let mut v: Vec<(LayerId, Option<LayerId>, Vec<(String, Option<u64>)>)> =
            rig(c).into_iter().map(|id| (id, c.layer(id).and_then(|l| l.parent), c.layer(id).map(layer_refs).unwrap_or_default())).collect();
        v.sort_by_key(|x| x.0);
        v
    };
    let mut work: Vec<(ItemId, Arc<Comp>, Arc<Comp>)> = vec![];
    for (id, it) in &after.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        let Some(old) = before.items.get(id) else { continue };
        let ItemKind::Comp(oc) = &old.kind else { continue };
        if Arc::ptr_eq(c, oc) {
            continue;
        }
        if shape(c) != shape(oc) {
            work.push((*id, oc.clone(), c.clone()));
        }
    }
    for (master, old, new) in work {
        let Some(mname) = after.item(master).map(|i| i.name.clone()) else { continue };
        let (rb, ra) = (rig(&old), rig(&new));
        let in_rig: HashSet<LayerId> = ra.iter().copied().collect();
        let unique_comp = after.items.values().filter(|i| matches!(i.kind, ItemKind::Comp(_)) && i.name == mname).count() == 1;
        // The copies read the master and their layer by name: only one no other layer has.
        let can_copy = |l: &Layer| unique_comp && new.layer_by_name(&l.name).map(|x| x.id) == Some(l.id);
        let parent = |c: &Comp, id: LayerId| c.layer(id).and_then(|l| l.parent);
        let moved: HashSet<LayerId> =
            ra.iter().copied().filter(|id| rb.contains(id) && parent(&old, *id) != parent(&new, *id) && new.layer(*id).is_some_and(can_copy)).collect();
        // The copies that go: of a layer that left the rig (deleted, or no longer a parent of one)
        // or moved, by its current name (`follow_names` has rewritten the links of a renamed one).
        let gone: Vec<Layer> =
            rb.iter().filter(|id| !in_rig.contains(id) || moved.contains(id)).filter_map(|id| new.layer(*id).or_else(|| old.layer(*id))).cloned().collect();
        let kept = |l: &Layer| !gone.iter().any(|g| copy_of(l, &mname, g));
        for v in versions_of(after, master) {
            let Some(vc) = after.comp(v) else { continue };
            let (dx, dy) = ((vc.width as f64 - new.width as f64) / 2.0, (vc.height as f64 - new.height as f64) / 2.0);
            // The copy of every rig layer that keeps one (a copy the user deleted isn't made again).
            let mut ids: HashMap<LayerId, LayerId> = HashMap::new();
            for id in ra.iter().filter(|id| !moved.contains(id)) {
                if let Some(l) = new.layer(*id)
                    && let Some(c) = vc.layers.iter().find(|c| kept(c) && copy_of(c, &mname, l))
                {
                    ids.insert(*id, c.id);
                }
            }
            let todo: Vec<LayerId> = ra.iter().copied().filter(|id| (!rb.contains(id) || moved.contains(id)) && !ids.contains_key(id)).collect();
            let mut copies = vec![];
            for id in todo {
                let Some(l) = new.layer(id).filter(|l| can_copy(l)) else { continue };
                let root = !l.parent.is_some_and(|p| in_rig.contains(&p));
                let c = linked_copy(after, &mname, l, root, (dx, dy));
                ids.insert(id, c.id);
                copies.push((id, c));
            }
            for (_, c) in &mut copies {
                // An Environment light's Source names a master layer: its copy here, else none.
                c.props.walk_mut(&mut |p| {
                    if let Value::Layer(Some(id)) = p.value {
                        p.value = Value::Layer(ids.get(&LayerId(id)).map(|l| l.0));
                    }
                });
            }
            let Some(vc) = after.comp_mut(v) else { continue };
            vc.layers.retain(kept);
            for (id, c) in copies {
                let k = ra.iter().position(|x| *x == id).unwrap_or(0);
                let above = ra.get(..k).unwrap_or_default().iter().rev().find_map(|x| ids.get(x).and_then(|cid| vc.layers.iter().position(|l| l.id == *cid)));
                vc.layers.insert(above.map_or(0, |i| i + 1), c);
            }
            // Every copy (kept or new) takes its master layer's current Source (a
            // `Value::Layer` property) through `ids`: none when the target has no copy.
            for (mid, cid) in &ids {
                let Some(ml) = new.layer(*mid) else { continue };
                let refs = layer_refs(ml);
                let Some(c) = vc.layer_mut(*cid) else { continue };
                let mut at: Vec<(Uid, String)> = vec![];
                c.props.walk("", &mut |_, p| {
                    if matches!(p.value, Value::Layer(_))
                        && let Some(path) = c.props.match_path_of(p.uid)
                    {
                        at.push((p.uid, path));
                    }
                });
                for (uid, path) in at {
                    let Some((_, target)) = refs.iter().find(|(r, _)| *r == path) else { continue };
                    let target = target.and_then(|t| ids.get(&LayerId(t)).map(|l| l.0));
                    if let Some(p) = c.props.find_mut(uid) {
                        p.value = Value::Layer(target);
                    }
                }
            }
            // Every copy hangs under its master parent's copy (a rebuilt one has a new id).
            for (mid, cid) in &ids {
                let p = new.layer(*mid).and_then(|l| l.parent).and_then(|p| ids.get(&p).copied());
                if let Some(c) = vc.layer_mut(*cid) {
                    c.parent = p;
                }
            }
        }
    }
}
