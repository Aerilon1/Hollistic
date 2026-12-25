//! Camera and light rigs: Layer ▸ Camera ▸ Create Orbit Null, Layer ▸ Light ▸ Control Light with
//! Camera. (the stereo rig, cameras / lights from 3D models and the environment light
//! background layer are gone.)

use effectcraft_geom::Vec3;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::build;
use effectcraft_project::{AutoOrient, Comp, ItemId, Layer, LayerId, LayerSource, Project};
use effectcraft_render::EvalCtx;
use effectcraft_render::three_d::camera::{self, layer_frame};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, comp_id, has_comp, resolve_layer};
use crate::{EngineError, Result, Session, cmd};

fn arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// Set a property's static value (clears its keyframes and expression).
fn set(l: &mut Layer, path: &str, v: KV) {
    if let Some(pr) = l.props.prop_mut(path) {
        pr.value = v;
        pr.keys.clear();
        pr.expr = None;
    }
}

/// What evaluation needs from the session (cloned so edits can evaluate their own project).
struct Env {
    time: effectcraft_time::Tick,
    expr: Option<std::sync::Arc<dyn effectcraft_render::ExprHost>>,
    footage: std::sync::Arc<dyn effectcraft_render::FootageSource>,
}

impl Env {
    fn of(s: &Session, cid: ItemId) -> Env {
        Env { time: s.time_of(cid), expr: s.expr.clone(), footage: s.footage.clone() }
    }
    /// The evaluation context of `comp` in `proj` at the session's current time.
    fn ctx<'a>(&'a self, proj: &'a Project, cid: ItemId, comp: &'a Comp) -> EvalCtx<'a> {
        EvalCtx {
            project: proj,
            comp_id: cid,
            comp,
            time: self.time,
            expr: self.expr.as_deref(),
            footage: Some(self.footage.as_ref()),
            property_overrides: &[],
            media_overrides: &[],
            reads: None,
        }
    }
}

/// The camera a rig command acts on: `layer`, else a selected camera, else the active camera.
fn camera_p(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<LayerId> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let id = match p.get("layer").or_else(|| p.get("camera")) {
        Some(v) => resolve_layer(comp, v).ok_or_else(|| bad(cmd, "no such layer"))?,
        None => s
            .state
            .selected_layers
            .iter()
            .copied()
            .find(|id| comp.layer(*id).is_some_and(Layer::is_camera))
            .or_else(|| comp.active_camera(s.time_of(cid)).map(|l| l.id))
            .ok_or_else(|| bad(cmd, "the composition has no camera (Clip ▸ New ▸ Camera)"))?,
    };
    if !comp.layer(id).is_some_and(Layer::is_camera) {
        return Err(bad(cmd, "the layer is not a camera"));
    }
    Ok(id)
}

/// Distance from a camera to what it looks at: its point of interest (two-node), else its zoom.
fn focus_distance(ctx: &EvalCtx, cam: &Layer) -> f64 {
    let st = camera::layer_camera(ctx, cam);
    if camera::is_two_node(cam)
        && let Some(tr) = cam.transform()
    {
        let poi = Vec3::from(ctx.v3(cam, tr, "poi", [0.0; 3]));
        let poi = camera::parent_world(ctx, cam).apply(poi);
        return (poi - st.eye).length().max(1.0);
    }
    st.zoom
}

// ---------------------------------------------------------------- orbit null

/// Create Orbit Null: a 3D null at the camera's point of interest becomes the camera's parent,
/// so rotating the null orbits the camera around what it looks at.
fn orbit_null(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "camera.orbitNull";
    let cid = comp_id(s, p)?;
    let cam_id = camera_p(s, p, cid, cmd)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let cam = comp.layer(cam_id).cloned().ok_or(EngineError::NoComp)?;
    if cam.parent.is_some() {
        return Err(bad(cmd, format!("`{}` already has a parent", cam.name)));
    }
    let env = Env::of(s, cid);
    let ctx = env.ctx(&s.project, cid, &comp);
    let (eye, fwd, _) = layer_frame(&ctx, &cam);
    let target = eye + fwd * focus_distance(&ctx, &cam);
    let name = comp.unique_layer_name(&format!("{} Orbit Null", cam.name));
    let r = s.edit("Create Orbit Null", None, |proj, st| {
        let mut null = build::layer(proj, &comp, &name, LayerSource::Null, (comp.width, comp.height), None);
        null.switches.three_d = true;
        null.switches.video = true;
        set(&mut null, "transform/position", KV::Vec3(arr(target)));
        // World → null space (a translated, unrotated, unscaled null: p − P + anchor).
        let anchor = Vec3::from(null.props.prop("transform/anchor").map(|a| a.value.as_vec3()).unwrap_or([0.0; 3]));
        let to_null = |v: [f64; 3]| arr(Vec3::from(v) - target + anchor);
        let nid = null.id;
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let at = c.layers.iter().position(|l| l.id == cam_id).unwrap_or(0);
        c.layers.insert(at, null);
        let l = c.layer_mut(cam_id).ok_or(EngineError::NoComp)?;
        l.parent = Some(nid);
        for path in ["transform/position", "transform/poi"] {
            if let Some(pr) = l.props.prop_mut(path) {
                pr.value = KV::Vec3(to_null(pr.value.as_vec3()));
                for k in &mut pr.keys {
                    k.value = KV::Vec3(to_null(k.value.as_vec3()));
                }
            }
        }
        st.selected_layers = vec![nid];
        Ok(json!({"null": nid.0, "camera": cam_id.0, "position": arr(target)}))
    })?;
    Ok(r)
}

// ---------------------------------------------------------------- control light with camera

/// Control Light with Camera: the light rides on the camera (parented at the camera's eye,
/// shining where it looks). Again (or `on: false`) releases it where it is.
fn control_light(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "light.controlWithCamera";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let lights: Vec<LayerId> = match p.get("layers").or_else(|| p.get("layer")) {
        Some(Value::Array(a)) => a.iter().filter_map(|v| resolve_layer(&comp, v)).collect(),
        Some(v) => resolve_layer(&comp, v).into_iter().collect(),
        None => s.state.selected_layers.iter().copied().filter(|id| comp.layer(*id).is_some_and(Layer::is_light)).collect(),
    };
    if lights.is_empty() || lights.iter().any(|id| !comp.layer(*id).is_some_and(Layer::is_light)) {
        return Err(bad(cmd, "select a light layer"));
    }
    let cam_id = match p.get("camera") {
        Some(v) => resolve_layer(&comp, v).filter(|id| comp.layer(*id).is_some_and(Layer::is_camera)).ok_or_else(|| bad(cmd, "no such camera"))?,
        None => comp.active_camera(s.time_of(cid)).map(|l| l.id).ok_or_else(|| bad(cmd, "the composition has no camera (Clip ▸ New ▸ Camera)"))?,
    };
    let on = b_p(p, "on").unwrap_or_else(|| comp.layer(lights[0]).is_none_or(|l| l.parent != Some(cam_id)));
    let env = Env::of(s, cid);
    let ctx = env.ctx(&s.project, cid, &comp);
    // Released lights keep their current world placement.
    let frames: Vec<(LayerId, Vec3, Vec3)> = lights
        .iter()
        .filter_map(|id| comp.layer(*id))
        .map(|l| {
            let (e, f, _) = layer_frame(&ctx, l);
            (l.id, e, f)
        })
        .collect();
    let (w, h) = (comp.width as f64, comp.height as f64);
    s.edit(if on { "Control Light with Camera" } else { "Release Light from Camera" }, None, |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for (id, e, f) in &frames {
            let l = c.layer_mut(*id).ok_or(EngineError::NoComp)?;
            if on {
                l.parent = Some(cam_id);
                set(l, "transform/position", KV::Vec3([0.0; 3]));
                set(l, "transform/poi", KV::Vec3([0.0, 0.0, 1000.0]));
                set(l, "transform/orientation", KV::Vec3([0.0; 3]));
                for k in ["transform/rotationX", "transform/rotationY", "transform/rotation"] {
                    set(l, k, KV::Scalar(0.0));
                }
                l.auto_orient = AutoOrient::Off;
            } else if l.parent == Some(cam_id) {
                l.parent = None;
                set(l, "transform/position", KV::Vec3(arr(*e)));
                set(l, "transform/poi", KV::Vec3(arr(*e + *f * w.max(h))));
                if l.transform().is_some_and(|t| t.get("poi").is_some()) {
                    l.auto_orient = AutoOrient::TowardsPointOfInterest;
                }
            }
        }
        Ok(())
    })?;
    Ok(json!({"controlled": on, "camera": cam_id.0, "lights": lights.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("camera.orbitNull", "Create Orbit Helper", ["Clip", "3D"], None, "{comp?, layer?: camera (default selected/active)}", has_comp, orbit_null),
        cmd!(
            "light.controlWithCamera",
            "Control Light with Camera",
            ["Clip", "3D"],
            None,
            "{comp?, layers?: lights (default selected), camera? (default active), on?: bool (default toggle)}",
            has_comp,
            control_light
        ),
    ]
}
