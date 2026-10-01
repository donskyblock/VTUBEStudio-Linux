//! Loads glTF/VRM avatar files into a renderer-agnostic CPU-side representation
//! (`LoadedModel`), and provides a procedural placeholder avatar for when nothing is loaded.
//!
//! Real skeletal posing is supported: `LoadedModel::skeleton` retains the glTF node hierarchy,
//! per-primitive skin joint node indices, and inverse bind matrices, plus a VRM humanoid bone
//! name -> node index mapping (a practical ~17-bone subset, not the full VRM spine/finger list).
//! Any tracking source (face, webcam body pose, VR trackers) can drive it by producing an
//! `AvatarPose` (bone -> rotation delta from bind pose) and calling
//! `Skeleton::compute_global_transforms` - the renderer turns that into per-primitive joint
//! matrices. Models with no humanoid mapping (plain glTF, the placeholder) simply have an empty
//! `Skeleton`, so posing is a no-op and they render in bind pose exactly as before.

use anyhow::{anyhow, Context, Result};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

/// One GPU-ready vertex. `joints`/`weights` default to joint 0 with full weight for
/// unskinned geometry, so the same vertex-shader skinning path works for every primitive.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct Primitive {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub texture_index: usize,
    /// World-space transform baked from the glTF node hierarchy (mesh-node global transform, in
    /// bind pose). Only meaningful for unskinned primitives - per glTF convention, a skinned
    /// mesh's vertex positions come entirely from its joint matrices, so this is ignored for
    /// those (see `skin_joints`).
    pub node_transform: Mat4,
    /// Global node index (into `LoadedModel::skeleton`'s node table) for each local joint slot
    /// referenced by `Vertex::joints`, in `skin.joints()` order. Empty for unskinned primitives.
    pub skin_joints: Vec<usize>,
    /// Inverse bind matrix for each entry in `skin_joints`, same order/length.
    pub inverse_bind: Vec<Mat4>,
    /// glTF mesh index this primitive came from. VRM expression bindings reference a mesh (VRM
    /// 0.x) or a node with a mesh attached (VRM 1.0) plus a morph target index that applies
    /// identically to every primitive of that mesh - this is how `extract_expressions` maps a
    /// binding back to the primitives it affects.
    pub mesh_index: usize,
    /// Per-morph-target position deltas, one entry per glTF morph target, each the same length
    /// and order as `vertices`. Empty if this primitive has no morph targets.
    pub morph_targets: Vec<MorphTarget>,
}

/// One glTF morph target's per-vertex position offsets (added to the base bind-pose position,
/// scaled by weight - see `LoadedModel::expressions`). Normal deltas aren't tracked: skipping
/// them means morphed faces don't re-shade quite as accurately, a minor rough edge next to
/// getting positions - the visible part of "does the mouth move" - right first.
#[derive(Clone)]
pub struct MorphTarget {
    pub position_deltas: Vec<[f32; 3]>,
}

/// One (primitive, morph target) pair driven by a named expression, with the bind's own weight
/// already normalized to a 0-1 fraction (VRM 0.x binds are authored as a 0-100 percentage; VRM
/// 1.0 binds are already 0-1). The final per-vertex contribution when applying expression weight
/// `w` is `w * weight * morph_targets[morph_target_index].position_deltas[i]`.
#[derive(Clone, Copy)]
pub struct MorphBinding {
    pub primitive_index: usize,
    pub morph_target_index: usize,
    pub weight: f32,
}

impl Primitive {
    pub fn is_skinned(&self) -> bool {
        !self.skin_joints.is_empty()
    }
}

pub enum ModelSource {
    Vrm0,
    Vrm1,
    PlainGltf,
    Placeholder,
}

/// The practical subset of VRM's humanoid bones that tracking sources can drive. VRM's full
/// spec has ~55 bones (fingers, extra spine segments, etc.) - this covers what's useful for
/// face/body/VR-tracker driven posing without the long tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HumanoidBone {
    Hips,
    Spine,
    Chest,
    Neck,
    Head,
    LeftUpperArm,
    LeftLowerArm,
    LeftHand,
    RightUpperArm,
    RightLowerArm,
    RightHand,
    LeftUpperLeg,
    LeftLowerLeg,
    LeftFoot,
    RightUpperLeg,
    RightLowerLeg,
    RightFoot,
    LeftEye,
    RightEye,
    /// VRM's `leftEar`/`rightEar` humanoid bones. Most avatars don't model them, but where they
    /// exist they're the natural place to drive "ears twitch with the head" - a small secondary
    /// motion that sells the body as alive far more than any static pose.
    LeftEar,
    RightEar,
}

impl HumanoidBone {
    /// Maps a VRM humanoid bone name (identical spelling in both VRM 0.x and VRM 1.0) to our
    /// enum. Returns `None` for bones outside the practical subset above (fingers, eyes, etc.)
    /// rather than erroring - those are simply never driven.
    pub fn from_vrm_name(name: &str) -> Option<Self> {
        Some(match name {
            "hips" => Self::Hips,
            "spine" => Self::Spine,
            "chest" => Self::Chest,
            "neck" => Self::Neck,
            "head" => Self::Head,
            "leftUpperArm" => Self::LeftUpperArm,
            "leftLowerArm" => Self::LeftLowerArm,
            "leftHand" => Self::LeftHand,
            "rightUpperArm" => Self::RightUpperArm,
            "rightLowerArm" => Self::RightLowerArm,
            "rightHand" => Self::RightHand,
            "leftUpperLeg" => Self::LeftUpperLeg,
            "leftLowerLeg" => Self::LeftLowerLeg,
            "leftFoot" => Self::LeftFoot,
            "rightUpperLeg" => Self::RightUpperLeg,
            "rightLowerLeg" => Self::RightLowerLeg,
            "rightFoot" => Self::RightFoot,
            "leftEye" => Self::LeftEye,
            "rightEye" => Self::RightEye,
            "leftEar" => Self::LeftEar,
            "rightEar" => Self::RightEar,
            _ => return None,
        })
    }
}

/// A tracking-driven pose: for each bone present, a rotation applied as a delta *on top of* the
/// model's bind-pose local rotation (`delta * bind_local_rotation`) - not an absolute rotation.
/// Bones with no entry stay in bind pose. This convention means tracking sources don't need to
/// know a model's bind pose at all, just "how far to turn this joint from wherever it starts."
#[derive(Clone, Default)]
pub struct AvatarPose {
    pub bones: HashMap<HumanoidBone, Quat>,
}

/// Hand-authored idle/preset poses, layered *underneath* any live tracking data (a tracking
/// source's per-bone entries always win - see the call site in `vts-app` where a preset's
/// `AvatarPose` is the starting value that tracking then overlays via `HashMap::insert`).
///
/// The rotations here were derived empirically against the bundled `assets/default_avatar.vrm`
/// (a VRoid-style export whose humanoid bones - and their parents, all the way up - all have
/// *identity* bind-pose local rotations, with the T-pose shape encoded purely by bone
/// translations). That property is what makes a rotation like "swing the world -X-pointing left
/// arm down to -Y" expressible as a single fixed delta at all: the delta is applied in the bone's
/// *parent's* local frame (see `AvatarPose`'s doc comment), so it only lines up with world axes
/// this cleanly because every ancestor up to the root also has zero rotation. A VRM-compliant
/// model with a differently-oriented rest pose may need different numbers here - same category of
/// per-model caveat as the existing head-yaw/eye-gaze ones elsewhere in this crate/`vts-app`, not
/// a guarantee.
///
/// Deliberately just plain bone->rotation data, not an editor: a future interactive
/// drag-the-bone-connectors pose tool could produce (or let a user save) more of these the exact
/// same way. Building that editor is out of scope here.
pub mod presets {
    use super::{AvatarPose, HumanoidBone, Skeleton};
    use glam::{Quat, Vec3};
    use std::collections::HashMap;

    /// How far to bias the "arms down" target back toward the bind-pose (sideways) direction -
    /// keeps a few degrees of outward abduction so the arm/sleeve stays visible past the torso's
    /// silhouette from the front, rather than a dead-straight arm rendering fully hidden behind
    /// it (matches the shoulder joint often sitting close to the spine). Also just reads as a
    /// more relaxed, less robotic stance than arms glued flat to the sides.
    const OUTWARD_BIAS: f32 = 0.12;

    /// Arms down by the sides - the default idle stance.
    ///
    /// Derives the rotation from each model's own bind-pose upper-arm direction (see
    /// `Skeleton::bind_child_direction`) instead of a hardcoded angle. An earlier version used a
    /// fixed `Quat::from_rotation_z(80deg)`, tuned by eye against the bundled sample model, whose
    /// every bind-pose bone rotation happens to be identity - applying that same fixed rotation to
    /// a real user-supplied VRM (which had non-trivial pitch/roll baked into nearly every
    /// spine/arm bone) threw both arms straight up overhead instead of down, confirmed visually.
    /// Deriving the delta from each model's own bind directions fixes that and generalizes to
    /// arbitrarily-rigged models. Only the upper-arm bones are touched (the lower arms are left at
    /// bind-pose rotation), so a straight T-pose arm simply swings at the shoulder to hang mostly
    /// straight down, rather than needing an elbow bend modeled.
    pub fn relaxed(skeleton: &Skeleton) -> AvatarPose {
        let mut bones = HashMap::new();
        if let Some(rot) = arm_toward(skeleton, HumanoidBone::LeftUpperArm, HumanoidBone::LeftLowerArm, Vec3::NEG_Y) {
            bones.insert(HumanoidBone::LeftUpperArm, rot);
        }
        if let Some(rot) = arm_toward(skeleton, HumanoidBone::RightUpperArm, HumanoidBone::RightLowerArm, Vec3::NEG_Y) {
            bones.insert(HumanoidBone::RightUpperArm, rot);
        }
        AvatarPose { bones }
    }

    /// Rotates `upper`'s bind-pose direction (toward `lower`) to point toward `target`, keeping a
    /// little of the original bind direction mixed in (see `OUTWARD_BIAS`) unless `target` is
    /// bind-direction-agnostic (e.g. straight up, for `hand_raised`) where a pure aim is correct.
    fn arm_toward(skeleton: &Skeleton, upper: HumanoidBone, lower: HumanoidBone, target: Vec3) -> Option<Quat> {
        let bind_dir = skeleton.bind_child_direction(upper, lower)?;
        let biased = (target + bind_dir * OUTWARD_BIAS).normalize();
        Some(Quat::from_rotation_arc(bind_dir, biased))
    }

    /// Raw bind pose (T-pose), unmodified - a reference/debug option.
    pub fn t_pose(_skeleton: &Skeleton) -> AvatarPose {
        AvatarPose::default()
    }

    /// Left arm relaxed at the side, right arm raised straight overhead.
    pub fn hand_raised(skeleton: &Skeleton) -> AvatarPose {
        let mut pose = relaxed(skeleton);

        let target_dir = Vec3::new(0.3, 00.95, 0.0).normalize(); // add: simply changed  it from a magic number esc deal to 

        if let Some(bind_dir) = skeleton.bind_child_direction(HumanoidBone::RightUpperArm, HumanoidBone::RightLowerArm) {
            pose.bones.insert(HumanoidBone::RightUpperArm, Quat::from_rotation_arc(bind_dir, target_dir));
        }
        pose
    }

    /// Every preset in display order, paired with a UI label. `vts-app` iterates this directly
    /// for its preset picker rather than hardcoding the list twice.
    pub const ALL: &[(&str, fn(&Skeleton) -> AvatarPose)] =
        &[("Relaxed", relaxed), ("T-Pose", t_pose), ("Hand Raised", hand_raised)];
}

#[derive(Clone, Copy)]
struct NodeInfo {
    parent: Option<usize>,
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
}

/// The glTF node hierarchy (bind-pose local transforms + parent links, indexed exactly like
/// `gltf::Document::nodes()`) plus the humanoid bone name -> node index mapping. Empty
/// (`is_empty() == true`) for models with no humanoid extension (plain glTF, the placeholder) -
/// posing such a model is always a no-op.
#[derive(Clone)]
pub struct Skeleton {
    nodes: Vec<NodeInfo>,
    pub humanoid_bones: HashMap<HumanoidBone, usize>,
}

impl Skeleton {
    fn empty() -> Self {
        Self { nodes: Vec::new(), humanoid_bones: HashMap::new() }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The bind-pose local rotation of a mapped humanoid bone, in its parent's local space -
    /// i.e. exactly the `n.rotation` that a pose delta for this bone would be pre-multiplied
    /// onto in `compute_global_transforms`. Useful for authoring pose presets empirically (render
    /// bind pose, inspect this, pick a delta, re-render) without needing to know a model's raw
    /// glTF node rotation ahead of time. `None` if the model doesn't map this bone.
    pub fn local_bind_rotation(&self, bone: HumanoidBone) -> Option<Quat> {
        self.humanoid_bones.get(&bone).map(|&node| self.nodes[node].rotation)
    }

    /// The bind-pose direction from `parent` to `child` (e.g. upper-arm to lower-arm), normalized,
    /// expressed in `parent`'s own local space (i.e. `child`'s node `translation` - a child's
    /// translation is defined relative to the space established by the parent's own rotation, so
    /// this is exactly "which way the parent bone visually points in bind pose").
    ///
    /// Different models rig the same conceptual bone with wildly different bind-pose local
    /// rotations (confirmed empirically: one real user-supplied VRM had non-trivial pitch/roll on
    /// nearly every spine/arm bone, vs. all-identity on the bundled sample) - a *hardcoded*
    /// rotation delta (e.g. "rotate 80 degrees around Z") that looks right on one model can look
    /// completely wrong on another (arms thrown overhead instead of down, observed on that same
    /// user model). Deriving pose deltas from each model's own actual bind-pose bone directions,
    /// like this, is what makes a preset pose portable across differently-rigged models.
    pub fn bind_child_direction(&self, parent: HumanoidBone, child: HumanoidBone) -> Option<Vec3> {
        let &parent_node = self.humanoid_bones.get(&parent)?;
        let &child_node = self.humanoid_bones.get(&child)?;
        if self.nodes[child_node].parent != Some(parent_node) {
            return None;
        }
        let dir = self.nodes[child_node].translation;
        (dir.length_squared() > 1e-8).then(|| dir.normalize())
    }

    /// The bind-pose GLOBAL (root-relative) rotation of `bone`'s *parent* node - i.e. exactly
    /// what `compute_global_transforms` would produce for the parent when nothing is posed.
    /// `Quat::IDENTITY` if `bone` isn't mapped or is a root bone with no parent.
    fn parent_bind_global_rotation(&self, bone: HumanoidBone) -> Quat {
        let Some(&node) = self.humanoid_bones.get(&bone) else { return Quat::IDENTITY };
        let Some(mut cur) = self.nodes[node].parent else { return Quat::IDENTITY };
        let mut chain = vec![cur];
        while let Some(parent) = self.nodes[cur].parent {
            chain.push(parent);
            cur = parent;
        }
        chain.iter().rev().fold(Quat::IDENTITY, |acc, &i| acc * self.nodes[i].rotation)
    }

    /// Converts a rotation delta expressed in world/camera space (e.g. a tracked head
    /// orientation, where "pitch down" means the same thing regardless of how any particular
    /// model happens to be rigged) into the local-frame delta `compute_global_transforms` expects
    /// for `bone` - so the *live-tracked* result stays correct no matter what bind-pose rotation
    /// is baked into the bone's parent chain, *and* no matter what extra whole-model correction
    /// the renderer applies on top (`outer_fix` - pass `LoadedModel::facing_fix`'s rotation; VRM
    /// 0.x models need a 180 degree yaw there, VRM 1.0/plain glTF don't, see that field's doc
    /// comment).
    ///
    /// Regression story, in two parts:
    /// 1. `compute_global_transforms` pre-multiplies a pose delta directly onto the bind-pose
    ///    local rotation (`delta * n.rotation`), which only matches applying `delta` in world
    ///    space if the accumulated parent-chain bind rotation is identity. The bundled sample
    ///    model's is (by chance); a real user-supplied VRM had non-trivial pitch baked into nearly
    ///    every spine/neck/head bone, and head-pitch tracking (and, by the same mechanism,
    ///    eye-bone gaze) came out backwards on it specifically - fixed by conjugating by the
    ///    parent chain's bind-pose global rotation.
    /// 2. That alone still wasn't sufficient: `outer_fix` (`facing_fix`) is applied *outside* the
    ///    whole bone hierarchy in the renderer (see `Scene3dRenderer::render`'s `avatar_rotation`),
    ///    so it needs to be part of this conjugation too, not just the parent chain within the
    ///    skeleton. Confirmed by rendering the same tracked pitch delta on both a VRM 0.x model
    ///    (facing_fix = 180 degree yaw) and a VRM 1.0 model (facing_fix = identity): pitch came out
    ///    *opposite* between them without this - conjugating by `outer_fix * P` together (not `P`
    ///    alone) makes both consistent.
    pub fn world_delta_to_local(&self, bone: HumanoidBone, world_delta: Quat, outer_fix: Quat) -> Quat {
        let p = outer_fix * self.parent_bind_global_rotation(bone);
        p.inverse() * world_delta * p
    }

    /// Computes a global (root-relative) transform for every node, applying `pose`'s rotation
    /// deltas to whichever nodes are mapped humanoid bones. Bones with no incoming pose data, and
    /// every non-bone node, fall back to their authored bind-pose local transform.
    pub fn compute_global_transforms(&self, pose: &AvatarPose) -> Vec<Mat4> {
        if self.nodes.is_empty() {
            return Vec::new();
        }

        let mut bone_of_node: HashMap<usize, HumanoidBone> = HashMap::new();
        for (&bone, &node) in &self.humanoid_bones {
            bone_of_node.insert(node, bone);
        }

        let locals: Vec<Mat4> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let rotation = match bone_of_node.get(&i).and_then(|b| pose.bones.get(b)) {
                    Some(delta) => *delta * n.rotation,
                    None => n.rotation,
                };
                Mat4::from_scale_rotation_translation(n.scale, rotation, n.translation)
            })
            .collect();

        let mut cache: Vec<Option<Mat4>> = vec![None; self.nodes.len()];
        fn resolve(i: usize, nodes: &[NodeInfo], locals: &[Mat4], cache: &mut [Option<Mat4>]) -> Mat4 {
            if let Some(g) = cache[i] {
                return g;
            }
            let g = match nodes[i].parent {
                Some(p) => resolve(p, nodes, locals, cache) * locals[i],
                None => locals[i],
            };
            cache[i] = Some(g);
            g
        }
        (0..self.nodes.len())
            .map(|i| resolve(i, &self.nodes, &locals, &mut cache))
            .collect()
    }
}

pub struct LoadedModel {
    pub name: String,
    pub source: ModelSource,
    pub primitives: Vec<Primitive>,
    pub textures: Vec<TextureImage>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    /// Extra root rotation needed so the avatar faces the camera (+Z-forward VRM 0.x models
    /// need a 180 degree yaw; VRM 1.0 / plain glTF already face -Z).
    pub facing_fix: Mat4,
    pub skeleton: Skeleton,
    /// Named expression -> the morph target bindings it drives, keyed by a normalized VRM-1-style
    /// camelCase name (`"blink"`, `"blinkLeft"`, `"aa"`, `"ih"`, `"ou"`, `"ee"`, `"oh"`, `"happy"`,
    /// `"lookUp"`, ... - see `normalize_vrm0_preset` for the VRM 0.x -> 1.0 name mapping) so
    /// callers don't need to care which VRM version a model uses. Custom (non-preset) expressions
    /// are included under their authored name too. Empty for plain glTF/the placeholder.
    pub expressions: HashMap<String, Vec<MorphBinding>>,
}

impl LoadedModel {
    pub fn center(&self) -> Vec3 {
        (self.bounds_min + self.bounds_max) * 0.5
    }

    pub fn height(&self) -> f32 {
        (self.bounds_max.y - self.bounds_min.y).max(0.01)
    }
}

pub fn load(path: impl AsRef<Path>) -> Result<LoadedModel> {
    let path = path.as_ref();
    let (document, buffers, images) =
        gltf::import(path).with_context(|| format!("importing glTF/VRM {}", path.display()))?;

    let source = if document
        .extensions_used()
        .any(|e| e == vrm_spec::vrmc_vrm_1_0::VRMC_VRM)
    {
        ModelSource::Vrm1
    } else if document.extensions_used().any(|e| e == vrm_spec::vrm_0_0::VRM) {
        ModelSource::Vrm0
    } else {
        ModelSource::PlainGltf
    };

    let name = extract_name(&document, &source).unwrap_or_else(|| {
        path.file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".to_string())
    });

    let facing_fix = match source {
        ModelSource::Vrm0 => Mat4::from_rotation_y(PI),
        _ => Mat4::IDENTITY,
    };

    let humanoid_bones = extract_humanoid_bones(&document, &source);
    let skeleton = if humanoid_bones.is_empty() {
        Skeleton::empty()
    } else {
        Skeleton { nodes: build_node_table(&document), humanoid_bones }
    };

    let mut textures: Vec<TextureImage> = Vec::new();
    let mut primitives = Vec::new();
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or_else(|| anyhow!("glTF file {} has no scenes", path.display()))?;

    for node in scene.nodes() {
        walk_node(
            &node,
            Mat4::IDENTITY,
            &document,
            &buffers,
            &images,
            &mut textures,
            &mut primitives,
            &mut bounds_min,
            &mut bounds_max,
        )?;
    }

    if primitives.is_empty() {
        return Err(anyhow!("no mesh primitives found in {}", path.display()));
    }

    let expressions = extract_expressions(&document, &source, &primitives);

    Ok(LoadedModel {
        name,
        source,
        primitives,
        textures,
        bounds_min,
        bounds_max,
        facing_fix,
        skeleton,
        expressions,
    })
}

/// Builds the flat node table (bind-pose local transform + parent link) for every node in the
/// document, indexed exactly like `gltf::Document::nodes()` so glTF node indices (skin joints,
/// humanoid bone references) can be used directly without a separate remapping table.
fn build_node_table(document: &gltf::Document) -> Vec<NodeInfo> {
    let mut nodes: Vec<NodeInfo> = document
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            NodeInfo {
                parent: None,
                translation: Vec3::from_array(t),
                rotation: Quat::from_array(r),
                scale: Vec3::from_array(s),
            }
        })
        .collect();
    for node in document.nodes() {
        for child in node.children() {
            nodes[child.index()].parent = Some(node.index());
        }
    }
    nodes
}

/// Reads the VRM humanoid extension (`VRMC_vrm.humanoid.humanBones` for VRM 1.0, an object keyed
/// by bone name; `VRM.humanoid.humanBones` for VRM 0.x, an array of `{bone, node}`) and maps
/// whatever bones we recognize (see `HumanoidBone::from_vrm_name`) to their glTF node index.
/// Returns an empty map for plain glTF/the placeholder, or if the extension is missing/malformed
/// - posing such a model is simply a no-op rather than an error.
fn extract_humanoid_bones(document: &gltf::Document, source: &ModelSource) -> HashMap<HumanoidBone, usize> {
    let mut map = HashMap::new();

    let value = match source {
        ModelSource::Vrm1 => document.extension_value(vrm_spec::vrmc_vrm_1_0::VRMC_VRM),
        ModelSource::Vrm0 => document.extension_value(vrm_spec::vrm_0_0::VRM),
        ModelSource::PlainGltf | ModelSource::Placeholder => None,
    };
    let Some(value) = value else { return map };
    let Some(human_bones) = value.get("humanoid").and_then(|h| h.get("humanBones")) else {
        return map;
    };

    match source {
        ModelSource::Vrm1 => {
            if let Some(obj) = human_bones.as_object() {
                for (name, entry) in obj {
                    let node = entry.get("node").and_then(|n| n.as_u64());
                    if let (Some(bone), Some(node)) = (HumanoidBone::from_vrm_name(name), node) {
                        map.insert(bone, node as usize);
                    }
                }
            }
        }
        ModelSource::Vrm0 => {
            if let Some(arr) = human_bones.as_array() {
                for entry in arr {
                    let name = entry.get("bone").and_then(|b| b.as_str());
                    let node = entry.get("node").and_then(|n| n.as_u64());
                    if let (Some(name), Some(node)) = (name, node) {
                        if let Some(bone) = HumanoidBone::from_vrm_name(name) {
                            map.insert(bone, node as usize);
                        }
                    }
                }
            }
        }
        ModelSource::PlainGltf | ModelSource::Placeholder => {}
    }

    map
}

#[allow(clippy::too_many_arguments)]
fn walk_node(
    node: &gltf::Node,
    parent_transform: Mat4,
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    textures: &mut Vec<TextureImage>,
    primitives: &mut Vec<Primitive>,
    bounds_min: &mut Vec3,
    bounds_max: &mut Vec3,
) -> Result<()> {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_transform * local;

    if let Some(mesh) = node.mesh() {
        let mesh_index = mesh.index();
        let (skin_joints, inverse_bind): (Vec<usize>, Vec<Mat4>) = match node.skin() {
            Some(skin) => {
                let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
                let reader = skin.reader(|b| Some(&buffers[b.index()]));
                let ibms: Vec<Mat4> = reader
                    .read_inverse_bind_matrices()
                    .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                    .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
                (joints, ibms)
            }
            None => (Vec::new(), Vec::new()),
        };

        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                log::warn!(
                    "skipping non-triangle primitive (mode {:?}) in mesh {:?}",
                    primitive.mode(),
                    mesh.name()
                );
                continue;
            }

            let reader = primitive.reader(|b| Some(&buffers[b.index()]));
            let positions: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| anyhow!("primitive missing POSITION attribute"))?
                .collect();
            let count = positions.len();

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|n| n.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; count]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect())
                .unwrap_or_else(|| vec![[0.5, 0.5]; count]);
            let joints: Vec<[u32; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().map(|j| [j[0] as u32, j[1] as u32, j[2] as u32, j[3] as u32]).collect())
                .unwrap_or_else(|| vec![[0, 0, 0, 0]; count]);
            let weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; count]);
            let indices: Vec<u32> = reader
                .read_indices()
                .map(|i| i.into_u32().collect())
                .unwrap_or_else(|| (0..count as u32).collect());

            let vertices: Vec<Vertex> = (0..count)
                .map(|i| Vertex {
                    position: positions[i],
                    normal: normals[i],
                    uv: uvs[i],
                    joints: joints[i],
                    weights: weights[i],
                })
                .collect();

            for p in &positions {
                let world_pos = world.transform_point3(Vec3::from_array(*p));
                *bounds_min = bounds_min.min(world_pos);
                *bounds_max = bounds_max.max(world_pos);
            }

            let texture_index = resolve_texture(
                document,
                images,
                &primitive.material(),
                textures,
            );

            let morph_targets: Vec<MorphTarget> = reader
                .read_morph_targets()
                .map(|(positions, _normals, _tangents)| MorphTarget {
                    position_deltas: positions
                        .map(|p| p.collect())
                        .unwrap_or_else(|| vec![[0.0, 0.0, 0.0]; count]),
                })
                .collect();

            primitives.push(Primitive {
                vertices,
                indices,
                texture_index,
                node_transform: world,
                skin_joints: skin_joints.clone(),
                inverse_bind: inverse_bind.clone(),
                mesh_index,
                morph_targets,
            });
        }
    }

    for child in node.children() {
        walk_node(
            &child,
            world,
            document,
            buffers,
            images,
            textures,
            primitives,
            bounds_min,
            bounds_max,
        )?;
    }

    Ok(())
}

fn resolve_texture(
    _document: &gltf::Document,
    images: &[gltf::image::Data],
    material: &gltf::Material,
    textures: &mut Vec<TextureImage>,
) -> usize {
    let pbr = material.pbr_metallic_roughness();
    if let Some(info) = pbr.base_color_texture() {
        let image = &images[info.texture().source().index()];
        textures.push(convert_image(image));
        return textures.len() - 1;
    }

    // No texture: bake the material's flat base color factor into a 1x1 fallback texture.
    let [r, g, b, a] = pbr.base_color_factor();
    textures.push(TextureImage {
        width: 1,
        height: 1,
        rgba: vec![
            (r * 255.0) as u8,
            (g * 255.0) as u8,
            (b * 255.0) as u8,
            (a * 255.0) as u8,
        ],
    });
    textures.len() - 1
}

fn convert_image(image: &gltf::image::Data) -> TextureImage {
    use gltf::image::Format;
    let (width, height) = (image.width, image.height);
    let rgba = match image.format {
        Format::R8G8B8A8 => image.pixels.clone(),
        Format::R8G8B8 => image
            .pixels
            .chunks_exact(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        Format::R8 => image
            .pixels
            .iter()
            .flat_map(|&v| [v, v, v, 255])
            .collect(),
        Format::R8G8 => image
            .pixels
            .chunks_exact(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        other => {
            log::warn!("unsupported glTF image format {other:?}, using flat gray fallback");
            vec![200, 200, 200, 255]
        }
    };
    let rgba = if rgba.len() == width as usize * height as usize * 4 {
        rgba
    } else {
        vec![200, 200, 200, 255]
    };
    let (width, height) = if rgba.len() == width as usize * height as usize * 4 {
        (width, height)
    } else {
        (1, 1)
    };
    TextureImage { width, height, rgba }
}

fn extract_name(document: &gltf::Document, source: &ModelSource) -> Option<String> {
    match source {
        ModelSource::Vrm1 => {
            let value = document.extension_value(vrm_spec::vrmc_vrm_1_0::VRMC_VRM)?;
            value.get("meta")?.get("name")?.as_str().map(str::to_string)
        }
        ModelSource::Vrm0 => {
            let value = document.extension_value(vrm_spec::vrm_0_0::VRM)?;
            value.get("meta")?.get("title")?.as_str().map(str::to_string)
        }
        ModelSource::PlainGltf | ModelSource::Placeholder => None,
    }
}

/// A simple procedural humanoid-ish avatar (sphere head, capsule-ish body, two eye dots) used
/// whenever no real VRM/glTF model is loaded. Renders through the exact same pipeline as a real
/// VRM (unskinned: joint 0 / full weight on every vertex, empty `Skeleton` so bone posing is a
/// no-op - see `Scene3dRenderer::render`'s whole-avatar-rotation fallback for how it still reacts
/// to head tracking despite having no real skeleton).
pub fn placeholder() -> LoadedModel {
    let mut textures = Vec::new();
    let mut primitives = Vec::new();

    let skin_tex = push_flat_texture(&mut textures, [235, 200, 170, 255]);
    let shirt_tex = push_flat_texture(&mut textures, [70, 120, 200, 255]);
    let eye_tex = push_flat_texture(&mut textures, [30, 30, 35, 255]);

    // Body: a squashed sphere standing in for a torso.
    primitives.push(sphere_primitive(
        Vec3::new(0.0, 0.75, 0.0),
        Vec3::new(0.32, 0.45, 0.24),
        shirt_tex,
    ));
    // Head.
    primitives.push(sphere_primitive(
        Vec3::new(0.0, 1.45, 0.0),
        Vec3::splat(0.22),
        skin_tex,
    ));
    // Eyes.
    primitives.push(sphere_primitive(
        Vec3::new(-0.08, 1.47, 0.19),
        Vec3::splat(0.03),
        eye_tex,
    ));
    primitives.push(sphere_primitive(
        Vec3::new(0.08, 1.47, 0.19),
        Vec3::splat(0.03),
        eye_tex,
    ));

    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
    for prim in &primitives {
        for v in &prim.vertices {
            let p = Vec3::from_array(v.position);
            bounds_min = bounds_min.min(p);
            bounds_max = bounds_max.max(p);
        }
    }

    LoadedModel {
        name: "Placeholder Avatar".to_string(),
        source: ModelSource::Placeholder,
        primitives,
        textures,
        bounds_min,
        bounds_max,
        facing_fix: Mat4::IDENTITY,
        skeleton: Skeleton::empty(),
        expressions: HashMap::new(),
    }
}

fn push_flat_texture(textures: &mut Vec<TextureImage>, rgba: [u8; 4]) -> usize {
    textures.push(TextureImage {
        width: 1,
        height: 1,
        rgba: rgba.to_vec(),
    });
    textures.len() - 1
}

fn sphere_primitive(center: Vec3, radius: Vec3, texture_index: usize) -> Primitive {
    const RINGS: usize = 12;
    const SEGMENTS: usize = 16;

    let mut vertices = Vec::with_capacity((RINGS + 1) * (SEGMENTS + 1));
    for ring in 0..=RINGS {
        let v = ring as f32 / RINGS as f32;
        let theta = v * PI;
        for seg in 0..=SEGMENTS {
            let u = seg as f32 / SEGMENTS as f32;
            let phi = u * 2.0 * PI;

            let nx = theta.sin() * phi.cos();
            let ny = theta.cos();
            let nz = theta.sin() * phi.sin();

            let position = [
                center.x + nx * radius.x,
                center.y + ny * radius.y,
                center.z + nz * radius.z,
            ];

            vertices.push(Vertex {
                position,
                normal: [nx, ny, nz],
                uv: [u, v],
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    let mut indices = Vec::with_capacity(RINGS * SEGMENTS * 6);
    let stride = SEGMENTS as u32 + 1;
    for ring in 0..RINGS as u32 {
        for seg in 0..SEGMENTS as u32 {
            let a = ring * stride + seg;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }

    Primitive {
        vertices,
        indices,
        texture_index,
        node_transform: Mat4::IDENTITY,
        skin_joints: Vec::new(),
        inverse_bind: Vec::new(),
        mesh_index: 0,
        morph_targets: Vec::new(),
    }
}

/// Maps a VRM 0.x preset name to the VRM 1.0 name it was renamed to, per the VRM spec's own
/// documented migration table - lets both versions expose an identically-keyed `expressions` map.
/// `None` for VRM0's catch-all `"unknown"` preset (not a real mapping target; such groups fall
/// back to their authored custom name instead, see `extract_expressions`).
fn normalize_vrm0_preset(name: &str) -> Option<&'static str> {
    Some(match name {
        "a" => "aa",
        "i" => "ih",
        "u" => "ou",
        "e" => "ee",
        "o" => "oh",
        "blink" => "blink",
        "blink_l" => "blinkLeft",
        "blink_r" => "blinkRight",
        "joy" => "happy",
        "angry" => "angry",
        "sorrow" => "sad",
        "fun" => "relaxed",
        "lookup" => "lookUp",
        "lookdown" => "lookDown",
        "lookleft" => "lookLeft",
        "lookright" => "lookRight",
        "neutral" => "neutral",
        _ => return None,
    })
}

/// Adds one binding to `expressions[key]` for every primitive belonging to `mesh_index`, provided
/// that primitive actually has a morph target at `morph_target_index` (guards against a
/// malformed/mismatched file rather than panicking later in the renderer).
fn add_bind(
    expressions: &mut HashMap<String, Vec<MorphBinding>>,
    mesh_to_prims: &HashMap<usize, Vec<usize>>,
    primitives: &[Primitive],
    key: String,
    mesh_index: usize,
    morph_target_index: usize,
    weight: f32,
) {
    let Some(prim_indices) = mesh_to_prims.get(&mesh_index) else { return };
    for &primitive_index in prim_indices {
        if morph_target_index < primitives[primitive_index].morph_targets.len() {
            expressions.entry(key.clone()).or_default().push(MorphBinding {
                primitive_index,
                morph_target_index,
                weight,
            });
        }
    }
}

/// Reads VRM's expression/blend-shape system (`VRMC_vrm.expressions` for VRM 1.0,
/// `VRM.blendShapeMaster.blendShapeGroups` for VRM 0.x) and resolves each binding's mesh/node
/// reference down to the actual primitive indices in our flattened `primitives` list. Returns an
/// empty map for plain glTF/the placeholder, or if the extension is missing/malformed - driving
/// expressions on such a model is simply a no-op, matching `extract_humanoid_bones`'s pattern.
fn extract_expressions(
    document: &gltf::Document,
    source: &ModelSource,
    primitives: &[Primitive],
) -> HashMap<String, Vec<MorphBinding>> {
    let mut expressions: HashMap<String, Vec<MorphBinding>> = HashMap::new();

    let mut mesh_to_prims: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, p) in primitives.iter().enumerate() {
        mesh_to_prims.entry(p.mesh_index).or_default().push(i);
    }
    let node_to_mesh =
        |node_index: usize| document.nodes().nth(node_index).and_then(|n| n.mesh()).map(|m| m.index());

    match source {
        ModelSource::Vrm1 => {
            let Some(value) = document.extension_value(vrm_spec::vrmc_vrm_1_0::VRMC_VRM) else {
                return expressions;
            };
            let Some(exprs) = value.get("expressions") else { return expressions };

            let groups = exprs
                .get("preset")
                .and_then(|p| p.as_object())
                .into_iter()
                .flatten()
                .chain(exprs.get("custom").and_then(|c| c.as_object()).into_iter().flatten());

            for (name, group) in groups {
                let Some(binds) = group.get("morphTargetBinds").and_then(|b| b.as_array()) else {
                    continue;
                };
                for bind in binds {
                    let (Some(node), Some(index), Some(weight)) = (
                        bind.get("node").and_then(|n| n.as_u64()),
                        bind.get("index").and_then(|i| i.as_u64()),
                        bind.get("weight").and_then(|w| w.as_f64()),
                    ) else {
                        continue;
                    };
                    if let Some(mesh_index) = node_to_mesh(node as usize) {
                        add_bind(
                            &mut expressions,
                            &mesh_to_prims,
                            primitives,
                            name.clone(),
                            mesh_index,
                            index as usize,
                            weight as f32,
                        );
                    }
                }
            }
        }
        ModelSource::Vrm0 => {
            let Some(value) = document.extension_value(vrm_spec::vrm_0_0::VRM) else {
                return expressions;
            };
            let Some(groups) = value
                .get("blendShapeMaster")
                .and_then(|b| b.get("blendShapeGroups"))
                .and_then(|g| g.as_array())
            else {
                return expressions;
            };
            for group in groups {
                let preset_name = group.get("presetName").and_then(|p| p.as_str());
                let raw_name = group.get("name").and_then(|n| n.as_str());
                let Some(key) = preset_name
                    .and_then(normalize_vrm0_preset)
                    .map(str::to_string)
                    .or_else(|| raw_name.map(str::to_string))
                else {
                    continue;
                };
                let Some(binds) = group.get("binds").and_then(|b| b.as_array()) else { continue };
                for bind in binds {
                    let (Some(mesh_index), Some(index), Some(weight)) = (
                        bind.get("mesh").and_then(|m| m.as_u64()),
                        bind.get("index").and_then(|i| i.as_u64()),
                        bind.get("weight").and_then(|w| w.as_f64()),
                    ) else {
                        continue;
                    };
                    // VRM 0.x bind weights are authored 0-100 (a percentage); VRM 1.0's are
                    // already 0-1. Normalize here so callers never need to know which it was.
                    add_bind(
                        &mut expressions,
                        &mesh_to_prims,
                        primitives,
                        key.clone(),
                        mesh_index as usize,
                        index as usize,
                        (weight / 100.0) as f32,
                    );
                }
            }
        }
        ModelSource::PlainGltf | ModelSource::Placeholder => {}
    }

    expressions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(parent: Option<usize>, rotation: Quat) -> NodeInfo {
        NodeInfo { parent, translation: Vec3::ZERO, rotation, scale: Vec3::ONE }
    }

    #[test]
    fn bind_pose_is_identity_chain_when_pose_is_empty() {
        let skeleton = Skeleton {
            nodes: vec![node(None, Quat::IDENTITY), node(Some(0), Quat::IDENTITY)],
            humanoid_bones: HashMap::from([(HumanoidBone::Hips, 0), (HumanoidBone::Spine, 1)]),
        };
        let globals = skeleton.compute_global_transforms(&AvatarPose::default());
        assert_eq!(globals.len(), 2);
        assert!(globals[0].abs_diff_eq(Mat4::IDENTITY, 1e-6));
        assert!(globals[1].abs_diff_eq(Mat4::IDENTITY, 1e-6));
    }

    #[test]
    fn pose_rotation_only_affects_the_mapped_bone_and_its_descendants() {
        let skeleton = Skeleton {
            nodes: vec![
                node(None, Quat::IDENTITY),
                node(Some(0), Quat::IDENTITY),
                node(Some(1), Quat::IDENTITY),
            ],
            humanoid_bones: HashMap::from([
                (HumanoidBone::Hips, 0),
                (HumanoidBone::Spine, 1),
                (HumanoidBone::Chest, 2),
            ]),
        };
        let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let pose = AvatarPose { bones: HashMap::from([(HumanoidBone::Spine, turn)]) };
        let globals = skeleton.compute_global_transforms(&pose);

        // Hips (parent of the rotated bone) is unaffected.
        assert!(globals[0].abs_diff_eq(Mat4::IDENTITY, 1e-6));
        // Spine itself now carries the rotation.
        let (_, rot1, _) = globals[1].to_scale_rotation_translation();
        assert!(rot1.abs_diff_eq(turn, 1e-5));
        // Chest (a child of spine) inherits it too.
        let (_, rot2, _) = globals[2].to_scale_rotation_translation();
        assert!(rot2.abs_diff_eq(turn, 1e-5));
    }

    #[test]
    fn empty_skeleton_produces_no_transforms() {
        let skeleton = Skeleton::empty();
        assert!(skeleton.compute_global_transforms(&AvatarPose::default()).is_empty());
    }

    #[test]
    fn bind_child_direction_reads_the_childs_translation() {
        let mut chest = node(Some(0), Quat::IDENTITY);
        chest.translation = Vec3::new(0.0, 1.3, 0.0);
        let mut upper_arm = node(Some(1), Quat::IDENTITY);
        upper_arm.translation = Vec3::new(0.15, 0.0, 0.0);
        let mut lower_arm = node(Some(2), Quat::IDENTITY);
        lower_arm.translation = Vec3::new(-1.0, 0.0, 0.0);
        let skeleton = Skeleton {
            nodes: vec![node(None, Quat::IDENTITY), chest, upper_arm, lower_arm],
            humanoid_bones: HashMap::from([
                (HumanoidBone::Chest, 1),
                (HumanoidBone::LeftUpperArm, 2),
                (HumanoidBone::LeftLowerArm, 3),
            ]),
        };
        let dir = skeleton.bind_child_direction(HumanoidBone::LeftUpperArm, HumanoidBone::LeftLowerArm).unwrap();
        assert!(dir.abs_diff_eq(Vec3::new(-1.0, 0.0, 0.0), 1e-6));
        // Not actually parent/child (Chest isn't LeftLowerArm's parent) - must be rejected.
        assert!(skeleton.bind_child_direction(HumanoidBone::Chest, HumanoidBone::LeftLowerArm).is_none());
    }

    /// Regression test for the real bug this fixed: a hardcoded `Quat::from_rotation_z(80deg)`
    /// "arms down" delta looked right on the bundled sample model (every bind-pose bone rotation
    /// happens to be identity there) but threw both arms straight up overhead on a real
    /// user-supplied VRM whose bind pose has non-trivial rotations baked into the spine/arm chain
    /// - confirmed visually, then root-caused to this. This skeleton deliberately gives the arm's
    /// *parent* a non-identity bind rotation (unlike every other test in this file) to exercise
    /// exactly that: the derived preset must still swing the arm down in true world space, not
    /// just in some rotated local frame.
    #[test]
    fn relaxed_preset_points_the_arm_down_even_with_a_rotated_parent_bind_pose() {
        let mut chest = node(Some(0), Quat::from_rotation_x(20f32.to_radians()));
        chest.translation = Vec3::new(0.0, 1.3, 0.0);
        let mut upper_arm = node(Some(1), Quat::IDENTITY);
        upper_arm.translation = Vec3::new(0.15, 0.0, 0.0);
        let mut lower_arm = node(Some(2), Quat::IDENTITY);
        lower_arm.translation = Vec3::new(-1.0, 0.0, 0.0); // bind-pose T-pose: arm points -X
        let skeleton = Skeleton {
            nodes: vec![node(None, Quat::IDENTITY), chest, upper_arm, lower_arm],
            humanoid_bones: HashMap::from([
                (HumanoidBone::Chest, 1),
                (HumanoidBone::LeftUpperArm, 2),
                (HumanoidBone::LeftLowerArm, 3),
            ]),
        };

        let pose = presets::relaxed(&skeleton);
        let globals = skeleton.compute_global_transforms(&pose);
        let upper_arm_global = globals[2];
        let world_dir = upper_arm_global.transform_vector3(Vec3::new(-1.0, 0.0, 0.0)).normalize();

        // Must point predominantly downward (this is what "arms down by the sides" means) - the
        // old hardcoded-rotation bug pointed this up instead, which this assertion would catch.
        assert!(
            world_dir.dot(Vec3::NEG_Y) > 0.8,
            "arm should point down, got world direction {world_dir:?}"
        );
    }

    /// Regression test for "head pitch (and, by the same mechanism, eye-bone gaze) broke again on
    /// a different model": a world-space tracked rotation must have the *same effect in world
    /// space* regardless of what bind rotation happens to be baked into the bone's parent chain.
    /// Without `world_delta_to_local`'s conjugation, applying the same tracked delta to two
    /// skeletons differing only in their Neck bind rotation produces two *different* world-space
    /// head orientations - that divergence is exactly the bug (correct-looking on the bundled
    /// all-identity-bind sample model, wrong on a real rigged one). The neck bind rotation here is
    /// deliberately a *different axis* (yaw) than the tracked delta (pitch) - same-axis rotations
    /// commute and would make this assertion pass trivially even without the fix.
    #[test]
    fn world_delta_to_local_keeps_the_same_world_space_effect_across_differently_rigged_necks() {
        let world_delta = Quat::from_rotation_x(0.3); // e.g. "pitch down" in camera/world space

        for neck_bind_rotation in [Quat::IDENTITY, Quat::from_rotation_y(20f32.to_radians())] {
            // Head's own bind rotation is deliberately non-identity too - it must cancel out and
            // not affect the result (see world_delta_to_local's doc comment).
            let skeleton = Skeleton {
                nodes: vec![
                    node(None, Quat::IDENTITY),
                    node(Some(0), neck_bind_rotation),
                    node(Some(1), Quat::from_rotation_z(5f32.to_radians())),
                ],
                humanoid_bones: HashMap::from([(HumanoidBone::Neck, 1), (HumanoidBone::Head, 2)]),
            };

            let local_delta = skeleton.world_delta_to_local(HumanoidBone::Head, world_delta, Quat::IDENTITY);
            let pose = AvatarPose { bones: HashMap::from([(HumanoidBone::Head, local_delta)]) };
            let (_, head_global_rotation, _) = skeleton.compute_global_transforms(&pose)[2].to_scale_rotation_translation();

            let (_, head_bind_rotation, _) =
                skeleton.compute_global_transforms(&AvatarPose::default())[2].to_scale_rotation_translation();
            let expected = world_delta * head_bind_rotation;

            assert!(
                head_global_rotation.angle_between(expected) < 1e-4,
                "neck_bind={neck_bind_rotation:?}: got {head_global_rotation:?}, expected {expected:?}"
            );
        }
    }

    /// Regression test for the *other* half of the same bug, found via real testing on two actual
    /// VRM files: a VRM 0.x model (`facing_fix` = 180 degree yaw) and a VRM 1.0 model (`facing_fix`
    /// = identity) rendered the *same* tracked pitch delta in *opposite* directions, because
    /// `facing_fix` wraps the whole bone hierarchy outside of `compute_global_transforms` and
    /// wasn't part of the conjugation. The final on-screen rotation (`outer_fix * global`) must
    /// have the same world-space effect regardless of `outer_fix`.
    #[test]
    fn world_delta_to_local_keeps_the_same_effect_across_different_facing_fixes() {
        let world_delta = Quat::from_rotation_x(0.3);
        let skeleton = Skeleton {
            nodes: vec![node(None, Quat::IDENTITY), node(Some(0), Quat::IDENTITY)],
            humanoid_bones: HashMap::from([(HumanoidBone::Head, 1)]),
        };
        let bind_head_global = skeleton.compute_global_transforms(&AvatarPose::default())[1];
        let (_, bind_head_rotation, _) = bind_head_global.to_scale_rotation_translation();

        for outer_fix in [Quat::IDENTITY, Quat::from_rotation_y(std::f32::consts::PI)] {
            let local_delta = skeleton.world_delta_to_local(HumanoidBone::Head, world_delta, outer_fix);
            let pose = AvatarPose { bones: HashMap::from([(HumanoidBone::Head, local_delta)]) };
            let (_, head_global_rotation, _) = skeleton.compute_global_transforms(&pose)[1].to_scale_rotation_translation();
            let on_screen = outer_fix * head_global_rotation;
            let expected_on_screen = world_delta * (outer_fix * bind_head_rotation);

            assert!(
                on_screen.angle_between(expected_on_screen) < 1e-4,
                "outer_fix={outer_fix:?}: got {on_screen:?}, expected {expected_on_screen:?}"
            );
        }
    }

    #[test]
    fn humanoid_bone_name_mapping_covers_the_practical_subset() {
        for name in [
            "hips", "spine", "chest", "neck", "head",
            "leftUpperArm", "leftLowerArm", "leftHand",
            "rightUpperArm", "rightLowerArm", "rightHand",
            "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot",
        ] {
            assert!(HumanoidBone::from_vrm_name(name).is_some(), "{name} should map to a HumanoidBone");
        }
        assert!(HumanoidBone::from_vrm_name("leftThumbProximal").is_none());
        assert!(HumanoidBone::from_vrm_name("totally-not-a-bone").is_none());
    }
}
