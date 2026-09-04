//! Loads glTF/VRM avatar files into a renderer-agnostic CPU-side representation
//! (`LoadedModel`), and provides a procedural placeholder avatar for when nothing is loaded.
//!
//! Only bind-pose rendering is implemented here - vertex positions are used exactly as
//! authored, and skin joint matrices are always identity. Per-primitive joint/weight data is
//! still extracted so the render pipeline's skinning path is exercised end-to-end and ready for
//! Milestone 4's tracking-driven pose updates to plug into later.

use anyhow::{anyhow, Context, Result};
use glam::{Mat4, Vec3};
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
    /// World-space transform baked from the glTF node hierarchy (mesh-node global transform).
    pub node_transform: Mat4,
    /// Number of joints this primitive's skin declares (0 = unskinned). The renderer always
    /// binds at least a single identity matrix regardless.
    pub joint_count: usize,
}

pub enum ModelSource {
    Vrm0,
    Vrm1,
    PlainGltf,
    Placeholder,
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

    Ok(LoadedModel {
        name,
        source,
        primitives,
        textures,
        bounds_min,
        bounds_max,
        facing_fix,
    })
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
        let joint_count = node.skin().map(|s| s.joints().count()).unwrap_or(0);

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

            primitives.push(Primitive {
                vertices,
                indices,
                texture_index,
                node_transform: world,
                joint_count,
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
/// VRM (unskinned: joint 0 / full weight on every vertex).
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
        joint_count: 0,
    }
}
