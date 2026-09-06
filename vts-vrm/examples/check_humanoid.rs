fn main() {
    let model = vts_vrm::load("assets/default_avatar.vrm").expect("load failed");
    println!("model: {}", model.name);
    println!("skeleton empty: {}", model.skeleton.is_empty());
    println!("humanoid bones found: {}", model.skeleton.humanoid_bones.len());
    for (bone, node) in &model.skeleton.humanoid_bones {
        println!("  {:?} -> node {}", bone, node);
    }
    println!("primitives: {}", model.primitives.len());
    let skinned = model.primitives.iter().filter(|p| p.is_skinned()).count();
    println!("skinned primitives: {skinned}");
}
