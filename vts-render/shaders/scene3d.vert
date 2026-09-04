#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in uvec4 in_joints;
layout(location = 4) in vec4 in_weights;

layout(location = 0) out vec3 out_normal;
layout(location = 1) out vec2 out_uv;

layout(set = 0, binding = 0) uniform SceneUbo {
    mat4 view_proj;
    mat4 model;
} scene;

layout(std430, set = 0, binding = 1) readonly buffer JointMatrices {
    mat4 joints[];
} joint_matrices;

void main() {
    mat4 skin =
        in_weights.x * joint_matrices.joints[in_joints.x] +
        in_weights.y * joint_matrices.joints[in_joints.y] +
        in_weights.z * joint_matrices.joints[in_joints.z] +
        in_weights.w * joint_matrices.joints[in_joints.w];

    vec4 skinned_position = skin * vec4(in_position, 1.0);
    mat3 skin_normal = mat3(skin);

    gl_Position = scene.view_proj * scene.model * skinned_position;
    out_normal = normalize(mat3(scene.model) * skin_normal * in_normal);
    out_uv = in_uv;
}
