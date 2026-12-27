#version 450

layout(location = 0) in vec3 in_normal;
layout(location = 1) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 2) uniform sampler2D base_color;

void main() {
    vec4 tex = texture(base_color, in_uv);
    if (tex.a < 0.05) {
        discard;
    }

    // Soft two-tone shading. Anime textures already carry their own painted shadows, so the lit
    // side stays at full brightness and the shaded side only tints, instead of going grey.
    vec3 light_dir = normalize(vec3(0.35, 0.55, 0.80));
    float lit = smoothstep(-0.25, 0.45, dot(normalize(in_normal), light_dir));
    vec3 shade = mix(vec3(0.80, 0.74, 0.82), vec3(1.0), lit);

    out_color = vec4(tex.rgb * shade, 1.0);
}
