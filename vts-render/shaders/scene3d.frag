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

    vec3 light_dir = normalize(vec3(0.4, 0.9, 0.6));
    float ndotl = max(dot(normalize(in_normal), light_dir), 0.0);
    float ambient = 0.55;
    float shade = ambient + (1.0 - ambient) * ndotl;

    out_color = vec4(tex.rgb * shade, 1.0);
}
