#version 450
#extension GL_ARB_separate_shader_objects : enable

layout(location = 0) in vec4 oColor;
layout(location = 1) in vec2 oUV;

layout(binding = 0, set = 0) uniform sampler2D fontsSampler;

layout(location = 0) out vec4 finalColor;

layout(constant_id = 0) const bool SRGB_FRAMEBUFFER = false;

vec3 linear_to_srgb(vec3 color) {
    vec3 low = color * 12.92;
    vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, lessThanEqual(color, vec3(0.0031308)));
}

vec3 srgb_to_linear(vec3 color) {
    vec3 low = color / 12.92;
    vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, lessThanEqual(color, vec3(0.04045)));
}

void main() {
    // egui composites in sRGB space. The textures are sRGB formats, so sampling decoded them to
    // linear; encode them again and multiply there, like egui's own backends do. Converting the
    // vertex colours instead makes every antialiased edge too bright.
    vec4 texel = texture(fontsSampler, oUV);
    finalColor = oColor * vec4(linear_to_srgb(texel.rgb), texel.a);
    if (SRGB_FRAMEBUFFER) {
        finalColor.rgb = srgb_to_linear(finalColor.rgb);
    }
}
