# egui-ash-renderer (vendored)

[egui-ash-renderer](https://github.com/adrien-ben/egui-ash-renderer) 0.13.0 by Adrien Bennadji,
MIT licensed (see `LICENSE`), with one change: the shaders blend in sRGB space, as egui expects.
The published version converts premultiplied vertex colours to linear before interpolating, which
draws a pale fringe on every antialiased edge.

After editing a shader, rebuild its SPIR-V: `glslc -O shader.frag -o shader.frag.spv`.
