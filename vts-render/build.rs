use std::path::Path;
use std::process::Command;

fn main() {
    let shaders = ["scene3d.vert", "scene3d.frag"];
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");

    for shader in shaders {
        let src = Path::new("shaders").join(shader);
        let dst = Path::new(&out_dir).join(format!("{shader}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        let status = Command::new("glslc")
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "failed to run `glslc` to compile {} (is the shaderc/glslc package installed?): {e}",
                    src.display()
                )
            });

        if !status.success() {
            panic!("glslc failed to compile {}", src.display());
        }
    }
}
