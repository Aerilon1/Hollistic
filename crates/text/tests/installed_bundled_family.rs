//! An installed font of a bundled family (a variable Inter) is not dropped as a duplicate
//! of the bundled faces: its named instances are real faces to resolve to, while the bundled
//! faces keep the styles they have. Its own test binary: the faces added here would change what
//! other tests resolve.

use effectcraft_text::fonts::{FaceData, FaceInfo, FontSource, add_source, face, resolve};
use effectcraft_text::sfnt::NamedInstance;

struct Installed;

impl FontSource for Installed {
    fn faces(&self) -> Vec<FaceInfo> {
        let instance =
            |style: &str, wght: f32| NamedInstance { style: style.into(), postscript: format!("Inter-{style}"), coords: vec![("wght".into(), wght)] };
        vec![FaceInfo {
            family: "Inter".into(),
            style: "Regular".into(),
            weight: 400,
            italic: false,
            index: 0,
            data: FaceData::Static(&[]),
            origin: "system",
            native_family: None,
            full_name: "Inter Regular".into(),
            postscript: Some("Inter-Regular".into()),
            variable: true,
            instances: vec![instance("Thin", 100.0), instance("Regular", 400.0), instance("Black", 900.0)],
        }]
    }
}

#[test]
fn an_installed_variable_face_of_a_bundled_family_is_kept() {
    assert_eq!(add_source(&Installed), 1, "the installed Inter Regular is not a duplicate of the bundled one");
    let black = resolve("Inter", "Black");
    assert_eq!(face(black.face).info.origin, "system");
    assert_eq!(black.instance, Some(2), "Black is the installed face's named instance");
    assert!(!black.synth_bold);
    let thin = resolve("Inter", "Thin");
    assert_eq!((face(thin.face).info.origin, thin.instance), ("system", Some(0)));
    // The bundled faces keep the styles they have.
    let bold = resolve("Inter", "Bold");
    assert_eq!((face(bold.face).info.origin, face(bold.face).info.style.as_str()), ("bundled", "Bold"));
    assert_eq!(face(resolve("Inter", "Regular").face).info.origin, "bundled");
    // Adding the same source again adds nothing.
    assert_eq!(add_source(&Installed), 0);
}
