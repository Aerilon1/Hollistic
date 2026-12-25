//! A height typed on a locked Resize drives the size through the frame the
//! Output Module really gets: `renderQueue.setOutputModule` works the width out at the render scale
//! `frame_size` uses, the AI upscale output's factor included (`output_scale`), so the queue row
//! then says the height that was typed.

use serde_json::json;

use effectcraft_engine::Session;

#[test]
fn a_typed_height_on_a_region_of_interest_holds_with_an_ai_upscale_output() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "C", "width": 160, "height": 96, "frameRate": 10, "duration": 1})).unwrap();
    s.execute("renderQueue.add", json!({"format": "png"})).unwrap();
    s.execute("renderQueue.setRenderSettings", json!({"aiUpscale": "compact", "aiUpscaleFactor": 2})).unwrap();
    // 101x25 at scale 1, but 201x51 in the frame that is cropped: a different aspect.
    let roi = json!({"crop": {"useRoi": true, "roi": [10.25, 40.0, 100.5, 25.25]}, "resize": {"width": 400, "lockAspect": true}});
    s.execute("renderQueue.setOutputModule", roi).unwrap();
    let item = s.execute("renderQueue.setOutputModule", json!({"resizeHeight": 101})).unwrap();
    assert_eq!((&item["width"], &item["height"]), (&json!(398), &json!(101)), "the queue row after a height of 101");
}
