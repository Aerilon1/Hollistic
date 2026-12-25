//! The machine a GPU-tier run renders on: the GPU's name, backend
//! and driver from a `wgpu` adapter enumeration here (upstream's `gpu/src/context.rs` is left
//! alone), the ML worker's `hello.device` and `PROCESSOR_IDENTIFIER`. Written into every GPU
//! manifest and history line.
//!
//! When the GPU or the driver differs from the bless's manifest, the GPU tier reports a pixel
//! failure as `DRIFT: machine changed since bless (driver X → Y)` instead of FAIL ([`apply_drift`]):
//! look at the failing frames, then re-bless deliberately (`bless … --tier gpu --reason "driver …"`).
//! Structure and barcode failures stay FAIL.
//!
//! The stamp names the adapter the child *opened* (`Gpu::try_headless`'s
//! `Accelerator::name`, with its driver from the enumeration), not the first discrete Vulkan
//! adapter: Vulkan's order is the driver's and flipped between the RTX 5060 Ti and the RTX 2080 Ti
//! across boots, so a GPU failure read `DRIFT: GPU 5060 Ti → 2080 Ti`. The tier also pins its
//! children to the primary GPU ([`adapter_pin`]); [`Machine::detect`] is only the stamp of a
//! child that failed before opening a device.

use serde_json::{Value, json};

use crate::workflow::{Outcome, WorkflowResult};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub cpu: Option<String>,
    pub gpu: Option<String>,
    /// `Vulkan`, `Dx12`, …
    pub backend: Option<String>,
    /// The adapter's driver version (`driver_info`), else its driver name.
    pub driver: Option<String>,
    /// The ML worker's device (`cuda:<GPU>` or `cpu`).
    pub worker: Option<String>,
}

fn non_empty(s: String) -> Option<String> {
    let s = s.trim().to_string();
    (!s.is_empty()).then_some(s)
}

/// One enumerated adapter, as far as the stamp needs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub name: String,
    /// `Vulkan`, `Dx12`, …
    pub backend: String,
    pub discrete: bool,
    /// `driver_info`, else the driver name.
    pub driver: Option<String>,
}

/// The adapter the GPU tier pins its children to (`WGPU_ADAPTER_NAME`): the
/// variable when it is set (an explicit choice wins), else the first GPU `nvidia-smi` lists (its
/// order is the PCI bus order, the primary slot first, unlike Vulkan's). `smi`: that command's
/// output (a name per line); `None` when it isn't there.
pub fn pin_from(var: Option<&str>, smi: Option<&str>) -> Option<String> {
    var.and_then(|v| non_empty(v.to_string()))
        .or_else(|| smi.and_then(|o| o.lines().find_map(|l| non_empty(l.split(',').next().unwrap_or_default().to_string()))))
}

/// [`pin_from`] for this machine.
pub fn adapter_pin() -> Option<String> {
    let mut c = std::process::Command::new("nvidia-smi");
    c.args(["--query-gpu=name", "--format=csv,noheader"]);
    pin_from(std::env::var("WGPU_ADAPTER_NAME").ok().as_deref(), crate::proc::capture(c).as_deref())
}

/// The Vulkan and Direct3D 12 adapters, in the enumeration's order.
pub fn rows() -> Vec<Row> {
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    pollster::block_on(instance.enumerate_adapters(backends))
        .iter()
        .map(|a| {
            let i = a.get_info();
            Row {
                name: i.name.clone(),
                backend: format!("{:?}", i.backend),
                discrete: i.device_type == wgpu::DeviceType::DiscreteGpu,
                driver: non_empty(i.driver_info.clone()).or_else(|| non_empty(i.driver.clone())),
            }
        })
        .collect()
}

/// The adapter the stamp names when nothing says which one a child opened: the
/// first Vulkan adapter whose name contains `pin` (case-insensitive), else the first discrete
/// Vulkan one (else any), as before.
pub fn pick(rows: &[Row], pin: Option<&str>) -> Option<usize> {
    let vulkan = |r: &Row| r.backend == "Vulkan";
    let pinned = pin.map(str::to_lowercase).and_then(|p| rows.iter().position(|r| vulkan(r) && r.name.to_lowercase().contains(&p)));
    pinned.or_else(|| rows.iter().position(|r| vulkan(r) && r.discrete)).or_else(|| rows.iter().position(vulkan))
}

/// What a child reports of the adapter it opened: `opened` is
/// `Accelerator::name` (`<name> (<Backend>)`), `rows` give its driver.
pub fn opened_json(opened: &str, rows: &[Row]) -> Value {
    let (name, backend) = match opened.rsplit_once(" (") {
        Some((n, b)) => (n.trim(), b.trim_end_matches(')').trim()),
        None => (opened.trim(), ""),
    };
    let driver = rows.iter().find(|r| r.name == name && (backend.is_empty() || r.backend == backend)).and_then(|r| r.driver.clone());
    json!({"gpu": name, "backend": (!backend.is_empty()).then_some(backend), "driver": driver})
}

impl Machine {
    /// This machine: the adapter [`pick`] chooses (the pinned one, [`adapter_pin`], else the
    /// first discrete Vulkan one); the worker's device is filled in by the run.
    /// only the fallback stamp: a run adopts what its child opened ([`Machine::adopt`]).
    pub fn detect() -> Machine {
        Machine::detect_with(&rows(), adapter_pin().as_deref())
    }

    /// [`Machine::detect`] on a given adapter list and pin.
    pub fn detect_with(rows: &[Row], pin: Option<&str>) -> Machine {
        let pick = pick(rows, pin).and_then(|i| rows.get(i));
        Machine {
            cpu: std::env::var("PROCESSOR_IDENTIFIER").ok().and_then(non_empty),
            gpu: pick.and_then(|r| non_empty(r.name.clone())),
            backend: pick.map(|r| r.backend.clone()),
            driver: pick.and_then(|r| r.driver.clone()),
            worker: None,
        }
    }

    /// Apply what a child reported (`gpu`, `backend`, `driver`, `workerDevice`):
    /// the adapter it opened replaces the detected one, the worker's device is set.
    pub fn adopt(&mut self, child: &Value) {
        let s = |k: &str| child.get(k).and_then(Value::as_str).map(str::to_string);
        if let Some(g) = s("gpu") {
            self.gpu = Some(g);
            self.backend = s("backend");
            self.driver = s("driver");
        }
        if let Some(w) = s("workerDevice") {
            self.worker = Some(w);
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"cpu": self.cpu, "gpu": self.gpu, "backend": self.backend, "driver": self.driver, "workerDevice": self.worker})
    }

    pub fn from_json(v: &Value) -> Machine {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        Machine { cpu: s("cpu"), gpu: s("gpu"), backend: s("backend"), driver: s("driver"), worker: s("workerDevice") }
    }

    /// One line for the report header.
    pub fn line(&self) -> String {
        let un = |v: &Option<String>| v.clone().unwrap_or_else(|| "unknown".into());
        format!(
            "{} ({} driver {}), worker {}, {}",
            un(&self.gpu),
            un(&self.backend),
            un(&self.driver),
            self.worker.clone().unwrap_or_else(|| "not started".into()),
            un(&self.cpu)
        )
    }

    /// What changed since `blessed` (GPU or driver), as `driver X → Y`; `None` when nothing did,
    /// or the bless didn't record it.
    pub fn changed_since(&self, blessed: &Machine) -> Option<String> {
        let mut out = vec![];
        if let (Some(a), Some(b)) = (&blessed.gpu, &self.gpu)
            && a != b
        {
            out.push(format!("GPU {a} \u{2192} {b}"));
        }
        if let (Some(a), Some(b)) = (&blessed.driver, &self.driver)
            && a != b
        {
            out.push(format!("driver {a} \u{2192} {b}"));
        }
        (!out.is_empty()).then(|| out.join(", "))
    }
}

/// Turn `res`'s pixel failures into DRIFT when the machine changed since the bless: a failing
/// checkpoint whose failed checks are all comparisons with the reference becomes
/// [`Outcome::Drift`], with a `DRIFT: machine changed since bless (…)` notice. A checkpoint with a
/// failed structure check (barcodes included) stays FAIL. Returns whether anything moved.
pub fn apply_drift(res: &mut WorkflowResult, blessed: &Machine, now: &Machine) -> bool {
    let Some(what) = now.changed_since(blessed) else { return false };
    let mut moved = false;
    for c in res.checkpoints.iter_mut().filter(|c| c.outcome == Outcome::Fail) {
        let failed: Vec<_> = c.checks.iter().filter(|k| k.fails()).collect();
        if !failed.is_empty() && failed.iter().all(|k| !k.structure) {
            c.outcome = Outcome::Drift;
            moved = true;
        }
    }
    if moved {
        res.notices.push(format!("DRIFT: machine changed since bless ({what})"));
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow::{Check, CheckpointResult};

    fn cp(name: &str, check: Check) -> CheckpointResult {
        CheckpointResult {
            name: name.into(),
            hash: String::new(),
            outcome: Outcome::Fail,
            checks: vec![Check::structure("size", true, "960×540"), check],
            exact: false,
            worst: None,
            frames: 1,
            ms: 0.0,
            now_passing: vec![],
            render_time: None,
        }
    }

    fn result() -> WorkflowResult {
        WorkflowResult {
            name: "w".into(),
            tier: "gpu".into(),
            dir: std::path::PathBuf::new(),
            error: None,
            skipped: None,
            checkpoints: vec![
                cp("pixels", Check::pixels("f0001", false, "PSNR 31.0 (>= 35)")),
                cp("structure", Check::structure("barcode", false, "frame 3: expected (1, 0), got no barcode")),
            ],
            secs: 0.0,
            timings: vec![],
            record: Value::Null,
            missing_is_skip: false,
            notices: vec![],
            machine: None,
        }
    }

    /// Review 6 B15: a manifest with another driver turns a PSNR failure into DRIFT and leaves a
    /// structure failure FAIL; the same machine changes nothing.
    #[test]
    fn another_driver_turns_a_psnr_failure_into_drift_and_leaves_structure_failures() {
        let now = Machine { gpu: Some("RTX 5060 Ti".into()), driver: Some("581.57".into()), ..Machine::default() };
        let blessed = Machine { driver: Some("580.88".into()), ..now.clone() };
        let mut r = result();
        assert!(apply_drift(&mut r, &blessed, &now));
        assert_eq!(r.checkpoints[0].outcome, Outcome::Drift);
        assert_eq!(r.checkpoints[1].outcome, Outcome::Fail);
        assert_eq!(r.notices, ["DRIFT: machine changed since bless (driver 580.88 \u{2192} 581.57)"]);
        assert_eq!(r.outcome(), Outcome::Fail, "the structure failure still fails the workflow");
        // Same machine: nothing moves.
        let mut same = result();
        assert!(!apply_drift(&mut same, &now, &now));
        assert!(same.checkpoints.iter().all(|c| c.outcome == Outcome::Fail) && same.notices.is_empty());
        // A bless that recorded no driver can't say it changed.
        assert!(!apply_drift(&mut result(), &Machine::default(), &now));
        // Only the pixel failure: the workflow reports DRIFT.
        let mut only_pixels = result();
        only_pixels.checkpoints.truncate(1);
        apply_drift(&mut only_pixels, &blessed, &now);
        assert_eq!(only_pixels.outcome(), Outcome::Drift);
        assert!(
            crate::report::worst_check(&only_pixels).starts_with("DRIFT: machine changed since bless (driver 580.88"),
            "{}",
            crate::report::worst_check(&only_pixels)
        );
    }

    #[test]
    fn the_machine_round_trips_through_json() {
        let m = Machine {
            cpu: Some("Intel64".into()),
            gpu: Some("G".into()),
            backend: Some("Vulkan".into()),
            driver: Some("1".into()),
            worker: Some("cuda:G".into()),
        };
        assert_eq!(Machine::from_json(&m.to_json()), m);
        assert_eq!(m.changed_since(&Machine { gpu: Some("H".into()), ..m.clone() }).as_deref(), Some("GPU H \u{2192} G"));
    }

    fn row(name: &str, backend: &str, discrete: bool, driver: &str) -> Row {
        Row { name: name.into(), backend: backend.into(), discrete, driver: Some(driver.into()) }
    }

    /// The enumeration order seen on boots where Vulkan listed the RTX 2080 Ti first.
    fn two_cards_2080_first() -> Vec<Row> {
        vec![
            row("NVIDIA GeForce RTX 2080 Ti", "Vulkan", true, "621.01"),
            row("AMD Radeon(TM) Graphics", "Vulkan", false, "26.10"),
            row("NVIDIA GeForce RTX 5060 Ti", "Vulkan", true, "621.01"),
            row("NVIDIA GeForce RTX 5060 Ti", "Dx12", true, "dx"),
        ]
    }

    /// The tier's pin is `WGPU_ADAPTER_NAME` when set, else nvidia-smi's first GPU.
    #[test]
    fn the_tier_pins_the_variable_else_the_first_nvidia_smi_gpu() {
        let smi = "NVIDIA GeForce RTX 5060 Ti\nNVIDIA GeForce RTX 2080 Ti\n";
        assert_eq!(pin_from(None, Some(smi)).as_deref(), Some("NVIDIA GeForce RTX 5060 Ti"));
        assert_eq!(pin_from(Some(" "), Some("NVIDIA GeForce RTX 5060 Ti, 621.01\n")).as_deref(), Some("NVIDIA GeForce RTX 5060 Ti"), "blank counts as unset");
        assert_eq!(pin_from(Some("2080"), Some(smi)).as_deref(), Some("2080"), "an explicit choice wins");
        assert_eq!(pin_from(None, None), None);
        assert_eq!(pin_from(None, Some("\n")), None);
    }

    /// The fallback stamp follows the pin, not the enumeration order.
    #[test]
    fn the_fallback_stamp_follows_the_pin_not_the_enumeration_order() {
        let rows = two_cards_2080_first();
        assert_eq!(Machine::detect_with(&rows, Some("RTX 5060")).gpu.as_deref(), Some("NVIDIA GeForce RTX 5060 Ti"));
        assert_eq!(Machine::detect_with(&rows, Some("rtx 5060")).backend.as_deref(), Some("Vulkan"), "the Vulkan one, not the Dx12 row");
        assert_eq!(Machine::detect_with(&rows, None).gpu.as_deref(), Some("NVIDIA GeForce RTX 2080 Ti"), "no pin: the old first-discrete rule");
        assert_eq!(Machine::detect_with(&rows, Some("NoSuch")).gpu.as_deref(), Some("NVIDIA GeForce RTX 2080 Ti"));
        assert_eq!(Machine::detect_with(&[], Some("x")).gpu, None);
    }

    /// A child result naming adapter X puts X into the manifest and history stamp and
    /// into the drift check, whatever `detect` said.
    #[test]
    fn the_stamp_is_the_adapter_the_child_opened() {
        let rows = two_cards_2080_first();
        let opened = opened_json("NVIDIA GeForce RTX 5060 Ti (Vulkan)", &rows);
        assert_eq!(opened, json!({"gpu": "NVIDIA GeForce RTX 5060 Ti", "backend": "Vulkan", "driver": "621.01"}));
        let dx = opened_json("NVIDIA GeForce RTX 5060 Ti (Dx12)", &rows);
        assert_eq!(dx["driver"], "dx");
        assert_eq!(opened_json("Unknown (Vulkan)", &rows)["driver"], Value::Null);
        // `detect` guessed the 2080 Ti; the child opened the 5060 Ti.
        let mut now = Machine::detect_with(&rows, None);
        let mut child = opened;
        child["workerDevice"] = json!("cuda:NVIDIA GeForce RTX 5060 Ti");
        now.adopt(&child);
        assert_eq!(now.to_json()["gpu"], "NVIDIA GeForce RTX 5060 Ti");
        assert_eq!((now.backend.as_deref(), now.driver.as_deref()), (Some("Vulkan"), Some("621.01")));
        assert_eq!(now.worker.as_deref(), Some("cuda:NVIDIA GeForce RTX 5060 Ti"));
        // A child that opened nothing changes nothing.
        let before = now.clone();
        now.adopt(&Value::Null);
        assert_eq!(now, before);
        // The drift check compares the opened adapter with the bless.
        let blessed = Machine { gpu: Some("NVIDIA GeForce RTX 5060 Ti".into()), driver: Some("621.01".into()), ..Machine::default() };
        assert_eq!(now.changed_since(&blessed), None, "no false `GPU 5060 Ti → 2080 Ti`");
        let other = Machine { gpu: Some("NVIDIA GeForce RTX 2080 Ti".into()), ..blessed.clone() };
        assert_eq!(other.changed_since(&blessed).as_deref(), Some("GPU NVIDIA GeForce RTX 5060 Ti \u{2192} NVIDIA GeForce RTX 2080 Ti"));
    }
}
