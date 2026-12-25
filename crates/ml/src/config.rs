//! The worker's settings: command-line arguments, each with an environment-variable fallback
//! (the host sets the variables from `runtime.json`; an argument wins over its variable).
//!
//! | Argument | Variable | Meaning |
//! |---|---|---|
//! | `--models-dir <dir>` | `EFFECTCRAFT_MODELS_DIR` | speech (and default) model weights |
//! | `--frame-weights-dir <dir>` | `EFFECTCRAFT_FRAME_WEIGHTS_DIR` | frame-engine ONNX weights |
//! | `--ort-dir <dir>` | `EFFECTCRAFT_ORT_DIR` | folder with `onnxruntime.dll` (+ providers) |
//! | `--weights-mirror <url>` | `EFFECTCRAFT_WEIGHTS_MIRROR` | URL prefix for relative download sources |
//! | `--idle-secs <n>` | `EFFECTCRAFT_ML_IDLE_SECS` | unload models after `n` idle seconds (0: never; default 300) |
//! | `--registry <file>` | `EFFECTCRAFT_ML_REGISTRY` | extra registry entries (JSON array, see `models`) |
//! | `--log <file>` or `--log -` | `EFFECTCRAFT_ML_LOG` | log file (`-`: stderr); default `%LOCALAPPDATA%\Hollistic\logs\ml-worker.log` |
//! | `--cpu` | `EFFECTCRAFT_ML_CPU=1` | don't use CUDA even when built with it |
//! | `--cpu-reason <text>` | `EFFECTCRAFT_ML_CPU_REASON` | `--cpu`, and why (the host's: CUDA DLLs missing or unloadable): the status warns with it |
//! | `--vram-budget <x>` | `EFFECTCRAFT_VRAM_BUDGET` | video memory the worker plans with: a fraction of the total (`0.85`, the default) or gigabytes (`12`); see `memory` |
//! | `--costs <file>` or `--costs -` | `EFFECTCRAFT_ML_COSTS` | the measured cost table (`-`: none); default `%LOCALAPPDATA%\Hollistic\ml-costs.json`; see `costs` |
//! | `--ai-memory <x>` | `EFFECTCRAFT_AI_MEMORY` | `automatic` (default), `conservative` or `generous`; see `profile` |
//! | `--gpu-shared` | `EFFECTCRAFT_GPU_SHARED=1` | the editor's graphics share system RAM (an integrated adapter); see `profile` |
//! | `--allowance <json>` | `EFFECTCRAFT_ALLOWANCE` | the hardware allowance (`effectcraft_ml_protocol::Allowance` as JSON; `{}`: nothing limited) |
//! | `--hold-vram <GB>` | `EFFECTCRAFT_HOLD_VRAM` | test only: allocate and hold this many gigabytes of video memory before `ready` (a ballast) |
//! | | `EFFECTCRAFT_ONNX_CACHE` | Hollistic — the optimised ONNX copies' folder; default `%LOCALAPPDATA%\Hollistic\ml-cache\onnx` (a portable copy's editor sets `HollisticData\ml-cache\onnx`) |
//! | `--verbose` | | debug-level log |
//! | `--help`, `--version` | | print and exit |

use std::ffi::OsString;
use std::path::PathBuf;

/// Seconds without work before loaded models are dropped, unless told otherwise.
pub const DEFAULT_IDLE_SECS: u64 = 300;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum LogTarget {
    /// `%LOCALAPPDATA%\Hollistic\logs\ml-worker.log`.
    #[default]
    Default,
    File(PathBuf),
    Stderr,
}

/// Where the cost table ([`crate::costs`]) lives.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CostsTarget {
    /// `%LOCALAPPDATA%\Hollistic\ml-costs.json`.
    #[default]
    Default,
    File(PathBuf),
    /// `-`: measured numbers last for the process only.
    Off,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub models_dir: Option<PathBuf>,
    pub frame_weights_dir: Option<PathBuf>,
    pub ort_dir: Option<PathBuf>,
    pub mirror: Option<String>,
    pub idle_secs: u64,
    pub registry: Option<PathBuf>,
    pub log: LogTarget,
    pub cpu: bool,
    /// Why the host asked for the CPU (implies [`Config::cpu`]); `None`: plain `--cpu`.
    pub cpu_reason: Option<String>,
    pub verbose: bool,
    /// `None`: [`crate::memory::DEFAULT_BUDGET`].
    pub vram_budget: Option<crate::memory::Budget>,
    /// The cost table's file.
    pub costs: CostsTarget,
    /// The AI memory setting the profile starts with (`hello` may change it).
    pub ai_memory: crate::profile::AiMemory,
    /// The editor's graphics share system RAM.
    pub gpu_shared: bool,
    /// The hardware allowance the worker starts with (`hello` may change it).
    pub allowance: effectcraft_ml_protocol::Allowance,
    /// Test only: video memory (bytes) the worker allocates and holds before `ready`.
    pub hold_vram: Option<u64>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            models_dir: None,
            frame_weights_dir: None,
            ort_dir: None,
            mirror: None,
            idle_secs: DEFAULT_IDLE_SECS,
            registry: None,
            log: LogTarget::Default,
            cpu: false,
            cpu_reason: None,
            verbose: false,
            vram_budget: None,
            costs: CostsTarget::Default,
            ai_memory: crate::profile::AiMemory::Automatic,
            gpu_shared: false,
            allowance: effectcraft_ml_protocol::Allowance::default(),
            hold_vram: None,
        }
    }
}

/// What the command line asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)] // Parsed once per process.
pub enum Parsed {
    Run(Config),
    Help,
    Version,
}

pub const USAGE: &str = "effectcraft-ml-worker: Hollistic's ML worker (JSON lines on stdin/stdout, see docs/ml-protocol.md)

Options (each falls back to its environment variable):
  --models-dir <dir>         EFFECTCRAFT_MODELS_DIR
  --frame-weights-dir <dir>  EFFECTCRAFT_FRAME_WEIGHTS_DIR
  --ort-dir <dir>            EFFECTCRAFT_ORT_DIR (folder with onnxruntime.dll)
  --weights-mirror <url>     EFFECTCRAFT_WEIGHTS_MIRROR
  --idle-secs <n>            EFFECTCRAFT_ML_IDLE_SECS (default 300, 0 = never unload)
  --registry <file.json>     EFFECTCRAFT_ML_REGISTRY (extra model entries)
  --log <file|->             EFFECTCRAFT_ML_LOG (default %LOCALAPPDATA%\\Hollistic\\logs\\ml-worker.log)
  --cpu                      EFFECTCRAFT_ML_CPU=1 (never use CUDA)
  --cpu-reason <text>        EFFECTCRAFT_ML_CPU_REASON (--cpu, and why: the status warns with it)
  --vram-budget <x>          EFFECTCRAFT_VRAM_BUDGET (0.85 = 85 % of the GPU's memory, or gigabytes: 12)
  --costs <file|->           EFFECTCRAFT_ML_COSTS (default %LOCALAPPDATA%\\Hollistic\\ml-costs.json; - = none)
  --ai-memory <x>            EFFECTCRAFT_AI_MEMORY (automatic, conservative or generous)
  --gpu-shared               EFFECTCRAFT_GPU_SHARED=1 (the editor's graphics share system RAM)
  --allowance <json>         EFFECTCRAFT_ALLOWANCE (the hardware allowance, {} = nothing limited)
  --hold-vram <GB>           EFFECTCRAFT_HOLD_VRAM (test only: hold this much video memory, e.g. 10, to make a big card behave like a small one)
  --verbose                  debug-level log
  --help, --version
";

impl Config {
    /// Parse `args` (without the program name), falling back to `env` for anything not given.
    pub fn parse(args: impl IntoIterator<Item = OsString>, env: impl Fn(&str) -> Option<OsString>) -> Result<Parsed, String> {
        let var = |k: &str| env(k).filter(|v| !v.is_empty());
        let mut c = Config {
            models_dir: var("EFFECTCRAFT_MODELS_DIR").map(PathBuf::from),
            frame_weights_dir: var("EFFECTCRAFT_FRAME_WEIGHTS_DIR").map(PathBuf::from),
            ort_dir: var("EFFECTCRAFT_ORT_DIR").map(PathBuf::from),
            mirror: var("EFFECTCRAFT_WEIGHTS_MIRROR").map(|v| v.to_string_lossy().into_owned()),
            idle_secs: match var("EFFECTCRAFT_ML_IDLE_SECS") {
                Some(v) => secs(&v.to_string_lossy())?,
                None => DEFAULT_IDLE_SECS,
            },
            registry: var("EFFECTCRAFT_ML_REGISTRY").map(PathBuf::from),
            log: var("EFFECTCRAFT_ML_LOG").map(log_target).unwrap_or_default(),
            cpu: var("EFFECTCRAFT_ML_CPU").is_some_and(|v| v != "0"),
            cpu_reason: var("EFFECTCRAFT_ML_CPU_REASON").map(|v| v.to_string_lossy().into_owned()),
            verbose: false,
            vram_budget: var("EFFECTCRAFT_VRAM_BUDGET").map(|v| crate::memory::Budget::parse(&v.to_string_lossy())).transpose()?,
            costs: var("EFFECTCRAFT_ML_COSTS").map(costs_target).unwrap_or_default(),
            ai_memory: var("EFFECTCRAFT_AI_MEMORY").map(|v| ai_memory(&v.to_string_lossy())).transpose()?.unwrap_or_default(),
            gpu_shared: var("EFFECTCRAFT_GPU_SHARED").is_some_and(|v| v != "0"),
            allowance: var("EFFECTCRAFT_ALLOWANCE").map(|v| allowance(&v.to_string_lossy())).transpose()?.unwrap_or_default(),
            hold_vram: var("EFFECTCRAFT_HOLD_VRAM").map(|v| hold_vram(&v.to_string_lossy())).transpose()?,
        };
        let mut it = args.into_iter();
        while let Some(arg) = it.next() {
            let text = arg.to_string_lossy().into_owned();
            // `--name=value` or `--name value`.
            let (name, inline) = match text.split_once('=') {
                Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(OsString::from(v))),
                _ => (text.clone(), None),
            };
            let mut value = || -> Result<OsString, String> {
                match inline.clone().or_else(|| it.next()) {
                    Some(v) => Ok(v),
                    None => Err(format!("{name} needs a value")),
                }
            };
            match name.as_str() {
                "--models-dir" => c.models_dir = Some(value()?.into()),
                "--frame-weights-dir" => c.frame_weights_dir = Some(value()?.into()),
                "--ort-dir" => c.ort_dir = Some(value()?.into()),
                "--weights-mirror" => c.mirror = Some(value()?.to_string_lossy().into_owned()),
                "--idle-secs" => c.idle_secs = secs(&value()?.to_string_lossy())?,
                "--registry" => c.registry = Some(value()?.into()),
                "--log" => c.log = log_target(value()?),
                "--cpu" => c.cpu = true,
                "--cpu-reason" => c.cpu_reason = Some(value()?.to_string_lossy().into_owned()),
                "--vram-budget" => c.vram_budget = Some(crate::memory::Budget::parse(&value()?.to_string_lossy())?),
                "--costs" => c.costs = costs_target(value()?),
                "--ai-memory" => c.ai_memory = ai_memory(&value()?.to_string_lossy())?,
                "--gpu-shared" => c.gpu_shared = true,
                "--allowance" => c.allowance = allowance(&value()?.to_string_lossy())?,
                "--hold-vram" => c.hold_vram = Some(hold_vram(&value()?.to_string_lossy())?),
                "--verbose" => c.verbose = true,
                "--help" | "-h" => return Ok(Parsed::Help),
                "--version" | "-V" => return Ok(Parsed::Version),
                _ => return Err(format!("unknown argument {text:?} (see --help)")),
            }
        }
        // A reason is a request for the CPU.
        c.cpu |= c.cpu_reason.is_some();
        Ok(Parsed::Run(c))
    }

    /// Parse the process's own arguments and environment.
    pub fn from_process() -> Result<Parsed, String> {
        Config::parse(std::env::args_os().skip(1), |k| std::env::var_os(k))
    }

    /// Where the log goes (`None`: stderr).
    pub fn log_path(&self) -> Option<PathBuf> {
        match &self.log {
            LogTarget::Default => Some(default_log_path(|k| std::env::var_os(k))),
            LogTarget::File(p) => Some(p.clone()),
            LogTarget::Stderr => None,
        }
    }

    /// The cost table's file (`None`: not kept).
    pub fn costs_path(&self) -> Option<PathBuf> {
        match &self.costs {
            // An emulated run keeps its own table (its card total differs).
            CostsTarget::Default => {
                Some(emulated_costs_path(default_costs_path(|k| std::env::var_os(k)), &effectcraft_ml_protocol::emulate::Emulation::active()))
            }
            CostsTarget::File(p) => Some(p.clone()),
            CostsTarget::Off => None,
        }
    }
}

/// The default cost table of a run under `EFFECTCRAFT_EMULATE`:
/// `ml-costs-emulated.json` beside the real one, so an emulated 6 GB card never replaces the real
/// card's measured numbers (the table starts fresh on another card total) and the editor's
/// remembered card stays the real one. `path` itself when nothing is emulated.
pub fn emulated_costs_path(path: PathBuf, e: &effectcraft_ml_protocol::emulate::Emulation) -> PathBuf {
    if e.is_off() { path } else { path.with_file_name("ml-costs-emulated.json") }
}

/// `--ai-memory`'s value.
fn ai_memory(v: &str) -> Result<crate::profile::AiMemory, String> {
    crate::profile::AiMemory::parse(v).ok_or_else(|| format!("the AI memory setting is automatic, conservative or generous, not {v:?}"))
}

/// `--hold-vram`'s value: gigabytes (decimals allowed), more than 0, as bytes.
fn hold_vram(v: &str) -> Result<u64, String> {
    let gb: f64 = v.trim().parse().map_err(|_| format!("--hold-vram takes gigabytes, not {v:?}"))?;
    if !gb.is_finite() || gb <= 0.0 || gb > 4096.0 {
        return Err(format!("--hold-vram must be more than 0 and at most 4096 gigabytes, not {v:?}"));
    }
    Ok((gb * 1024.0 * 1024.0 * 1024.0) as u64)
}

/// `--allowance`'s value (JSON).
/// A key it doesn't know (`cpu_threads` for `cpuThreads`) is refused, not
/// dropped: a dropped key let the worker run unlimited without a word.
fn allowance(v: &str) -> Result<effectcraft_ml_protocol::Allowance, String> {
    let bad = || format!("the hardware allowance is a JSON object, not {v:?}");
    let value: serde_json::Value = serde_json::from_str(v).map_err(|e| format!("{} ({e})", bad()))?;
    let full = effectcraft_ml_protocol::Allowance {
        vram: Some(0),
        vram_permille: Some(0),
        editor_vram: Some(0),
        ram: Some(0),
        gpu_percent: Some(0),
        cpu_threads: Some(0),
    };
    let known = serde_json::to_value(full).map_err(|e| e.to_string())?;
    let known = known.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()).unwrap_or_default();
    let unknown: Vec<&String> = value.as_object().ok_or_else(bad)?.keys().filter(|k| !known.contains(k)).collect();
    if !unknown.is_empty() {
        return Err(format!("the hardware allowance has no {unknown:?} (it knows {})", known.join(", ")));
    }
    serde_json::from_value(value).map_err(|e| format!("{} ({e})", bad()))
}

fn costs_target(v: OsString) -> CostsTarget {
    if v == "-" { CostsTarget::Off } else { CostsTarget::File(PathBuf::from(v)) }
}

/// `%LOCALAPPDATA%\Hollistic\ml-costs.json`, next to the logs folder; the temp
/// folder when there is no local app data folder.
pub fn default_costs_path(env: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    let base = env("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("Hollistic").join("ml-costs.json")
}

/// The optimised ONNX copies' folder ([`crate::vision::ort_cache`]):
/// `%LOCALAPPDATA%\Hollistic\ml-cache\onnx`, next to the logs folder (the temp folder when
/// there is no local app data folder). Never the models folder. Hollistic: `EFFECTCRAFT_ONNX_CACHE`
/// when set (a portable copy's editor sets `HollisticData\ml-cache\onnx`).
pub fn default_onnx_cache_dir(env: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    if let Some(d) = env("EFFECTCRAFT_ONNX_CACHE").filter(|v| !v.is_empty()) {
        return PathBuf::from(d);
    }
    let base = env("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("Hollistic").join("ml-cache").join("onnx")
}

fn secs(v: &str) -> Result<u64, String> {
    v.trim().parse::<u64>().map_err(|_| format!("idle seconds must be a whole number, not {v:?}"))
}

fn log_target(v: OsString) -> LogTarget {
    if v == "-" { LogTarget::Stderr } else { LogTarget::File(PathBuf::from(v)) }
}

/// `%LOCALAPPDATA%\Hollistic\logs\ml-worker.log` (the AI runtime's "Open log" buttons point
/// here); the temp folder when there is no local app data folder.
pub fn default_log_path(env: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    let base = env("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    base.join("Hollistic").join("logs").join("ml-worker.log")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<OsString> {
        a.iter().map(OsString::from).collect()
    }

    fn run(a: &[&str], env: &[(&str, &str)]) -> Result<Config, String> {
        let env: Vec<(String, OsString)> = env.iter().map(|(k, v)| (k.to_string(), OsString::from(v))).collect();
        match Config::parse(args(a), |k| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))? {
            Parsed::Run(c) => Ok(c),
            other => Err(format!("{other:?}")),
        }
    }

    /// An emulated worker never writes the real card's cost table.
    #[test]
    fn an_emulated_run_keeps_its_own_cost_table() {
        use effectcraft_ml_protocol::emulate::Emulation;
        let real = default_costs_path(|k| (k == "LOCALAPPDATA").then(|| OsString::from("C:/L")));
        assert_eq!(emulated_costs_path(real.clone(), &Emulation::default()), real, "unset: the real table");
        let emulated = emulated_costs_path(real.clone(), &Emulation::parse("vram=6").unwrap());
        assert_eq!(emulated, PathBuf::from("C:/L").join("Hollistic").join("ml-costs-emulated.json"));
        assert_ne!(emulated, real);
        assert_ne!(emulated_costs_path(real.clone(), &Emulation::parse("cores=12").unwrap()), real);
    }

    #[test]
    fn hold_vram_is_gigabytes_from_an_argument_or_the_environment() {
        assert_eq!(run(&[], &[]).unwrap().hold_vram, None);
        assert_eq!(run(&["--hold-vram", "10"], &[]).unwrap().hold_vram, Some(10 << 30));
        assert_eq!(run(&["--hold-vram=0.5"], &[("EFFECTCRAFT_HOLD_VRAM", "10")]).unwrap().hold_vram, Some(1 << 29));
        assert_eq!(run(&[], &[("EFFECTCRAFT_HOLD_VRAM", "2")]).unwrap().hold_vram, Some(2 << 30));
        for bad in ["0", "-1", "x", "nan", "1e9"] {
            assert!(run(&["--hold-vram", bad], &[]).is_err(), "{bad}");
        }
        assert!(run(&["--hold-vram"], &[]).is_err());
    }

    #[test]
    fn defaults_without_anything() {
        assert_eq!(run(&[], &[]).unwrap(), Config::default());
    }

    #[test]
    fn arguments_win_over_the_environment() {
        let env = [("EFFECTCRAFT_MODELS_DIR", "C:/env"), ("EFFECTCRAFT_ML_IDLE_SECS", "60"), ("EFFECTCRAFT_ORT_DIR", "C:/ort"), ("EFFECTCRAFT_ML_CPU", "1")];
        let c = run(&["--models-dir", "C:/arg", "--idle-secs=0", "--log", "-", "--weights-mirror", "http://127.0.0.1:9/w"], &env).unwrap();
        assert_eq!(c.models_dir, Some(PathBuf::from("C:/arg")));
        assert_eq!(c.idle_secs, 0);
        assert_eq!(c.ort_dir, Some(PathBuf::from("C:/ort")));
        assert_eq!(c.mirror.as_deref(), Some("http://127.0.0.1:9/w"));
        assert_eq!(c.log, LogTarget::Stderr);
        assert!(c.cpu);
        assert_eq!(c.log_path(), None);
        // P8b
        let c = run(&["--vram-budget=12"], &[("EFFECTCRAFT_VRAM_BUDGET", "0.5")]).unwrap();
        assert_eq!(c.vram_budget, Some(crate::memory::Budget::Bytes(12_000_000_000)));
        assert_eq!(run(&[], &[("EFFECTCRAFT_VRAM_BUDGET", "0.5")]).unwrap().vram_budget, Some(crate::memory::Budget::Permille(500)));
    }

    #[test]
    fn empty_variables_count_as_unset() {
        let c = run(&[], &[("EFFECTCRAFT_MODELS_DIR", ""), ("EFFECTCRAFT_ML_CPU", "0")]).unwrap();
        assert_eq!(c.models_dir, None);
        assert!(!c.cpu);
    }

    #[test]
    fn bad_arguments_are_errors_not_panics() {
        assert!(run(&["--models-dir"], &[]).unwrap_err().contains("needs a value"));
        assert!(run(&["--idle-secs", "soon"], &[]).unwrap_err().contains("whole number"));
        assert!(run(&["--frobnicate"], &[]).unwrap_err().contains("unknown argument"));
        assert!(run(&[], &[("EFFECTCRAFT_ML_IDLE_SECS", "x")]).is_err());
        assert!(run(&["--vram-budget", "most"], &[]).unwrap_err().contains("budget"));
        assert!(run(&[], &[("EFFECTCRAFT_VRAM_BUDGET", "-2")]).is_err());
        assert_eq!(Config::parse(args(&["--help"]), |_| None), Ok(Parsed::Help));
        assert_eq!(Config::parse(args(&["--version"]), |_| None), Ok(Parsed::Version));
    }

    #[test]
    fn the_default_log_lives_under_local_app_data() {
        let p = default_log_path(|k| (k == "LOCALAPPDATA").then(|| OsString::from("C:/Users/x/AppData/Local")));
        assert_eq!(p, PathBuf::from("C:/Users/x/AppData/Local").join("Hollistic").join("logs").join("ml-worker.log"));
        assert!(default_log_path(|_| None).ends_with("Hollistic/logs/ml-worker.log"));
    }

    /// The optimised ONNX copies live in the local app data folder (never
    /// the models folder).
    #[test]
    fn the_onnx_copies_live_in_local_app_data() {
        let p = default_onnx_cache_dir(|k| (k == "LOCALAPPDATA").then(|| OsString::from("C:/Users/x/AppData/Local")));
        assert_eq!(p, PathBuf::from("C:/Users/x/AppData/Local").join("Hollistic").join("ml-cache").join("onnx"));
        let m = run(&["--models-dir", "D:/models"], &[]).unwrap();
        assert!(!p.starts_with(m.models_dir.unwrap()));
        // Hollistic: a portable copy's editor points the worker at its own folder.
        let env = |k: &str| match k {
            "LOCALAPPDATA" => Some(OsString::from("C:/Users/x/AppData/Local")),
            "EFFECTCRAFT_ONNX_CACHE" => Some(OsString::from("E:/Hollistic/HollisticData/ml-cache/onnx")),
            _ => None,
        };
        assert_eq!(default_onnx_cache_dir(env), PathBuf::from("E:/Hollistic/HollisticData/ml-cache/onnx"));
        let empty = |k: &str| match k {
            "LOCALAPPDATA" => Some(OsString::from("C:/Users/x/AppData/Local")),
            "EFFECTCRAFT_ONNX_CACHE" => Some(OsString::new()),
            _ => None,
        };
        assert_eq!(default_onnx_cache_dir(empty), p, "an empty variable keeps the default");
    }

    /// `--costs` wins over `EFFECTCRAFT_ML_COSTS`; `-` keeps no file; the default
    /// lives next to the logs folder.
    #[test]
    fn the_cost_table_file_is_configurable() {
        assert_eq!(run(&[], &[]).unwrap().costs, CostsTarget::Default);
        assert_eq!(run(&["--costs", "C:/c.json"], &[("EFFECTCRAFT_ML_COSTS", "C:/env.json")]).unwrap().costs, CostsTarget::File("C:/c.json".into()));
        assert_eq!(run(&[], &[("EFFECTCRAFT_ML_COSTS", "C:/env.json")]).unwrap().costs, CostsTarget::File("C:/env.json".into()));
        let off = run(&["--costs=-"], &[]).unwrap();
        assert_eq!((off.costs.clone(), off.costs_path()), (CostsTarget::Off, None));
        assert_eq!(run(&["--costs", "C:/c.json"], &[]).unwrap().costs_path(), Some(PathBuf::from("C:/c.json")));
        assert!(run(&["--costs"], &[]).unwrap_err().contains("needs a value"));
        let p = default_costs_path(|k| (k == "LOCALAPPDATA").then(|| OsString::from("C:/Users/x/AppData/Local")));
        assert_eq!(p, PathBuf::from("C:/Users/x/AppData/Local").join("Hollistic").join("ml-costs.json"));
    }

    /// The host's reason for the CPU: argument or variable, and it means `--cpu`.
    #[test]
    fn a_cpu_reason_asks_for_the_cpu() {
        let c = run(&[], &[("EFFECTCRAFT_ML_CPU_REASON", "CUDA DLLs missing (x.dll)")]).unwrap();
        assert!(c.cpu);
        assert_eq!(c.cpu_reason.as_deref(), Some("CUDA DLLs missing (x.dll)"));
        let c = run(&["--cpu-reason", "why"], &[]).unwrap();
        assert!(c.cpu && c.cpu_reason.as_deref() == Some("why"));
        let c = run(&["--cpu"], &[]).unwrap();
        assert!(c.cpu && c.cpu_reason.is_none());
    }

    /// A misspelt allowance key (`cpu_threads`) is an error, not "unlimited".
    #[test]
    fn an_unknown_allowance_key_is_refused() {
        let e = run(&["--allowance", r#"{"cpu_threads":6}"#], &[]).unwrap_err();
        assert!(e.contains("cpu_threads") && e.contains("cpuThreads"), "{e}");
        assert!(run(&["--allowance", "[1]"], &[]).unwrap_err().contains("JSON object"));
        assert_eq!(run(&["--allowance", r#"{"cpuThreads":6}"#], &[]).unwrap().allowance.cpu_threads, Some(6));
    }

    /// The hardware allowance arrives as JSON (the host's `EFFECTCRAFT_ALLOWANCE`);
    /// none is Automatic, and a bad one is an error, not a panic.
    #[test]
    fn the_hardware_allowance_is_json() {
        use effectcraft_ml_protocol::Allowance;
        assert_eq!(run(&[], &[]).unwrap().allowance, Allowance::default());
        let c = run(&[], &[("EFFECTCRAFT_ALLOWANCE", r#"{"vram":8589934592,"gpuPercent":50,"cpuThreads":4}"#)]).unwrap();
        assert_eq!(c.allowance, Allowance { vram: Some(8 << 30), gpu_percent: Some(50), cpu_threads: Some(4), ..Allowance::default() });
        assert_eq!(run(&["--allowance", "{}"], &[("EFFECTCRAFT_ALLOWANCE", r#"{"gpuPercent":50}"#)]).unwrap().allowance, Allowance::default());
        assert!(run(&[], &[("EFFECTCRAFT_ALLOWANCE", "lots")]).unwrap_err().contains("hardware allowance"));
    }
}
