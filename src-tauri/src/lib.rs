use std::env;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::Manager;

pub struct BackendProcess(pub Arc<Mutex<Option<Child>>>);

fn is_backend_running() -> bool {
    TcpStream::connect("127.0.0.1:8000").is_ok()
}

fn has_backend_dir(dir: &Path) -> bool {
    dir.join("backend").join("main.py").exists()
}

fn venv_python_in(dir: &Path) -> Option<PathBuf> {
    let candidates = if cfg!(windows) {
        vec![dir.join(".venv").join("Scripts").join("python.exe")]
    } else {
        vec![
            dir.join(".venv").join("bin").join("python"),
            dir.join(".venv").join("bin").join("python3"),
        ]
    };
    candidates.into_iter().find(|p| p.exists())
}

fn compile_time_repo_root() -> Option<PathBuf> {
    option_env!("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .and_then(|p| p.parent().map(Path::to_path_buf))
}

fn resolve_backend_root(resource_dir: Option<&Path>) -> Option<(PathBuf, bool)> {
    // 1. Explicit override
    if let Ok(custom_root) = env::var("RECITATION_PROCESSOR_ROOT") {
        let p = PathBuf::from(custom_root);
        if has_backend_dir(&p) {
            return Some((p, false));
        }
    }

    // 2. Development mode (`tauri dev` running from `src-tauri/`)
    let dev_root = PathBuf::from("..");
    if has_backend_dir(&dev_root) {
        let abs = env::current_dir()
            .map(|c| c.join(&dev_root))
            .unwrap_or(dev_root);
        return Some((abs, false));
    }

    // 3. Bundled Tauri resources (installed .app / .exe / Linux package)
    if let Some(res_dir) = resource_dir {
        if has_backend_dir(res_dir) {
            return Some((res_dir.to_path_buf(), true));
        }
    }

    // 4. Executable-adjacent directory (portable builds)
    if let Ok(exe_path) = env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            if has_backend_dir(exe_dir) {
                return Some((exe_dir.to_path_buf(), false));
            }
            if let Some(parent) = exe_dir.parent() {
                if has_backend_dir(parent) {
                    return Some((parent.to_path_buf(), false));
                }
            }
        }
    }

    // 5. Fallback to compile-time repo root on the build machine
    if let Some(repo_root) = compile_time_repo_root() {
        if has_backend_dir(&repo_root) {
            return Some((repo_root, false));
        }
    }

    None
}

fn resolve_python_executable(backend_root: &Path, app_data_dir: Option<&Path>) -> PathBuf {
    if let Ok(custom_py) = env::var("RECITATION_PYTHON") {
        let p = PathBuf::from(custom_py);
        if p.exists() {
            return p;
        }
    }

    if let Some(py) = venv_python_in(backend_root) {
        return py;
    }

    if let Some(data_dir) = app_data_dir {
        if let Some(py) = venv_python_in(data_dir) {
            return py;
        }
    }

    if let Some(repo_root) = compile_time_repo_root() {
        if let Some(py) = venv_python_in(&repo_root) {
            return py;
        }
    }

    if cfg!(windows) {
        PathBuf::from("python")
    } else {
        for candidate in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3"] {
            let p = PathBuf::from(candidate);
            if p.exists() {
                return p;
            }
        }
        PathBuf::from("python3")
    }
}

fn build_augmented_path(python_exe: &Path) -> String {
    let mut entries: Vec<String> = Vec::new();
    if let Some(py_dir) = python_exe.parent() {
        if !py_dir.as_os_str().is_empty() {
            entries.push(py_dir.to_string_lossy().to_string());
        }
    }

    #[cfg(not(windows))]
    {
        entries.push("/opt/homebrew/bin".to_string());
        entries.push("/usr/local/bin".to_string());
        if let Ok(home) = env::var("HOME") {
            entries.push(format!("{}/.local/bin", home));
            entries.push(format!("{}/.cargo/bin", home));
        }
    }

    if let Ok(existing) = env::var("PATH") {
        if !existing.is_empty() {
            entries.push(existing);
        }
    }

    let sep = if cfg!(windows) { ";" } else { ":" };
    entries.join(sep)
}

fn spawn_backend(resource_dir: Option<&Path>, app_data_dir: Option<&Path>) -> Option<Child> {
    if is_backend_running() {
        println!("Backend is already running on 127.0.0.1:8000");
        return None;
    }

    let Some((backend_root, is_bundled)) = resolve_backend_root(resource_dir) else {
        eprintln!("Failed to locate recitation-processor backend directory");
        return None;
    };

    let python_exe = resolve_python_executable(&backend_root, app_data_dir);
    println!(
        "Starting recitation-processor backend using {} in {}",
        python_exe.display(),
        backend_root.display()
    );

    let mut cmd = Command::new(&python_exe);
    cmd.args([
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ])
    .current_dir(&backend_root)
    .env("PATH", build_augmented_path(&python_exe));

    if is_bundled {
        if let Some(data_dir) = app_data_dir {
            let _ = std::fs::create_dir_all(data_dir);
            cmd.env("RECITATION_DATA_DIR", data_dir);
        }
    }

    if env::var_os("RECITATION_MODELS_DIR").is_none() {
        if let Some(repo_root) = compile_time_repo_root() {
            if repo_root.join("models").exists() {
                cmd.env("RECITATION_MODELS_DIR", repo_root);
            }
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.spawn() {
        Ok(child) => {
            println!("Backend process spawned with PID {}", child.id());
            Some(child)
        }
        Err(e) => {
            eprintln!("Failed to spawn backend process: {}", e);
            None
        }
    }
}

fn terminate_backend(app_handle: &tauri::AppHandle) {
    let state = app_handle.state::<BackendProcess>();
    let mut proc = state.0.lock().unwrap();
    if let Some(mut child) = proc.take() {
        println!("Cleanly terminating backend child process...");
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend_state = BackendProcess(Arc::new(Mutex::new(None)));

    let app = tauri::Builder::default()
        .manage(backend_state)
        .setup(|app| {
            if cfg!(debug_assertions) {
                app.handle().plugin(
                    tauri_plugin_log::Builder::default()
                        .level(log::LevelFilter::Info)
                        .build(),
                )?;
            }

            let resource_dir = app.path().resource_dir().ok();
            let app_data_dir = app.path().app_data_dir().ok();

            let child_process =
                spawn_backend(resource_dir.as_deref(), app_data_dir.as_deref());
            {
                let state = app.state::<BackendProcess>();
                let mut proc = state.0.lock().unwrap();
                *proc = child_process;
            }

            let _ = thread::spawn(|| {
                for _ in 0..60 {
                    if is_backend_running() {
                        println!("Backend is ready on 127.0.0.1:8000");
                        break;
                    }
                    thread::sleep(Duration::from_millis(500));
                }
            });

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| match event {
        tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
            terminate_backend(app_handle);
        }
        _ => {}
    });
}
