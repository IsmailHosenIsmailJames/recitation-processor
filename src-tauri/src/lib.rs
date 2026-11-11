use std::net::TcpStream;
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::Manager;

pub struct BackendProcess(pub Arc<Mutex<Option<Child>>>);

fn is_backend_running() -> bool {
    TcpStream::connect("127.0.0.1:8000").is_ok()
}

fn spawn_backend() -> Option<Child> {
    if is_backend_running() {
        println!("Backend is already running on 127.0.0.1:8000");
        return None;
    }

    println!("Starting recitation-processor backend...");

    // Determine path to python executable
    let venv_python = std::path::Path::new("../.venv/bin/python");
    let cmd = if venv_python.exists() {
        Command::new(venv_python)
            .args(["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"])
            .current_dir("..")
            .spawn()
    } else {
        // In production release sidecar or fallback
        Command::new("python3")
            .args(["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"])
            .current_dir("..")
            .spawn()
    };

    match cmd {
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

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let child_process = spawn_backend();
    let backend_state = BackendProcess(Arc::new(Mutex::new(child_process)));

    // Spawn a quick background thread to wait until backend is ready
    let _ = thread::spawn(|| {
        for _ in 0..60 {
            if is_backend_running() {
                println!("Backend is ready on 127.0.0.1:8000");
                break;
            }
            thread::sleep(Duration::from_millis(500));
        }
    });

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
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::ExitRequested { .. } = event {
            let state = app_handle.state::<BackendProcess>();
            let mut proc = state.0.lock().unwrap();
            if let Some(mut child) = proc.take() {
                println!("Cleanly terminating backend child process...");
                let _ = child.kill();
            }
        }
    });
}
