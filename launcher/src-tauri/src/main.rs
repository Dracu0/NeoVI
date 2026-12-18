#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bindings;
mod config;
mod cpu;
mod hardware;
mod mods;
mod pcsetup;
mod process;
mod runtimes;
mod save_import;
mod settings;
mod updater;

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use config::{Config, LaunchOptions, validate_path};
use serde::Serialize;
use settings::Values;
use tauri::{
    AppHandle, Manager, RunEvent, State, WindowEvent, async_runtime,
    menu::{Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
};

#[derive(Clone)]
struct Launcher {
    base: PathBuf,
    operations: Arc<Mutex<()>>,
    settings_io: Arc<Mutex<bool>>,
    runner: process::Runner,
    in_tray: Arc<AtomicBool>,
    tray_stop_item: Arc<Mutex<Option<MenuItem<tauri::Wry>>>>,
    preloaded_bootstrap: Arc<Mutex<Option<async_runtime::JoinHandle<Bootstrap>>>>,
    preloaded_hardware: Arc<Mutex<Option<async_runtime::JoinHandle<hardware::Hardware>>>>,
}

type Reply<T> = std::result::Result<T, String>;

fn reply<T>(result: Result<T>) -> Reply<T> {
    result.map_err(|error| format!("{error:#}"))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Bootstrap {
    app_version: String,
    repo: &'static str,
    build_id: &'static str,
    core_build_id: Option<String>,
    paired_core_exe: Option<PathBuf>,
    core_auto_updated_from: Option<PathBuf>,
    system_language: Option<String>,
    config: Config,
    config_path: PathBuf,
    default_launch: LaunchOptions,
    single_key_actions: &'static [&'static str],
    definitions: Vec<settings::Definition>,
    notice: Option<String>,
}

fn build_bootstrap(base: &Path) -> Bootstrap {
    let build_id = env!("NEOVI_BUILD_ID");
    let (config, paired_core_exe, core_build_id, core_auto_updated_from, notice) =
        match Config::load_with_notice(base) {
            Ok((config, paired, core_id, prev)) => (config, paired, core_id, prev, None),
            Err(error) => {
                let config = Config::initial(base);
                let beside = std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().map(Path::to_owned));
                let paired = config::paired_core_exe(beside.as_deref(), Some(build_id));
                let core_id = if config.paths.larp_exe.as_os_str().is_empty() {
                    None
                } else if paired.as_ref().is_some_and(|p| {
                    p.canonicalize().ok() == config.paths.larp_exe.canonicalize().ok()
                }) {
                    Some(build_id.to_owned())
                } else {
                    updater::history::file_build_id(&config.paths.larp_exe)
                };
                (config, paired, core_id, None, Some(format!("{error:#}")))
            }
        };
    Bootstrap {
        app_version: updater::CURRENT_VERSION.to_owned(),
        repo: updater::REPO,
        build_id,
        core_build_id,
        paired_core_exe,
        core_auto_updated_from,
        system_language: config::system_language(),
        config,
        config_path: base.join("launcher-config.json"),
        default_launch: LaunchOptions::default(),
        single_key_actions: bindings::SINGLE_KEY_ACTIONS,
        definitions: settings::definitions(),
        notice,
    }
}

#[tauri::command]
async fn bootstrap(state: State<'_, Launcher>) -> Reply<Bootstrap> {
    let preloaded = state
        .preloaded_bootstrap
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(handle) = preloaded
        && let Ok(boot) = handle.await
    {
        return Ok(boot);
    }
    let base = state.base.clone();
    Ok(async_runtime::spawn_blocking(move || build_bootstrap(&base))
        .await
        .unwrap_or_else(|_| build_bootstrap(&state.base)))
}

#[tauri::command]
async fn hardware_info(state: State<'_, Launcher>) -> Reply<hardware::Hardware> {
    let preloaded = state
        .preloaded_hardware
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(handle) = preloaded
        && let Ok(hw) = handle.await
    {
        return Ok(hw);
    }
    Ok(async_runtime::spawn_blocking(hardware::detect)
        .await
        .unwrap_or_else(|_| hardware::detect()))
}

#[tauri::command]
async fn memory_info() -> hardware::MemoryInfo {
    async_runtime::spawn_blocking(hardware::memory)
        .await
        .unwrap_or_else(|_| hardware::memory())
}

#[tauri::command]
async fn core_build_id(larp_exe: PathBuf) -> Option<String> {
    if larp_exe.as_os_str().is_empty() {
        return None;
    }
    async_runtime::spawn_blocking(move || updater::history::file_build_id(&larp_exe))
        .await
        .ok()
        .flatten()
}

#[tauri::command]
async fn check_path(key: String, path: PathBuf) -> Reply<()> {
    async_runtime::spawn_blocking(move || reply(validate_path(&key, &path)))
        .await
        .map_err(|e| format!("Path check task failed: {e}"))?
}

// The mutex serializes saves. A transition to frozen waits for the last
// writer, then releases the mutex so a late IPC cannot block the UI thread
// (including CloseRequested) during a download.
fn settings_write(io: &Mutex<bool>) -> Reply<std::sync::MutexGuard<'_, bool>> {
    let frozen = io.lock().unwrap();
    if *frozen {
        return Err("An update is in progress".into());
    }
    Ok(frozen)
}

fn freeze_for_update<T>(io: &Mutex<bool>, update: impl FnOnce() -> Result<T>) -> Result<T> {
    *io.lock().unwrap() = true;
    let result = update();
    // On success the replacement process owns settings from now on.
    if result.is_err() {
        *io.lock().unwrap() = false;
    }
    result
}

#[test]
fn updater_drains_saves_rejects_late_writes_and_reopens_only_on_failure() {
    let io = Mutex::new(false);
    let writer = settings_write(&io).unwrap();
    std::thread::scope(|scope| {
        let child = scope.spawn(|| freeze_for_update(&io, || -> Result<()> {
            assert!(settings_write(&io).is_err());
            anyhow::bail!("simulated update failure")
        }));
        assert!(!child.is_finished());
        drop(writer);
        assert!(child.join().unwrap().is_err());
    });
    assert!(settings_write(&io).is_ok());
    freeze_for_update(&io, || Ok(())).unwrap();
    assert!(settings_write(&io).is_err());
}

#[tauri::command]
async fn save_config(state: State<'_, Launcher>, config: Config) -> Reply<()> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = settings_write(&state.settings_io)?;
        reply(config.save(&state.base))
    })
    .await
    .map_err(|e| format!("Save config task failed: {e}"))?
}

#[tauri::command]
async fn load_settings(state: State<'_, Launcher>, data_dir: PathBuf) -> Reply<Values> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = state.settings_io.lock().unwrap();
        reply(config::data_dir(&data_dir).and_then(|dir| settings::load(&dir)))
    })
    .await
    .map_err(|e| format!("Load settings task failed: {e}"))?
}

#[tauri::command]
async fn save_settings(state: State<'_, Launcher>, data_dir: PathBuf, changes: Values) -> Reply<Values> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = settings_write(&state.settings_io)?;
        reply(config::data_dir(&data_dir).and_then(|dir| settings::save(&dir, &changes)))
    })
    .await
    .map_err(|e| format!("Save settings task failed: {e}"))?
}

#[tauri::command]
async fn load_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    game_dir: PathBuf,
) -> Reply<bindings::BindingsPayload> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = state.settings_io.lock().unwrap();
        let target = bindings::resolve_path(&bindings_path, &game_dir, &state.base);
        reply(bindings::load(&target))
    })
    .await
    .map_err(|e| format!("Load bindings task failed: {e}"))?
}

#[tauri::command]
async fn save_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    game_dir: PathBuf,
    bindings: bindings::Bindings,
) -> Reply<bindings::BindingsPayload> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = settings_write(&state.settings_io)?;
        let target = bindings::resolve_path(&bindings_path, &game_dir, &state.base);
        reply(bindings::save(&target, bindings))
    })
    .await
    .map_err(|e| format!("Save bindings task failed: {e}"))?
}

#[tauri::command]
async fn reset_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    game_dir: PathBuf,
) -> Reply<bindings::BindingsPayload> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        let _lock = settings_write(&state.settings_io)?;
        let target = bindings::resolve_path(&bindings_path, &game_dir, &state.base);
        reply(bindings::reset(&target))
    })
    .await
    .map_err(|e| format!("Reset bindings task failed: {e}"))?
}

#[tauri::command]
fn start_process(
    app: AppHandle,
    state: State<'_, Launcher>,
    config: Config,
    kind: process::Kind,
    changes: Values,
) -> Reply<()> {
    let _operation = state
        .operations
        .try_lock()
        .map_err(|_| "Runtime installation is in progress".to_owned())?;
    let _settings = state.settings_io.lock().unwrap();
    reply(state.runner.start(app, &state.base, config, kind, changes))
}

#[tauri::command]
fn stop_process(state: State<'_, Launcher>) -> Reply<()> {
    reply(state.runner.stop())
}

#[tauri::command]
fn process_snapshot(state: State<'_, Launcher>) -> process::Snapshot {
    state.runner.snapshot()
}

#[tauri::command]
async fn runtime_status(larp_exe: PathBuf) -> Reply<Vec<runtimes::Status>> {
    async_runtime::spawn_blocking(move || {
        let root = process::runtime_dir(&larp_exe).ok();
        runtimes::list(root.as_deref())
    })
    .await
    .map_err(|error| error.to_string())
}

fn runtime_operation(
    state: &Launcher,
    exe: &Path,
    action: impl FnOnce(&Path) -> Result<()>,
) -> Result<Vec<runtimes::Status>> {
    let _operation = state
        .operations
        .try_lock()
        .map_err(|_| anyhow::anyhow!("An installation is already in progress"))?;
    ensure!(
        !state.runner.busy(),
        "Stop the current LARP operation before installing runtimes"
    );
    let root = process::runtime_dir(exe)?;
    action(&root)?;
    Ok(runtimes::list(Some(&root)))
}

#[tauri::command]
async fn install_runtimes(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
    id: Option<String>,
) -> Reply<Vec<runtimes::Status>> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply(runtime_operation(&state, &larp_exe, |root| {
            runtimes::install(&app, root, id.as_deref())
        }))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn import_runtime(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
    id: String,
    files: Vec<PathBuf>,
) -> Reply<Vec<runtimes::Status>> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply(runtime_operation(&state, &larp_exe, |root| {
            runtimes::import(&app, root, &id, &files)
        }))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn check_update() -> Reply<updater::UpdateInfo> {
    async_runtime::spawn_blocking(|| reply(updater::check()))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn previous_releases() -> Reply<Vec<updater::UpdateInfo>> {
    async_runtime::spawn_blocking(|| reply(updater::previous_releases()))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn install_update(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
    version: Option<String>,
) -> Reply<updater::UpdateInfo> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply((|| {
            let _operation = state
                .operations
                .try_lock()
                .map_err(|_| anyhow::anyhow!("Another installation or update is already in progress"))?;
            ensure!(
                !state.runner.busy(),
                "Stop NeoVI before installing an update"
            );
            freeze_for_update(&state.settings_io, || {
                updater::install_and_restart(&app, &state.base, &larp_exe, version.as_deref())
            })
        })())
    })
    .await
    .map_err(|error| error.to_string())?
}

/// Community links the launcher may open. Only these fixed URLs are accepted.
const COMMUNITY_LINKS: &[(&str, &str)] = &[
    ("github", "https://github.com/Dracu0/NeoVI"),
    ("issues", "https://github.com/Dracu0/NeoVI/issues"),
    ("larpcity-releases", "https://github.com/larpcity/larp/releases"),
    ("nvidia-driver", "https://www.nvidia.com/en-us/geforce/drivers/"),
    ("windows-security", "windowsdefender://threatsettings"),
];

/// The folder `neovi.exe` runs from (its runtimes, the MFG ini), or the
/// launcher's own folder when neovi.exe is not chosen yet.
fn runtime_root(state: &Launcher, config: &Config) -> PathBuf {
    process::runtime_dir(&config.paths.larp_exe).unwrap_or_else(|_| state.base.clone())
}

#[tauri::command]
async fn pc_checks(state: State<'_, Launcher>, config: Config, console: String, texture: String) -> Reply<Vec<pcsetup::Check>> {
    let root = runtime_root(&state, &config);
    async_runtime::spawn_blocking(move || pcsetup::run_checks(&config, &root, &console, &texture))
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn pc_fix(state: State<'_, Launcher>, config: Config, id: String) -> Reply<String> {
    let root = runtime_root(&state, &config);
    let result = async_runtime::spawn_blocking(move || pcsetup::apply(&id, &config, &root))
        .await
        .map_err(|error| error.to_string())?;
    reply(result)
}

#[tauri::command]
async fn find_saves(data_dir: PathBuf, extra: Option<PathBuf>) -> Vec<pcsetup::SaveSource> {
    async_runtime::spawn_blocking(move || pcsetup::find_saves(&data_dir, extra.as_deref()))
        .await
        .unwrap_or_default()
}

#[tauri::command]
async fn import_saves(state: State<'_, Launcher>, source: PathBuf, data_dir: PathBuf) -> Reply<String> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        // Match start_process's lock order and hold both locks through the swap.
        let _operation = state
            .operations
            .try_lock()
            .map_err(|_| "Another launcher operation is in progress".to_owned())?;
        let _settings = state.settings_io.lock().unwrap();
        if state.runner.busy() {
            return Err("Stop the current operation before importing saves.".into());
        }
        reply(save_import::import_saves(&source, &data_dir))
    })
    .await
    .map_err(|e| format!("Import saves task failed: {e}"))?
}

#[tauri::command]
fn open_link(name: String) -> Reply<()> {
    reply((|| {
        let url = COMMUNITY_LINKS
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, url)| *url)
            .context("Unknown link")?;
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(url)
            .spawn()
            .context("Opening the link in your browser")?;
        Ok(())
    })())
}

#[tauri::command]
async fn list_mods(config: Config) -> mods::ModList {
    async_runtime::spawn_blocking(move || mods::list(&config))
        .await
        .unwrap_or_else(|_| mods::ModList {
            folders: Vec::new(),
            mods: Vec::new(),
            vise: None,
            no_mods: false,
            warnings: Vec::new(),
        })
}

// Serialize changes with Play, shader preparation, save imports and updates.
fn change_mod<T>(state: &Launcher, change: impl FnOnce() -> Result<T>) -> Reply<T> {
    let _operation = state.operations.try_lock()
        .map_err(|_| "Another launcher operation is in progress".to_owned())?;
    if state.runner.busy() {
        return Err("Stop the current operation before changing mods.".into());
    }
    reply(change())
}

#[tauri::command]
async fn check_mods_dir(config: Config, path: PathBuf) -> Reply<PathBuf> {
    async_runtime::spawn_blocking(move || reply(mods::validate_extra_dir(&config, &path)))
        .await
        .map_err(|e| format!("Check mods folder task failed: {e}"))?
}

#[tauri::command]
async fn toggle_mod(state: State<'_, Launcher>, config: Config, path: PathBuf, enabled: bool) -> Reply<PathBuf> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || change_mod(&state, || mods::set_enabled(&config, &path, enabled)))
        .await
        .map_err(|e| format!("Toggle mod task failed: {e}"))?
}

#[tauri::command]
async fn toggle_vise(state: State<'_, Launcher>, config: Config, enabled: bool) -> Reply<()> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || change_mod(&state, || mods::set_vise_enabled(&config, enabled)))
        .await
        .map_err(|e| format!("Toggle VISE task failed: {e}"))?
}

#[tauri::command]
async fn toggle_vise_item(state: State<'_, Launcher>, config: Config, kind: String, name: String, enabled: bool) -> Reply<()> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || change_mod(&state, || mods::set_vise_item_enabled(&config, &kind, &name, enabled)))
        .await
        .map_err(|e| format!("Toggle VISE item task failed: {e}"))?
}

#[tauri::command]
fn open_mods_folder(config: Config, kind: String) -> Reply<()> {
    reply((|| {
        let dir = mods::open_target(&config, &kind)?;
        open_directory(&dir)
    })())
}

fn open_directory(path: &Path) -> Result<()> {
    let explorer = std::env::var_os("WINDIR")
        .map(PathBuf::from)
        .context("The Windows folder could not be located")?
        .join("explorer.exe");
    process::command(explorer)
        .arg(path)
        .spawn()
        .with_context(|| format!("Opening {}", path.display()))?;
    Ok(())
}

#[tauri::command]
fn open_logs(state: State<'_, Launcher>) -> Reply<()> {
    let logs = state.base.join("logs");
    reply(fs::create_dir_all(&logs).context("Creating the logs folder").and_then(|_| open_directory(&logs)))
}

#[tauri::command]
fn open_cache(path: PathBuf) -> Reply<()> {
    reply((|| {
        validate_path("cacheDir", &path)?;
        ensure!(path.is_dir(), "The cache folder does not exist yet. Prepare shaders first.");
        open_directory(&path)
    })())
}

#[test]
fn open_cache_rejects_missing_or_relative_paths_without_creating_them() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing");
    assert!(open_cache(missing.clone()).is_err());
    assert!(!missing.exists());
    assert!(open_cache(PathBuf::from(".")).is_err());
}

/// The build's identity (`build.rs`), kept in the executable as
/// `NEOVI-BUILD-ID:<id>;` for scripts/build-release.ps1 to check.
#[used]
static BUILD_ID: &str = concat!("NEOVI-BUILD-ID:", env!("NEOVI_BUILD_ID"), ";");

#[cfg(windows)]
fn window_error_message(error: &str, runtime_available: bool) -> String {
    let mut message = format!("NeoVI could not open the launcher window.\n\n{error}");
    if !runtime_available {
        message.push_str(
            "\n\nThe launcher uses Microsoft Edge WebView2 to display its interface. \
             Windows could not detect the runtime. Install or repair the Evergreen WebView2 Runtime, \
             then reopen the launcher.\n\nhttps://developer.microsoft.com/en-us/microsoft-edge/webview2/",
        );
    }
    message
}

#[cfg(windows)]
fn show_window_error(error: &tauri::Error) {
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
    use windows::core::{HSTRING, w};

    let message = window_error_message(&error.to_string(), tauri::webview_version().is_ok());
    // The webview failed to open, so there is no parent window or web UI to show this error.
    unsafe {
        let _ = MessageBoxW(None, &HSTRING::from(message), w!("NeoVI Launcher"), MB_OK | MB_ICONERROR);
    }
}

#[cfg(all(test, windows))]
#[test]
fn webview_guidance_only_appears_when_runtime_detection_fails() {
    let missing = window_error_message("window creation failed", false);
    assert!(missing.contains("window creation failed"));
    assert!(missing.contains("Evergreen WebView2 Runtime"));
    let other = window_error_message("access denied", true);
    assert!(other.contains("access denied"));
    assert!(!other.contains("WebView2"));
}

const TRAY_ID: &str = "main-tray";

pub(crate) fn is_in_tray(app: &AppHandle) -> bool {
    app.try_state::<Launcher>()
        .is_some_and(|state| state.in_tray.load(Ordering::Acquire))
}

fn build_main_window(app: &AppHandle) -> tauri::Result<tauri::WebviewWindow> {
    let base = app.state::<Launcher>().base.clone();
    let webview_data = base.join("webview");
    let _ = fs::create_dir_all(&webview_data);
    let window = &app.config().app.windows[0];
    let result = tauri::WebviewWindowBuilder::from_config(app, window)?
        .data_directory(webview_data)
        .build();
    #[cfg(windows)]
    if let Err(error) = &result {
        show_window_error(error);
    }
    result
}

pub(crate) fn open_main_window(app: &AppHandle) {
    if let Some(state) = app.try_state::<Launcher>() {
        state.in_tray.store(false, Ordering::Release);
    }
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(window) = handle.get_webview_window("main") {
            let _ = window.unminimize();
            let _ = window.show();
            let _ = window.set_focus();
        } else if let Ok(window) = build_main_window(&handle) {
            let _ = window.show();
            let _ = window.set_focus();
        }
    });
}

pub(crate) fn enter_tray_mode(app: &AppHandle) {
    if let Some(state) = app.try_state::<Launcher>() {
        state.in_tray.store(true, Ordering::Release);
    }
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(window) = handle.get_webview_window("main") {
            let _ = window.destroy();
        }
    });
}

pub(crate) fn sync_tray_state(app: &AppHandle, active: bool, playing: bool) {
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(state) = handle.try_state::<Launcher>()
            && let Some(item) = state
                .tray_stop_item
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
        {
            let _ = item.set_enabled(active);
            let _ = item.set_text(if playing { "Stop Game" } else { "Stop Operation" });
        }
        if let Some(tray) = handle.tray_by_id(TRAY_ID) {
            let tooltip = if playing {
                "NeoVI — Game running (click to open)"
            } else if active {
                "NeoVI — Working… (click to open)"
            } else {
                "NeoVI"
            };
            let _ = tray.set_tooltip(Some(tooltip));
        }
    });
}

fn setup_tray(app: &tauri::App) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "tray-open", "Open NeoVI", true, None::<&str>)?;
    let stop = MenuItem::with_id(app, "tray-stop", "Stop Game", false, None::<&str>)?;
    let logs = MenuItem::with_id(app, "tray-logs", "Open Logs Folder", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "tray-quit", "Quit NeoVI", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &stop, &logs, &sep, &quit])?;

    *app.state::<Launcher>()
        .tray_stop_item
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(stop);

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .tooltip("NeoVI")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray-open" => open_main_window(app),
            "tray-stop" => {
                let _ = app.state::<Launcher>().runner.stop();
            }
            "tray-logs" => {
                let logs = app.state::<Launcher>().base.join("logs");
                let _ = fs::create_dir_all(&logs).and_then(|_| {
                    open_directory(&logs).map_err(std::io::Error::other)
                });
            }
            "tray-quit" => {
                if !updater::begin_close() {
                    return;
                }
                let state = app.state::<Launcher>();
                state.in_tray.store(false, Ordering::Release);
                let _ = state.runner.stop();
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| match event {
            TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            }
            | TrayIconEvent::DoubleClick {
                button: MouseButton::Left,
                ..
            } => open_main_window(tray.app_handle()),
            _ => {}
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }
    builder.build(app)?;
    Ok(())
}

fn main() {
    // Keep the release identity in stripped ELF binaries under linker GC.
    #[cfg(target_os = "linux")]
    std::hint::black_box(concat!(
        "NEOVI-SOURCE:",
        env!("NEOVI_SOURCE_COMMIT"),
        ":",
        env!("CARGO_PKG_VERSION"),
        ";"
    ));
    std::hint::black_box(BUILD_ID);
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            std::thread::spawn(updater::cleanup_old_launcher);
            let legacy = Path::new("F:/UserData/larp-launcher");
            let exe_dir = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_owned));
            let portable = exe_dir.clone().filter(|dir| portable_directory(dir));
            let base = if let Some(dir) = portable {
                dir
            } else if use_legacy_directory(legacy, cfg!(debug_assertions)) {
                legacy.to_owned()
            } else {
                let dir = app.path().app_config_dir()?;
                migrate_legacy_app_config(&dir, exe_dir.as_deref());
                dir
            };
            // Preload config + core build ID + hardware detection on background
            // threads in parallel with WebView2 initialization so `bootstrap`
            // and `hardware_info` return immediately once the frontend mounts.
            let preload_base = base.clone();
            let preloaded_bootstrap = async_runtime::spawn_blocking(move || build_bootstrap(&preload_base));
            let preloaded_hardware = async_runtime::spawn_blocking(hardware::detect);
            let webview_data = base.join("webview");
            fs::create_dir_all(&webview_data)?;
            app.manage(Launcher {
                base,
                operations: Arc::default(),
                settings_io: Arc::default(),
                runner: process::Runner::default(),
                in_tray: Arc::new(AtomicBool::new(false)),
                tray_stop_item: Arc::new(Mutex::new(None)),
                preloaded_bootstrap: Arc::new(Mutex::new(Some(preloaded_bootstrap))),
                preloaded_hardware: Arc::new(Mutex::new(Some(preloaded_hardware))),
            });
            let _ = setup_tray(app);
            build_main_window(app.handle())?;
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let state = window.state::<Launcher>();
                if state.runner.playing() {
                    api.prevent_close();
                    enter_tray_mode(window.app_handle());
                    return;
                }
                if !updater::begin_close() {
                    api.prevent_close();
                    return;
                }
                state.in_tray.store(false, Ordering::Release);
                let _ = state.runner.stop();
            }
        })
        .invoke_handler(tauri::generate_handler![
            bootstrap,
            hardware_info,
            memory_info,
            core_build_id,
            check_path,
            save_config,
            load_settings,
            save_settings,
            load_bindings,
            save_bindings,
            reset_bindings,
            start_process,
            stop_process,
            process_snapshot,
            runtime_status,
            install_runtimes,
            import_runtime,
            check_update,
            previous_releases,
            install_update,
            open_logs,
            open_cache,
            list_mods,
            check_mods_dir,
            toggle_mod,
            open_mods_folder,
            toggle_vise,
            toggle_vise_item,
            open_link,
            pc_checks,
            pc_fix,
            find_saves,
            import_saves,
        ])
        .build(tauri::generate_context!())
        .expect("NeoVI Launcher failed to start")
        .run(|app, event| {
            if let RunEvent::ExitRequested { api, code, .. } = event
                && code.is_none()
                && is_in_tray(app)
            {
                api.prevent_exit();
            }
        });
}

// Preserve existing installations without selecting a developer-specific drive
// on a new player's PC just because a folder happens to exist there.
fn use_legacy_directory(dir: &Path, debug: bool) -> bool {
    dir.join("launcher-config.json").is_file() || (debug && dir.parent().is_some_and(Path::is_dir))
}

#[test]
fn release_only_reuses_an_existing_legacy_configuration() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("larp-launcher");
    assert!(use_legacy_directory(&old, true));
    assert!(!use_legacy_directory(&old, false));
    fs::create_dir(&old).unwrap();
    assert!(!use_legacy_directory(&old, false));
    fs::write(old.join("launcher-config.json"), b"{}").unwrap();
    assert!(use_legacy_directory(&old, false));
}

fn portable_directory(dir: &Path) -> bool {
    dir.join("launcher-config.json").is_file()
        || dir.join("neovi-portable.txt").is_file()
        || dir.join("vodka-portable.txt").is_file()
}

/// Copy the configuration from `app.skuza.vodka` while preserving configured
/// paths for the game, saves, and cache. Repoint a legacy core executable to
/// `neovi.exe` next to it or beside the running launcher when available.
fn migrate_legacy_app_config(base: &Path, exe_dir: Option<&Path>) {
    let dest = base.join("launcher-config.json");
    if dest.exists() {
        return;
    }
    let Some(legacy_dir) = base.parent().map(|p| p.join("app.skuza.vodka")) else {
        return;
    };
    let src = legacy_dir.join("launcher-config.json");
    if !src.is_file() {
        return;
    }
    if fs::create_dir_all(base).is_err() {
        return;
    }
    let Ok(bytes) = fs::read(&src) else {
        return;
    };
    let rewritten = serde_json::from_slice::<config::Config>(&bytes).ok().and_then(|mut cfg| {
        let mut changed = config::migrate_core_exe(&mut cfg.paths, exe_dir);
        if !changed
            && let Some(dir) = exe_dir
            && cfg
                .paths
                .larp_exe
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("vodka.exe") || n.eq_ignore_ascii_case("larp.exe"))
        {
            let beside_neovi = dir.join("neovi.exe");
            if beside_neovi.is_file() {
                cfg.paths.larp_exe = beside_neovi;
                changed = true;
            }
        }
        // Use the NeoVI preset when the legacy configuration has no custom theme colors.
        if cfg.theme.colors.is_empty() && cfg.theme.preset != "neovi" {
            cfg.theme.preset = "neovi".into();
            changed = true;
        }
        if changed {
            serde_json::to_vec_pretty(&cfg).ok()
        } else {
            None
        }
    });
    let payload = rewritten.as_deref().unwrap_or(&bytes);
    let _ = fs::write(dest, payload);
}

#[test]
fn portable_mode_accepts_a_marker_or_an_existing_configuration() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    assert!(!portable_directory(dir));
    let marker = dir.join("neovi-portable.txt");
    fs::write(&marker, b"").unwrap();
    assert!(portable_directory(dir));
    assert!(!dir.join("launcher-config.json").exists());
    fs::remove_file(&marker).unwrap();
    fs::create_dir(&marker).unwrap();
    assert!(!portable_directory(dir));
    let legacy_marker = dir.join("vodka-portable.txt");
    fs::write(&legacy_marker, b"").unwrap();
    assert!(portable_directory(dir));
    fs::remove_file(&legacy_marker).unwrap();
    fs::write(dir.join("launcher-config.json"), b"{}").unwrap();
    assert!(portable_directory(dir));
}

#[test]
fn migrates_app_skuza_vodka_config_and_repoints_vodka_exe_to_neovi_exe() {
    let temp = tempfile::tempdir().unwrap();
    let appdata = temp.path().join("roaming");
    let old_dir = appdata.join("app.skuza.vodka");
    let new_dir = appdata.join("app.neovi.launcher");
    let dist = temp.path().join("dist");
    fs::create_dir_all(&old_dir).unwrap();
    fs::create_dir_all(&dist).unwrap();
    let neovi_exe = dist.join("neovi.exe");
    fs::write(&neovi_exe, b"neovi").unwrap();

    let mut cfg = config::Config::default();
    cfg.paths.game_dir = temp.path().join("game");
    cfg.paths.larp_exe = temp.path().join("old-install").join("vodka.exe");
    cfg.theme.preset = "zinc".into();
    fs::write(
        old_dir.join("launcher-config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    migrate_legacy_app_config(&new_dir, Some(&dist));
    let migrated: config::Config =
        serde_json::from_slice(&fs::read(new_dir.join("launcher-config.json")).unwrap()).unwrap();
    assert_eq!(migrated.paths.game_dir, cfg.paths.game_dir);
    assert_eq!(migrated.paths.larp_exe, neovi_exe);
    assert_eq!(migrated.theme.preset, "neovi");
}
