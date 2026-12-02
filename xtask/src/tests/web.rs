use std::{
    env,
    ffi::OsString,
    fs,
    io::{Read, Write},
    net::{Ipv4Addr, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};

use super::{
    Options, PageResult, Platform, Server, WaitEnd, chrome_candidates, content_type,
    evidence_label, feature_scope_problems, find_in_path, join_within, kill_tree,
    locate_wasm_bindgen, locked_wasm_bindgen_version, parse_chrome_version, parse_cli_version,
    parse_console_line, resolve_target, selected_key_problems, split_page_label,
    tree_enables_webgpu, wait_for_result,
};

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn scratch(name: &str) -> PathBuf {
    let directory = env::temp_dir().join(format!("gust-web-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

const ORIGIN: &str = "http://127.0.0.1:5000/";

/// A console line as Chrome writes it (format taken from the m4.g2 probe logs).
fn console(message: &str, source: &str) -> String {
    format!("[38276:35040:1101/184646.088:INFO:CONSOLE:6] \"{message}\", source: {source} (212)")
}

// ---------------------------------------------------------------------------------------------------------------
// Options

#[test]
fn options_take_every_flag() {
    let options = Options::parse(&strings(&[
        "--wasm-bindgen",
        "tools/wasm-bindgen",
        "--chrome",
        "chrome",
        "--timeout-secs",
        "7",
        "--chrome-arg",
        "--use-webgpu-adapter=swiftshader",
        "--chrome-arg",
        "--no-sandbox",
    ]))
    .unwrap();
    assert_eq!(
        options,
        Options {
            wasm_bindgen: Some(PathBuf::from("tools/wasm-bindgen")),
            chrome: Some(PathBuf::from("chrome")),
            timeout_secs: Some(7),
            chrome_args: strings(&["--use-webgpu-adapter=swiftshader", "--no-sandbox"]),
            tree_only: false,
        }
    );
    assert_eq!(options.timeout(), Duration::from_secs(7));
    assert_eq!(
        Options::parse(&[]).unwrap().timeout(),
        Duration::from_secs(90)
    );
}

#[test]
fn tree_only_is_a_mode_of_its_own() {
    assert_eq!(
        Options::parse(&strings(&["--tree-only"])).unwrap(),
        Options {
            tree_only: true,
            ..Options::default()
        }
    );
    for args in [
        &["--tree-only", "--chrome", "c"][..],
        &["--timeout-secs", "5", "--tree-only"],
        &["--tree-only", "--chrome-arg", "--x"],
        &["--wasm-bindgen", "w", "--tree-only"],
    ] {
        let error = Options::parse(&strings(args)).unwrap_err();
        assert!(
            error.contains("--tree-only takes no other flag"),
            "{args:?}: {error}"
        );
    }
    let error = Options::parse(&strings(&["--tree-only", "--tree-only"])).unwrap_err();
    assert!(error.contains("--tree-only was given twice"), "{error}");
}

#[test]
fn options_refuse_what_is_not_understood() {
    let cases: [(&[&str], &str); 7] = [
        (&["--bogus"], "unknown argument `--bogus`"),
        (&["stray"], "unknown argument `stray`"),
        (&["--chrome"], "--chrome needs a value"),
        (&["--chrome", ""], "--chrome needs a value"),
        (
            &["--chrome", "a", "--chrome", "b"],
            "--chrome was given twice",
        ),
        (&["--timeout-secs", "0"], "positive whole number, not `0`"),
        (
            &["--timeout-secs", "soon"],
            "positive whole number, not `soon`",
        ),
    ];
    for (args, expected) in cases {
        let error = Options::parse(&strings(args)).unwrap_err();
        assert!(error.contains(expected), "{args:?}: {error}");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Versions

#[test]
fn the_locked_version_is_read_from_the_exact_package_name() {
    let lock = "[[package]]\nname = \"wasm-bindgen-futures\"\nversion = \"0.4.77\"\n\n[[package]]\nname = \"wasm-bindgen\"\nversion = \"0.2.127\"\ndependencies = [\n \"cfg-if\",\n]\n\n[[package]]\nname = \"wasm-bindgen-macro\"\nversion = \"0.2.127\"\n";
    assert_eq!(locked_wasm_bindgen_version(lock).unwrap(), "0.2.127");
    // A checkout with CRLF line endings reads the same.
    assert_eq!(
        locked_wasm_bindgen_version(&lock.replace('\n', "\r\n")).unwrap(),
        "0.2.127"
    );
}

#[test]
fn the_locked_version_refuses_zero_two_or_an_unreadable_entry() {
    let none = "[[package]]\nname = \"wasm-bindgen-futures\"\nversion = \"0.4.77\"\n";
    assert!(
        locked_wasm_bindgen_version(none)
            .unwrap_err()
            .contains("no wasm-bindgen package")
    );
    let two = "[[package]]\nname = \"wasm-bindgen\"\nversion = \"0.2.127\"\n\n[[package]]\nname = \"wasm-bindgen\"\nversion = \"0.2.99\"\n";
    let error = locked_wasm_bindgen_version(two).unwrap_err();
    assert!(
        error.contains("several wasm-bindgen versions (0.2.127, 0.2.99)"),
        "{error}"
    );
    let broken = "[[package]]\nname = \"wasm-bindgen\"\nsource = \"x\"\n";
    assert!(
        locked_wasm_bindgen_version(broken)
            .unwrap_err()
            .contains("without a version")
    );
}

#[test]
fn the_cli_version_is_the_second_word_of_a_wasm_bindgen_line() {
    assert_eq!(
        parse_cli_version("wasm-bindgen 0.2.127\n").as_deref(),
        Some("0.2.127")
    );
    assert_eq!(
        parse_cli_version("wasm-bindgen 0.2.127 (abcdef 2026-01-01)").as_deref(),
        Some("0.2.127")
    );
    for text in [
        "",
        "wasm-bindgen",
        "wasm-pack 0.2.127",
        "0.2.127",
        "wasm-bindgen ;rm",
    ] {
        assert_eq!(parse_cli_version(text), None, "{text:?}");
    }
}

#[test]
fn chrome_versions_are_dotted_numbers_only() {
    assert_eq!(
        parse_chrome_version("Google Chrome 156.0.8078.74 \n").as_deref(),
        Some("156.0.8078.74")
    );
    assert_eq!(
        parse_chrome_version("156.0.8078.74\r\n").as_deref(),
        Some("156.0.8078.74")
    );
    for text in ["", "Google Chrome", "156", "1.2.3.4.5", "a.b.c", "1..2"] {
        assert_eq!(parse_chrome_version(text), None, "{text:?}");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tools

#[test]
fn a_tool_is_found_with_or_without_the_executable_suffix() {
    let first = scratch("path-first");
    let second = scratch("path-second");
    fs::write(
        second.join(format!("wasm-bindgen{}", env::consts::EXE_SUFFIX)),
        b"x",
    )
    .unwrap();
    let path = env::join_paths([first.as_path(), second.as_path()]).unwrap();
    assert_eq!(
        find_in_path("wasm-bindgen", &path),
        Some(second.join(format!("wasm-bindgen{}", env::consts::EXE_SUFFIX)))
    );
    assert_eq!(find_in_path("other", &path), None);
    // An empty PATH entry means the current directory to some shells; it is skipped, never searched.
    let with_empty = env::join_paths([Path::new(""), first.as_path()]).unwrap();
    assert_eq!(find_in_path("wasm-bindgen", &with_empty), None);
    let _ = fs::remove_dir_all(first);
    let _ = fs::remove_dir_all(second);
}

#[test]
fn chrome_is_looked_for_in_the_standard_places_of_each_platform() {
    let variables = |name: &str| match name {
        "ProgramFiles" => Some(OsString::from("C:/PF")),
        "LOCALAPPDATA" => Some(OsString::from("C:/Local")),
        "PATH" => Some(env::join_paths(["/usr/bin", "/opt/bin"]).unwrap()),
        _ => None,
    };
    assert_eq!(
        chrome_candidates(Platform::Windows, &variables),
        vec![
            PathBuf::from("C:/PF/Google/Chrome/Application/chrome.exe"),
            PathBuf::from("C:/Local/Google/Chrome/Application/chrome.exe"),
        ]
    );
    assert_eq!(
        chrome_candidates(Platform::Mac, &variables),
        vec![PathBuf::from(
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )]
    );
    let other = chrome_candidates(Platform::Other, &variables);
    assert_eq!(other.len(), 8);
    assert_eq!(other[0], PathBuf::from("/usr/bin/google-chrome"));
    assert_eq!(other[1], PathBuf::from("/opt/bin/google-chrome"));
    assert_eq!(other[7], PathBuf::from("/opt/bin/chromium-browser"));
    assert!(chrome_candidates(Platform::Other, &|_| None).is_empty());
    // An empty variable or PATH entry would be a path relative to the current directory; it is never a candidate.
    assert!(chrome_candidates(Platform::Windows, &|_| Some(OsString::new())).is_empty());
    assert!(chrome_candidates(Platform::Other, &|_| Some(OsString::new())).is_empty());
}

#[test]
fn the_evidence_label_names_the_browser_and_marks_software_adapters() {
    assert_eq!(
        evidence_label(Some("156.0.8078.74"), "nvidia blackwell"),
        "Gpu (WebGPU, Chrome 156.0.8078.74, nvidia blackwell)"
    );
    assert_eq!(
        evidence_label(Some("156.0.8078.74"), "google swiftshader"),
        "Gpu (software, WebGPU, Chrome 156.0.8078.74, google swiftshader)"
    );
    assert_eq!(
        evidence_label(None, "amd rdna-3"),
        "Gpu (WebGPU, Chrome unknown version, amd rdna-3)"
    );
}

// ---------------------------------------------------------------------------------------------------------------
// The result line

#[test]
fn a_console_line_with_the_ok_message_from_our_server_is_a_result() {
    let line = console(
        "GUST_OK nvidia blackwell",
        "http://127.0.0.1:5000/web_vector_add.js",
    );
    assert_eq!(
        parse_console_line(&line, ORIGIN),
        Some(PageResult::Ok {
            label: "nvidia blackwell".into()
        })
    );
    let line = console(
        "GUST_FAIL read-back failed: \"map\" error",
        "http://127.0.0.1:5000/",
    );
    assert_eq!(
        parse_console_line(&line, ORIGIN),
        Some(PageResult::Fail {
            reason: "read-back failed: \"map\" error".into()
        })
    );
}

#[test]
fn only_an_exact_result_message_from_our_own_origin_counts() {
    let source = "http://127.0.0.1:5000/index.html";
    // Same text, wrong origin: another port that starts with the same digits, another host, a file.
    for foreign in [
        "http://127.0.0.1:50001/index.html",
        "http://localhost:5000/index.html",
        "file:///C:/page.html",
        "wasm://wasm/web.wasm-0018cdaa",
    ] {
        assert_eq!(
            parse_console_line(&console("GUST_OK nvidia blackwell", foreign), ORIGIN),
            None,
            "{foreign}"
        );
    }
    // Same origin, not a result message.
    for message in [
        "GUST_OKAY nvidia blackwell",
        "GUST_OK",
        "GUST_OK   ",
        "GUST_FAILED x",
        "xGUST_OK nvidia blackwell",
        " GUST_OK nvidia blackwell",
        "PANIC panicked at library/std/src/sys/time/unsupported.rs:13:9",
        "The powerPreference option is currently ignored when calling requestAdapter() on Windows.",
    ] {
        assert_eq!(
            parse_console_line(&console(message, source), ORIGIN),
            None,
            "{message}"
        );
    }
    // Not a console line at all, even though the text is a result.
    for line in [
        "GUST_OK nvidia blackwell",
        "[1:2:1101/1.5:ERROR:chrome\\x.cc:1] \"GUST_OK a b\", source: http://127.0.0.1:5000/ (1)",
        "[1:2:1101/1.5:INFO:CONSOLE:6] GUST_OK a b, source: http://127.0.0.1:5000/ (1)",
        "[1:2:1101/1.5:INFO:CONSOLE:6] \"GUST_OK a b\" source: http://127.0.0.1:5000/ (1)",
        "",
    ] {
        assert_eq!(parse_console_line(line, ORIGIN), None, "{line}");
    }
}

fn channel_with(lines: &[String]) -> (mpsc::Sender<String>, mpsc::Receiver<String>) {
    let (sender, receiver) = mpsc::channel();
    for line in lines {
        sender.send(line.clone()).unwrap();
    }
    (sender, receiver)
}

#[test]
fn the_wait_returns_the_first_result_and_keeps_the_lines_before_it() {
    let (_sender, receiver) = channel_with(&[
        "[1:2:3:ERROR:noise] x".to_owned(),
        console("GUST_FAIL boom", "http://127.0.0.1:5000/a.js"),
        console("GUST_OK nvidia blackwell", "http://127.0.0.1:5000/a.js"),
    ]);
    let (result, end, tail) = wait_for_result(
        &receiver,
        Instant::now() + Duration::from_secs(30),
        ORIGIN,
        &mut || true,
    );
    assert_eq!(end, WaitEnd::Result);
    assert_eq!(
        result,
        Some(PageResult::Fail {
            reason: "boom".into()
        })
    );
    assert_eq!(tail.len(), 2);
}

#[test]
fn the_wait_gives_up_at_the_deadline_when_nothing_is_logged() {
    // The sender stays alive and Chrome counts as running, like a page that never logs.
    let (_sender, receiver) = channel_with(&[
        "[1:2:3:INFO:CONSOLE:1] \"hello\", source: http://127.0.0.1:5000/ (1)".to_owned(),
    ]);
    let started = Instant::now();
    let (result, end, tail) = wait_for_result(
        &receiver,
        started + Duration::from_millis(400),
        ORIGIN,
        &mut || true,
    );
    assert_eq!((result, end), (None, WaitEnd::TimedOut));
    assert!(started.elapsed() >= Duration::from_millis(400));
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(tail.len(), 1);
}

#[test]
fn the_wait_notices_a_browser_that_ended_and_still_reads_what_it_wrote() {
    // Stream ended.
    let (sender, receiver) = channel_with(&["[1:2:3:ERROR:noise] x".to_owned()]);
    drop(sender);
    let deadline = Instant::now() + Duration::from_secs(30);
    let (result, end, _) = wait_for_result(&receiver, deadline, ORIGIN, &mut || true);
    assert_eq!((result, end), (None, WaitEnd::BrowserGone));
    // Process gone but the pipe still open (a grandchild holds it), with no result written.
    let (_sender, receiver) = channel_with(&[]);
    let (result, end, _) = wait_for_result(&receiver, deadline, ORIGIN, &mut || false);
    assert_eq!((result, end), (None, WaitEnd::BrowserGone));
}

// ---------------------------------------------------------------------------------------------------------------
// The server

#[test]
fn only_plain_file_names_are_served() {
    let cases = [
        ("/", Some("index.html")),
        ("/index.html", Some("index.html")),
        ("/web_vector_add_bg.wasm", Some("web_vector_add_bg.wasm")),
        ("/a.js?v=1", Some("a.js")),
        ("/a.js#frag", Some("a.js")),
        ("/?x", Some("index.html")),
        ("/..", None),
        ("/../Cargo.toml", None),
        ("/sub/a.js", None),
        ("/sub/", None),
        ("/%2e%2e/x", None),
        ("/a%20b", None),
        ("/.hidden", None),
        ("/a\\b", None),
        ("/C:/x", None),
        ("/a b", None),
        ("a.js", None),
        ("", None),
        ("http://evil/a.js", None),
        ("*", None),
    ];
    for (target, expected) in cases {
        assert_eq!(resolve_target(target).as_deref(), expected, "{target:?}");
    }
}

#[test]
fn files_get_the_content_type_their_extension_needs() {
    assert_eq!(content_type("index.html"), "text/html; charset=utf-8");
    assert_eq!(content_type("a.js"), "text/javascript; charset=utf-8");
    assert_eq!(content_type("a_bg.wasm"), "application/wasm");
    assert_eq!(content_type("m.JSON"), "application/json");
    assert_eq!(content_type("x"), "application/octet-stream");
}

fn request(server: &Server, raw: &str) -> (String, String, Vec<u8>) {
    let mut stream = TcpStream::connect(server.addr()).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream.write_all(raw.as_bytes()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("a complete response head");
    let head = String::from_utf8(response[..split].to_vec()).unwrap();
    let status = head.lines().next().unwrap().to_owned();
    (status, head, response[split + 4..].to_vec())
}

#[test]
fn the_server_binds_loopback_and_serves_only_get_of_plain_files() {
    let directory = scratch("server");
    fs::write(directory.join("index.html"), "<p>page</p>").unwrap();
    fs::write(directory.join("a_bg.wasm"), [0u8, 0x61, 0x73, 0x6d]).unwrap();
    fs::write(directory.join(".hidden"), "secret").unwrap();
    fs::create_dir_all(directory.join("sub")).unwrap();
    fs::write(directory.join("sub").join("x.js"), "x").unwrap();
    let mut server = Server::start(directory.clone()).unwrap();
    assert_eq!(server.addr().ip(), Ipv4Addr::LOCALHOST);
    assert_ne!(server.addr().port(), 0);
    assert_eq!(
        server.origin(),
        format!("http://127.0.0.1:{}/", server.addr().port())
    );

    let (status, head, body) = request(&server, "GET / HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert!(
        head.contains("Content-Type: text/html; charset=utf-8"),
        "{head}"
    );
    assert!(head.contains("Content-Length: 11"), "{head}");
    assert_eq!(body, b"<p>page</p>");

    let (status, head, body) = request(&server, "GET /a_bg.wasm?v=2 HTTP/1.1\r\n\r\n");
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert!(head.contains("Content-Type: application/wasm"), "{head}");
    assert_eq!(body, [0u8, 0x61, 0x73, 0x6d]);

    for target in [
        "/missing.js",
        "/.hidden",
        "/sub/x.js",
        "/sub",
        "/../index.html",
        "/%2e%2e/index.html",
    ] {
        let (status, _, body) = request(&server, &format!("GET {target} HTTP/1.1\r\n\r\n"));
        assert_eq!(status, "HTTP/1.1 404 Not Found", "{target}");
        assert_eq!(body, b"not found", "{target}");
    }
    let (status, _, _) = request(&server, "POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
    assert_eq!(status, "HTTP/1.1 405 Method Not Allowed");

    assert_eq!(
        server.served(),
        strings(&[
            "GET /",
            "GET /a_bg.wasm",
            "GET /missing.js",
            "GET /.hidden",
            "GET /sub/x.js",
            "GET /sub",
            "GET /../index.html",
            "GET /%2e%2e/index.html",
            "POST /",
        ])
    );

    // After `stop` the server has dropped its listener and answers nothing. The test does not assume the port stays
    // free: another test's server (the tests run in one process, on ephemeral loopback ports) may have been given the
    // freed port, and a connect to it succeeds (CI run 42557064111). So the first assertion reads the server's own state
    // (the accept thread, which owns the listener, has ended). The request that follows goes to whoever holds the
    // port, if anyone does; either way this server must not have recorded it: a server whose `stop` did not stop would
    // answer, and record the request before it writes the response.
    let address = server.addr();
    let served_before = server.served();
    assert!(
        !server.listener_closed(),
        "the listener is open before stop"
    );
    server.stop();
    assert!(
        server.listener_closed(),
        "the listener is closed after stop"
    );
    if let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_secs(2)) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
        let _ = stream.write_all(b"GET /after-stop HTTP/1.1\r\n\r\n");
        let _ = stream.read_to_end(&mut Vec::new());
    }
    assert_eq!(
        server.served(),
        served_before,
        "the stopped server answered a request"
    );
    let _ = fs::remove_dir_all(directory);
}

#[test]
fn an_idle_connection_does_not_block_other_requests() {
    // Chrome opens speculative connections that send nothing.
    let directory = scratch("server-idle");
    fs::write(directory.join("index.html"), "ok").unwrap();
    let mut server = Server::start(directory.clone()).unwrap();
    let _idle = TcpStream::connect(server.addr()).unwrap();
    let started = Instant::now();
    let (status, _, body) = request(&server, "GET / HTTP/1.1\r\n\r\n");
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(body, b"ok");
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
    server.stop();
    let _ = fs::remove_dir_all(directory);
}

// ---------------------------------------------------------------------------------------------------------------
// Killing Chrome

#[test]
fn kill_tree_ends_a_running_child_and_returns() {
    let mut command = if cfg!(windows) {
        let mut command = Command::new("powershell");
        command.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Sleep -Seconds 120",
        ]);
        command
    } else {
        let mut command = Command::new("sleep");
        command.arg("120");
        command
    };
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert!(child.try_wait().unwrap().is_none(), "the sleeper runs");
    let started = Instant::now();
    kill_tree(&mut child);
    assert!(started.elapsed() < Duration::from_secs(30));
    assert!(child.try_wait().unwrap().is_some(), "the child is gone");
}

// ---------------------------------------------------------------------------------------------------------------
// The feature guard

/// The shape of `cargo tree --locked --workspace -e features -i wgpu` (box drawing; `--charset ascii` differs).
const HOST_TREE: &str = "wgpu v30.0.1\n├── wgpu feature \"std\"\n│   └── gust-compute-wgpu v0.1.0 (path)\n├── wgpu feature \"vulkan\"\n│   └── gust-compute-wgpu v0.1.0 (path) (*)\n└── wgpu feature \"wgsl\"\n    └── gust-compute-wgpu v0.1.0 (path) (*)\n";

const WASM_TREE: &str = "wgpu v30.0.1\n├── wgpu feature \"std\"\n│   └── gust-compute-wgpu v0.1.0 (path)\n├── wgpu feature \"webgpu\"\n│   └── gust-compute-wgpu v0.1.0 (path) (*)\n└── wgpu feature \"wgsl\"\n    └── gust-compute-wgpu v0.1.0 (path) (*)\n";

#[test]
fn the_guard_finds_the_webgpu_feature_line_in_either_drawing() {
    assert!(!tree_enables_webgpu(HOST_TREE));
    assert!(tree_enables_webgpu(WASM_TREE));
    assert!(tree_enables_webgpu(
        "wgpu v30.0.1\n|-- wgpu feature \"webgpu\"\n"
    ));
    assert!(tree_enables_webgpu(
        "wgpu v30.0.1\n`-- wgpu feature \"webgpu\"\r\n"
    ));
    assert!(tree_enables_webgpu(
        "├── wgpu feature \"webgpu\" (command-line)\n"
    ));
    // Other crates' features, other wgpu features and mentions in a path are not the feature.
    for tree in [
        "wgpu-types feature \"webgpu\"\n",
        "wgpu feature \"webgpu-extra\"\n",
        "└── gust-compute-wgpu v0.1.0 (C:/x/wgpu feature \"webgpu\")\n",
        "",
    ] {
        assert!(!tree_enables_webgpu(tree), "{tree:?}");
    }
}

#[test]
fn the_guard_passes_only_for_webgpu_on_wasm32_alone() {
    assert_eq!(
        feature_scope_problems(HOST_TREE, WASM_TREE),
        Vec::<String>::new()
    );
    // Mutation d: the host build gains the feature.
    let gained = feature_scope_problems(WASM_TREE, WASM_TREE);
    assert_eq!(gained.len(), 1, "{gained:?}");
    assert!(gained[0].contains("a host build enables the wgpu `webgpu` feature"));
    // The control: no wasm32 feature means the browser has no backend, and the guard must not pass vacuously.
    let missing = feature_scope_problems(HOST_TREE, HOST_TREE);
    assert_eq!(missing.len(), 1, "{missing:?}");
    assert!(missing[0].contains("wasm32 build does not enable"));
    // A host tree without wgpu proves nothing.
    let empty = feature_scope_problems("", WASM_TREE);
    assert_eq!(empty.len(), 1, "{empty:?}");
    assert!(empty[0].contains("does not show wgpu at all"));
}

// ---------------------------------------------------------------------------------------------------------------
// Bounded joins

#[test]
fn join_within_waits_for_a_thread_that_ends_and_gives_up_on_one_that_does_not() {
    let quick = std::thread::spawn(|| 7);
    assert!(join_within(quick, Duration::from_secs(5)));

    let (release, hold) = mpsc::channel::<()>();
    let stuck = std::thread::spawn(move || {
        let _ = hold.recv();
    });
    let started = Instant::now();
    assert!(!join_within(stuck, Duration::from_millis(150)));
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    // Let the left-behind thread end.
    drop(release);
}

// ---------------------------------------------------------------------------------------------------------------
// The committed artifacts of the example

/// The five committed copies of the kernels fixture's artifact, the web example's among them (its own test below also
/// compares its manifest and file set). Each holds the kernel's WGSL and reflection under the same file names; the
/// manifests of the others are not compared here, because the crate fixtures and the UI sets keep a manifest of their
/// own.
const ARTIFACT_COPIES: [&str; 5] = [
    "examples/web-vector-add/gust-artifacts",
    "tests/ui/profile-native-artifact/gust-artifacts",
    "tests/ui/profile-native-no-manifest/gust-artifacts",
    "crates/gust/tests/fixtures/precompiled",
    "crates/gust-wgpu/tests/fixtures/precompiled",
];

#[test]
fn all_five_committed_copies_of_the_precompiled_artifact_are_byte_copies_of_the_kernels_fixture() {
    // m4.r re-blessed every set and only the web copy was byte-checked, so a copy left stale passed
    // `verify_artifact` (which reads its own pair of files) until a test happened to use it. One source, five copies:
    // a stale one fails here and names itself.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let source = root.join("tests/precompiled/kernels/gust-artifacts");
    let mut artifact_files: Vec<String> = fs::read_dir(&source)
        .unwrap_or_else(|error| panic!("{}: {error}", source.display()))
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name != "manifest.json")
        .collect();
    artifact_files.sort();
    // The split's key is the `key` of the manifest entry that carries `split_of`; the body's is what `split_of` names.
    let manifest = fs::read_to_string(source.join("manifest.json")).unwrap();
    let mut last_key = None;
    let mut split_key = None;
    let mut body_key = None;
    for line in manifest.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("\"key\": \"") {
            last_key = rest.split('"').next().map(str::to_owned);
        } else if let Some(rest) = line.strip_prefix("\"split_of\": \"") {
            body_key = rest.split('"').next().map(str::to_owned);
            split_key = last_key.clone();
        }
    }
    let (split_key, body_key) = (
        split_key.expect("the kernels fixture manifest has a split entry"),
        body_key.expect("the kernels fixture manifest has a split_of"),
    );
    // The body's pair and its split's pair (D209); every file of both is copied byte for byte below.
    assert_eq!(
        artifact_files.len(),
        4,
        "the kernels fixture holds a WGSL and a reflection file for the body and for its split: {artifact_files:?}"
    );
    for copy in ARTIFACT_COPIES {
        for name in &artifact_files {
            let path = root.join(copy).join(name);
            // The split's pair (D209) is blessed with the sets `cargo gust build` writes; the three fixtures below
            // predate it and hold the body's pair only. Every other copy holds both pairs, byte for byte.
            let body_only = [
                "tests/ui/profile-native-no-manifest/gust-artifacts",
                "crates/gust/tests/fixtures/precompiled",
                "crates/gust-wgpu/tests/fixtures/precompiled",
            ]
            .contains(&copy);
            if body_only && !name.starts_with(&body_key) {
                assert!(
                    name.starts_with(&split_key),
                    "{name} is neither the body's ({body_key}) nor the split's ({split_key}) file"
                );
                assert!(
                    !path.exists(),
                    "{copy}/{name}: a body-only fixture holds a split file"
                );
                continue;
            }
            let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{copy}/{name}: {error}"));
            assert!(
                bytes == fs::read(source.join(name)).unwrap(),
                "{copy}/{name} differs from tests/precompiled/kernels/gust-artifacts/{name}: re-copy it from there"
            );
        }
    }
}

#[test]
fn the_web_example_artifacts_are_a_byte_copy_of_the_precompiled_fixtures() {
    // The example cannot regenerate them (a browser build never runs Slang, and on the host the crate is empty), so the
    // copy has to follow the fixture: m4.r's re-bless of tests/precompiled/kernels/gust-artifacts must re-copy it.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let source = root.join("tests/precompiled/kernels/gust-artifacts");
    let copy = root.join("examples/web-vector-add/gust-artifacts");
    let names = |directory: &Path| {
        let mut names: Vec<String> = fs::read_dir(directory)
            .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let expected = names(&source);
    assert!(!expected.is_empty(), "no artifacts in {}", source.display());
    // The example may hold more kernels than the fixture (its own `#[gpu_fn] fn`, whose pair `cargo gust build` writes
    // beside the fixture's): every file of the fixture is there, byte for byte, and the manifest lists at least the
    // fixture's kernel entries, each verbatim in its schema 2 form (manifest.json itself differs by the extra entries,
    // and by the schema: once the example holds a pixel kernel (mx.w) its manifest is schema 2, where every entry
    // names its shape, and the fixture stays schema 1).
    let copied = names(&copy);
    for name in &expected {
        assert!(
            copied.contains(name),
            "examples/web-vector-add/gust-artifacts lacks {name} of tests/precompiled/kernels/gust-artifacts"
        );
        if name != "manifest.json" {
            assert_eq!(
                fs::read(copy.join(name)).unwrap(),
                fs::read(source.join(name)).unwrap(),
                "{name} differs: re-copy tests/precompiled/kernels/gust-artifacts/* into examples/web-vector-add/gust-artifacts/"
            );
        }
    }
    let entries = |directory: &Path| -> Vec<String> {
        let text = fs::read_to_string(directory.join("manifest.json"))
            .unwrap()
            .replace("\r\n", "\n");
        let body = text
            .split_once("\"kernels\": [\n")
            .unwrap()
            .1
            .split_once("\n  ],")
            .unwrap()
            .0
            .to_owned();
        body.split("\n    },\n")
            .map(|entry| entry.trim_end_matches("\n    }").to_owned())
            .collect()
    };
    let held = entries(&copy);
    // The fixture is schema 1 (no shape keys), the example schema 2 (every entry ends in its "shape"). The fixture's
    // entry in its schema 2 form is the same text plus a grid shape, and it must be there exactly.
    for entry in entries(&source) {
        // Keys are sorted, so `shape` comes before the `split_of` of a split's entry.
        let schema_2 = match entry.split_once(",\n      \"split_of\"") {
            Some((head, tail)) => {
                format!("{head},\n      \"shape\": \"grid\",\n      \"split_of\"{tail}")
            }
            None => format!("{entry},\n      \"shape\": \"grid\""),
        };
        assert!(
            held.contains(&schema_2),
            "the manifest of the example lacks this kernel entry of the fixture, with \"shape\": \"grid\": {schema_2}"
        );
    }
    // The example's own kernels: the pixel form (mx.w) is there with the shape "pixel", and no entry names another.
    let pixel: Vec<&String> = held
        .iter()
        .filter(|entry| entry.ends_with(",\n      \"shape\": \"pixel\""))
        .collect();
    assert_eq!(
        pixel.len(),
        1,
        "the example holds one pixel kernel (add_pixel): {held:?}"
    );
    assert!(
        pixel[0].contains("\"entry_point\": \"gpu_vector_add_add_pixel\""),
        "the pixel entry is the entry point of vector_add::add_pixel: {}",
        pixel[0]
    );
    for entry in &held {
        let entry = entry
            .split_once(",\n      \"split_of\"")
            .map_or(entry.as_str(), |split| split.0);
        assert!(
            entry.ends_with(",\n      \"shape\": \"grid\"")
                || entry.ends_with(",\n      \"shape\": \"pixel\""),
            "every entry of a schema 2 manifest ends in its shape: {entry}"
        );
    }
    // What follows the kernel list is the fixture's (a Slang drift is not hidden), except that the schema is 2 because
    // an entry has "shape": "pixel", and exactly then.
    let after_kernels = |directory: &Path| -> String {
        let text = fs::read_to_string(directory.join("manifest.json")).unwrap();
        text.replace("\r\n", "\n")
            .split_once("\n  ],")
            .unwrap()
            .1
            .to_owned()
    };
    // Both manifests are schema 4 since D209 (an entry has `split_of`), which already covers the shape keys.
    let fixture_tail = after_kernels(&source);
    assert!(
        fixture_tail.contains("\"schema\": 4,"),
        "the fixture is schema 4: {fixture_tail}"
    );
    assert_eq!(
        after_kernels(&copy),
        fixture_tail,
        "the schema and slang fields of the example's manifest differ from the fixture's"
    );
}

#[test]
fn a_wasm_bindgen_that_is_not_on_path_is_refused_with_the_install_command() {
    let empty = scratch("no-wasm-bindgen");
    let path = env::join_paths([empty.as_path()]).unwrap();
    let error = locate_wasm_bindgen(&Options::default(), "0.2.99", Some(path)).unwrap_err();
    assert!(error.contains("wasm-bindgen is not on PATH"), "{error}");
    assert!(error.contains("--version 0.2.99"), "{error}");
    let unset = locate_wasm_bindgen(&Options::default(), "0.2.99", None).unwrap_err();
    assert!(unset.contains("wasm-bindgen is not on PATH"), "{unset}");
    let _ = fs::remove_dir_all(empty);
}

// ---- the selected key (m8.e) ----

/// The committed manifest of the example, which the check compares the page's selected keys with.
fn example_manifest() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(super::MANIFEST_PATH);
    fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .replace("\r\n", "\n")
}

const PAGE_LABEL: &str = "nvidia blackwell | selected vector_add.add_pixel=05f35ef1abaf4118:-:0 vector_add.add=52e85c5f03f72272:-:0 double_add.map_kernel=5f5fc9afb786701a:-:0 quotient_remainder.map_kernel=9c9d79ee63805fb5:-:0 | split ran | split fallback DeviceLimit | subgroups MissingCapability";

#[test]
fn the_page_label_is_split_into_the_adapter_and_the_selected_kernels() {
    let (adapter, selected) = split_page_label(PAGE_LABEL).unwrap();
    assert_eq!(adapter, "nvidia blackwell");
    assert_eq!(selected.len(), 4);
    assert_eq!(
        (
            selected[1].module.as_str(),
            selected[1].name.as_str(),
            selected[1].key.as_str(),
            selected[1].variant.as_str(),
            selected[1].requires
        ),
        ("vector_add", "add", "52e85c5f03f72272", "", 0)
    );
    // A named variant keeps its name.
    let (_, named) = split_page_label(
        "a b | selected m.k=0123456789abcdef:fast:1 | split ran | split fallback DeviceLimit | subgroups MissingCapability",
    )
    .unwrap();
    assert_eq!((named[0].variant.as_str(), named[0].requires), ("fast", 1));
}

#[test]
fn a_page_label_that_proves_less_is_refused() {
    for (label, needle) in [
        ("nvidia blackwell", "expected 5"),
        (
            "nvidia blackwell | subgroups MissingCapability",
            "expected 5",
        ),
        // The label of the page before m11.web has no split parts.
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:0 | subgroups MissingCapability",
            "expected 5",
        ),
        // Only one of the two split parts.
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:0 | split ran | subgroups MissingCapability",
            "expected 5",
        ),
        // Both split parts, but the fallback part says something else or comes first.
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:0 | split ran | split fallback ran | subgroups MissingCapability",
            "does not say `split fallback DeviceLimit`",
        ),
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:0 | split fallback DeviceLimit | split ran | subgroups MissingCapability",
            "does not say `split ran`",
        ),
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:0 | split ran | split fallback DeviceLimit | subgroups fine",
            "does not say",
        ),
        (
            "nvidia blackwell | chosen m.k=0123456789abcdef:-:0 | split ran | split fallback DeviceLimit | subgroups MissingCapability",
            "no `selected` part",
        ),
        (
            "nvidia blackwell | selected | split ran | split fallback DeviceLimit | subgroups MissingCapability",
            "selects no kernel",
        ),
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:0 | split ran | split fallback DeviceLimit | subgroups MissingCapability",
            "is not `<module>.<kernel>",
        ),
        (
            "nvidia blackwell | selected m.k=0123456789abcdef:-:many | split ran | split fallback DeviceLimit | subgroups MissingCapability",
            "is not `<module>.<kernel>",
        ),
        (
            "nvidia blackwell | selected mk=0123456789abcdef:-:0 | split ran | split fallback DeviceLimit | subgroups MissingCapability",
            "is not `<module>.<kernel>",
        ),
    ] {
        let error = split_page_label(label).unwrap_err();
        assert!(error.contains(needle), "{label:?}: {error}");
    }
}

#[test]
fn the_selected_keys_of_the_committed_example_match_its_manifest() {
    let (_, selected) = split_page_label(PAGE_LABEL).unwrap();
    let problems = selected_key_problems(&selected, &example_manifest());
    assert!(problems.is_empty(), "{problems:?}");
}

/// Mutations: a key the manifest does not list, no artifact, a required capability, a kernel left out, a kernel the
/// manifest does not have, a kernel twice.
#[test]
fn a_selected_key_the_manifest_does_not_list_fails() {
    let manifest = example_manifest();
    let label = |from: &str, to: &str| split_page_label(&PAGE_LABEL.replace(from, to)).unwrap().1;

    let wrong_key = label("52e85c5f03f72272", "0000000000000000");
    let problems = selected_key_problems(&wrong_key, &manifest);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("vector_add.add") && problems[0].contains("0000000000000000"));

    let none = label("52e85c5f03f72272", "none");
    assert!(selected_key_problems(&none, &manifest)[0].contains("embedded no artifact"));

    let needs = label("52e85c5f03f72272:-:0", "52e85c5f03f72272:-:1");
    let problems = selected_key_problems(&needs, &manifest);
    assert!(
        problems.iter().any(|p| p.contains("requires 1 capability")),
        "{problems:?}"
    );
    assert!(
        problems.iter().any(|p| p.contains("the manifest says 0")),
        "{problems:?}"
    );

    // A variant name the manifest does not give that key is a different body.
    let variant = label("52e85c5f03f72272:-:0", "52e85c5f03f72272:fast:0");
    assert!(selected_key_problems(&variant, &manifest)[0].contains("not a body"));

    let mut missing = split_page_label(PAGE_LABEL).unwrap().1;
    let dropped = missing.remove(2);
    let problems = selected_key_problems(&missing, &manifest);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains(&format!("{}.{}", dropped.module, dropped.name)));

    let mut extra = split_page_label(PAGE_LABEL).unwrap().1;
    extra[0].name = "elsewhere".to_owned();
    let problems = selected_key_problems(&extra, &manifest);
    assert!(
        problems.iter().any(|p| p.contains("does not list")),
        "{problems:?}"
    );
    assert!(
        problems
            .iter()
            .any(|p| p.contains("add_pixel, which the page did not report")),
        "{problems:?}"
    );

    let mut twice = split_page_label(PAGE_LABEL).unwrap().1;
    twice.push(twice[0].clone());
    assert!(
        selected_key_problems(&twice, &manifest)
            .iter()
            .any(|p| p.contains("selected 2 times"))
    );
}

/// A manifest with variants (schema 3): the key of a variant is a body the check accepts with the capabilities the
/// manifest gives it, and the browser still refuses a build that selected it.
#[test]
fn a_variant_key_is_judged_by_the_capabilities_the_manifest_lists_for_it() {
    let manifest = r#"{"kernels":[
        {"key":"aaaaaaaaaaaaaaaa","module":"m","name":"k","variants":[
            {"key":"aaaaaaaaaaaaaaaa","requires":[],"variant":""},
            {"key":"bbbbbbbbbbbbbbbb","requires":["subgroups"],"variant":"fast"}]},
        {"key":"bbbbbbbbbbbbbbbb","module":"m","name":"k"}]}"#;
    let selected = |key: &str, variant: &str, requires: usize| {
        split_page_label(&format!(
            "a b | selected m.k={key}:{variant}:{requires} | split ran | split fallback DeviceLimit | subgroups MissingCapability"
        ))
        .unwrap()
        .1
    };
    assert!(selected_key_problems(&selected("aaaaaaaaaaaaaaaa", "-", 0), manifest).is_empty());
    let problems = selected_key_problems(&selected("bbbbbbbbbbbbbbbb", "fast", 1), manifest);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains("browser selected a body that requires 1"));
    let problems = selected_key_problems(&selected("bbbbbbbbbbbbbbbb", "fast", 0), manifest);
    assert!(
        problems.iter().any(|p| p.contains("the manifest says 1")),
        "{problems:?}"
    );
    assert!(!selected_key_problems(&selected("aaaaaaaaaaaaaaaa", "-", 0), "{").is_empty());
}

/// A kernel's split (schema 4, an entry with `split_of`) is a key the manifest knows but not a body a page may select:
/// a report that names it is refused, whether or not the kernel has a `variants` list.
#[test]
fn a_page_that_selects_the_split_key_of_a_kernel_is_refused() {
    let selected = |key: &str| {
        split_page_label(&format!(
            "a b | selected m.k={key}:-:0 | split ran | split fallback DeviceLimit | subgroups MissingCapability"
        ))
        .unwrap()
        .1
    };
    let plain = r#"{"kernels":[
        {"key":"aaaaaaaaaaaaaaaa","module":"m","name":"k"},
        {"key":"cccccccccccccccc","module":"m","name":"k","split_of":"aaaaaaaaaaaaaaaa"}]}"#;
    assert!(selected_key_problems(&selected("aaaaaaaaaaaaaaaa"), plain).is_empty());
    let problems = selected_key_problems(&selected("cccccccccccccccc"), plain);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("is the kernel's split, not a body"),
        "{problems:?}"
    );
    let with_variants = r#"{"kernels":[
        {"key":"aaaaaaaaaaaaaaaa","module":"m","name":"k","variants":[
            {"key":"aaaaaaaaaaaaaaaa","requires":[],"variant":""}]},
        {"key":"cccccccccccccccc","module":"m","name":"k","split_of":"aaaaaaaaaaaaaaaa"}]}"#;
    assert!(selected_key_problems(&selected("aaaaaaaaaaaaaaaa"), with_variants).is_empty());
    let problems = selected_key_problems(&selected("cccccccccccccccc"), with_variants);
    assert!(
        problems
            .iter()
            .any(|p| p.contains("is the kernel's split, not a body")),
        "{problems:?}"
    );
}

// ---- a second page through the same runner (m10.g9) ----

const HELLO_LABEL: &str = "nvidia blackwell | selected add.map_kernel=193e4e282d7e14bd:-:0 | map_async exact against the host reference";

/// The committed manifest of `gallery/web-hello`.
fn hello_manifest() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(crate::gallery::WEB_HELLO.manifest);
    fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .replace("\r\n", "\n")
}

#[test]
fn a_page_with_its_own_closing_part_is_split_and_any_other_closing_part_is_refused() {
    let closing = crate::gallery::WEB_HELLO.closing;
    let (adapter, selected) = super::split_label(HELLO_LABEL, closing).unwrap();
    assert_eq!(adapter, "nvidia blackwell");
    assert_eq!(selected.len(), 1);
    assert_eq!(
        (
            selected[0].module.as_str(),
            selected[0].name.as_str(),
            selected[0].key.as_str()
        ),
        ("add", "map_kernel", "193e4e282d7e14bd")
    );
    // The closing part must be exactly the page's: the subgroup refusal of check-web does not stand in for it, and its
    // own text does not stand in for the refusal.
    let refusal = HELLO_LABEL.replace(closing, "subgroups MissingCapability");
    assert_eq!(
        super::split_label(&refusal, closing).unwrap_err(),
        "the OK line does not say `map_async exact against the host reference`: \"subgroups MissingCapability\""
    );
    assert!(
        super::split_page_label(HELLO_LABEL)
            .unwrap_err()
            .contains("expected 5")
    );
    assert!(super::split_label(HELLO_LABEL, "something else").is_err());
    // A gallery label does not take the split parts of check-web's page either.
    let with_split = HELLO_LABEL.replace(
        " | map_async",
        " | split ran | split fallback DeviceLimit | map_async",
    );
    assert!(
        super::split_label(&with_split, closing)
            .unwrap_err()
            .contains("expected 3")
    );
    // Two parts only (no closing part) is refused too.
    let short = "nvidia blackwell | selected add.map_kernel=193e4e282d7e14bd:-:0";
    assert!(
        super::split_label(short, closing)
            .unwrap_err()
            .contains("expected 3")
    );
}

#[test]
fn the_kernel_of_web_hello_matches_its_committed_manifest_and_a_wrong_key_does_not() {
    let closing = crate::gallery::WEB_HELLO.closing;
    let (_, selected) = super::split_label(HELLO_LABEL, closing).unwrap();
    let manifest = hello_manifest();
    assert_eq!(
        selected_key_problems(&selected, &manifest),
        Vec::<String>::new()
    );
    let wrong = HELLO_LABEL.replace("193e4e282d7e14bd", "0000000000000000");
    let (_, wrong) = super::split_label(&wrong, closing).unwrap();
    let problems = selected_key_problems(&wrong, &manifest);
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("add.map_kernel: the selected key 0000000000000000"),
        "{problems:?}"
    );
}

#[test]
fn the_two_pages_name_their_own_files_and_check_web_keeps_its_constants() {
    let web = &super::WEB_VECTOR_ADD;
    assert_eq!(
        (
            web.dir,
            web.workspace,
            web.package,
            web.out_name,
            web.manifest,
            web.closing
        ),
        (
            "examples/web-vector-add",
            "",
            "web-vector-add",
            "web_vector_add",
            "examples/web-vector-add/gust-artifacts/manifest.json",
            "subgroups MissingCapability"
        )
    );
    let hello = &crate::gallery::WEB_HELLO;
    assert_eq!(
        (
            hello.dir,
            hello.workspace,
            hello.package,
            hello.out_name,
            hello.manifest
        ),
        (
            "gallery/web-hello",
            "gallery",
            "web-hello",
            "web_hello",
            "gallery/web-hello/gust-artifacts/manifest.json"
        )
    );
    // The wasm file is named after the package with `-` turned into `_`, and the page imports that module.
    assert_eq!(hello.package.replace('-', "_"), hello.out_name);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let page = fs::read_to_string(root.join(hello.dir).join("index.html")).unwrap();
    assert!(
        page.contains(&format!("from \"./{}.js\"", hello.out_name)),
        "{page}"
    );
}

#[test]
fn the_batch_page_names_its_own_files_and_closing_part_and_reports_no_selected_kernels() {
    let batch = &super::WEB_BATCH_FRAMES;
    assert_eq!(
        (
            batch.dir,
            batch.workspace,
            batch.package,
            batch.out_name,
            batch.manifest,
            batch.closing,
            batch.cleared_env.len()
        ),
        (
            "examples/web-batch-frames",
            "",
            "web-batch-frames",
            "web_batch_frames",
            "",
            "two frames in flight exact, wide stage refused on 8 and exact on 16",
            0
        )
    );
    assert_eq!(batch.package.replace('-', "_"), batch.out_name);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let page = fs::read_to_string(root.join(batch.dir).join("index.html")).unwrap();
    assert!(
        page.contains(&format!("from \"./{}.js\"", batch.out_name)),
        "{page}"
    );
    // The page's Rust code logs the closing part the runner requires.
    let source = fs::read_to_string(root.join(batch.dir).join("src/page.rs")).unwrap();
    assert!(
        source.contains(&format!("const CLOSING: &str = \"{}\";", batch.closing)),
        "src/page.rs does not define the closing part `{}`",
        batch.closing
    );
    // The strict `web` build embeds the committed artifacts of the stages: there are some, with their manifest.
    let artifacts = root.join(batch.dir).join("gust-artifacts");
    assert!(artifacts.join("manifest.json").is_file());
    let wgsl = fs::read_dir(&artifacts)
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".wgsl")
        })
        .count();
    assert_eq!(
        wgsl, 22,
        "a body and a split artifact for each of the eleven kernels (two stages, the counted stage and its args kernel, the struct field read and the struct result, the wide stage of m14.lim-b, and the index stage and the counted struct gather of m14.s2s2 with its args kernel, and the scatter stage of m14.s2sc)"
    );
}

#[test]
fn an_unlisted_page_label_without_infos_is_the_adapter_words_and_the_closing_part_only() {
    let closing = super::FRAMES_EXACT;
    assert_eq!(
        super::split_unlisted_label(
            "nvidia blackwell | two frames in flight exact, wide stage refused on 8 and exact on 16",
            &[],
            closing
        ),
        Ok(("nvidia blackwell".to_owned(), String::new()))
    );
    for (label, wanted) in [
        ("nvidia blackwell", "has 1 part(s)"),
        ("nvidia blackwell | selected a.b=c:-:0 | x", "has 3 part(s)"),
        (
            "nvidia blackwell | one frame in flight exact",
            "does not say",
        ),
        (
            " | two frames in flight exact, wide stage refused on 8 and exact on 16",
            "names no adapter",
        ),
    ] {
        let error = super::split_unlisted_label(label, &[], closing).unwrap_err();
        assert!(error.contains(wanted), "{label}: {error}");
    }
}

#[test]
fn an_unlisted_page_label_with_infos_has_a_middle_part_that_is_one_of_them() {
    let closing = super::FRAMES_EXACT;
    let infos = super::FRAME_TIME_PARTS;
    for info in ["frame time read", "frame time absent"] {
        assert_eq!(
            super::split_unlisted_label(
                &format!("amd rdna-3 | {info} | {closing}"),
                infos,
                closing
            ),
            Ok(("amd rdna-3".to_owned(), info.to_owned())),
            "{info}"
        );
    }
    for (label, wanted) in [
        // The part is missing: the two-part label that a page without infos logs.
        (format!("amd rdna-3 | {closing}"), "has 2 part(s)"),
        (
            format!("amd rdna-3 | selected a.b=c:-:0 | {closing}"),
            "is not one of",
        ),
        (format!("amd rdna-3 |  | {closing}"), "is not one of"),
        (
            format!("amd rdna-3 | frame time read | frame time read | {closing}"),
            "has 4 part(s)",
        ),
        (
            "amd rdna-3 | frame time read | one frame in flight exact".to_owned(),
            "does not say",
        ),
        (
            format!("amd rdna-3 | frame time skipped | {closing}"),
            "is not one of",
        ),
        (
            format!(" | frame time read | {closing}"),
            "names no adapter",
        ),
    ] {
        let error = super::split_unlisted_label(&label, infos, closing).unwrap_err();
        assert!(error.contains(wanted), "{label}: {error}");
    }
}

#[test]
fn only_the_batch_page_names_infos_and_its_source_logs_both_branches() {
    assert_eq!(
        super::WEB_BATCH_FRAMES.infos,
        ["frame time read", "frame time absent"]
    );
    assert!(super::WEB_VECTOR_ADD.infos.is_empty());
    assert!(crate::gallery::WEB_HELLO.infos.is_empty());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let source =
        fs::read_to_string(root.join(super::WEB_BATCH_FRAMES.dir).join("src/page.rs")).unwrap();
    for line in [
        "const TIME_READ: &str = \"frame time read\";",
        "const TIME_ABSENT: &str = \"frame time absent\";",
    ] {
        assert!(source.contains(line), "src/page.rs lacks `{line}`");
    }
}
