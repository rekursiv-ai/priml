// The Chrome the Craftax viewer checks launch. On macOS a running Google Chrome,
// headless or not, gets every link the user opens; Chrome for Testing is another
// app, so it comes first there. Python's copy of each vendor's rule is userdirs'
// browser_caches and chrome_for_testing; chrome_test.py holds both to one table.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

// Where Puppeteer and Playwright keep the browsers they download. As userdirs,
// it follows neither npm setting nor Puppeteer's config file, and reads
// PLAYWRIGHT_BROWSERS_PATH=0 as a relative path.
export function browserCaches({
  platform = process.platform,
  env = process.env,
  home = os.homedir(),
} = {}) {
  const playwright =
    platform === "darwin"
      ? path.join(home, "Library", "Caches")
      : platform === "win32"
        ? env.LOCALAPPDATA || path.join(home, "AppData", "Local")
        : env.XDG_CACHE_HOME || path.join(home, ".cache");
  return {
    PUPPETEER_CACHE_DIR:
      env.PUPPETEER_CACHE_DIR || path.join(home, ".cache", "puppeteer"),
    PLAYWRIGHT_BROWSERS_PATH:
      env.PLAYWRIGHT_BROWSERS_PATH || path.join(playwright, "ms-playwright"),
  };
}

// The newest Chrome for Testing either downloaded, Puppeteer's first; null when
// there is none, or on Windows. The host's architecture comes first.
export function chromeForTesting(options = {}) {
  const platform = options.platform ?? process.platform,
    caches = browserCaches({ ...options, platform }),
    arches =
      platform === "darwin"
        ? ["chrome-mac-arm64", "chrome-mac-x64"]
        : platform === "linux"
          ? ["chrome-linux-arm64", "chrome-linux64"]
          : [];
  // The other still runs on Apple silicon, under Rosetta.
  if ((options.arch ?? process.arch) !== "arm64") arches.reverse();
  const executables =
    platform === "darwin"
      ? // Chromium.app: Playwright's builds from before it shipped Chrome for Testing.
        arches.flatMap((arch) =>
          ["Google Chrome for Testing", "Chromium"].map((app) =>
            path.join(arch, `${app}.app`, "Contents", "MacOS", app),
          ),
        )
      : arches.map((arch) => path.join(arch, "chrome"));
  for (const root of [
    path.join(caches.PUPPETEER_CACHE_DIR, "chrome"),
    caches.PLAYWRIGHT_BROWSERS_PATH,
  ]) {
    if (!fs.statSync(root, { throwIfNoEntry: false })?.isDirectory()) continue;
    for (const build of fs.readdirSync(root).sort(newestFirst))
      for (const executable of executables) {
        const chrome = path.join(root, build, executable);
        if (fs.statSync(chrome, { throwIfNoEntry: false })?.isFile()) return chrome;
      }
  }
  return null;
}

// Python's wesearch.chrome.capture.chrome_to_launch: Chrome for Testing first on
// macOS, where a running Google Chrome gets every link the user opens, with a
// warning when there is none; elsewhere the installed Chrome, else a download.
// With neither, "google-chrome", whose launch then fails naming it.
export function defaultChrome(options = {}) {
  const testing = chromeForTesting(options);
  if ((options.platform ?? process.platform) !== "darwin")
    return installedChrome(options.env ?? process.env) ?? testing ?? "google-chrome";
  if (testing) return testing;
  const installed = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  console.error(
    `No Chrome for Testing found: launching ${installed}, which takes the links` +
      " you open while it runs. Install one: npx playwright install chromium",
  );
  return installed;
}

// capture.chrome_binary: the first launcher name on PATH that is not a snap.
function installedChrome(env) {
  for (const name of [
    "google-chrome-stable",
    "google-chrome",
    "chromium-browser",
    "chromium",
    "chrome",
  ]) {
    const found = onPath(name, env);
    if (found && !snapConfined(found)) return name;
  }
  return null;
}

function onPath(name, env) {
  for (const dir of (env.PATH ?? "").split(path.delimiter).filter(Boolean)) {
    const candidate = path.join(dir, name);
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      if (fs.statSync(candidate).isFile()) return candidate;
    } catch {}
  }
  return null;
}

// A snap Chromium ignores a profile outside its sandbox. The byte scan catches a
// shell wrapper that execs the snap, as capture._snap_confined does.
function snapConfined(launcher) {
  const resolved = fs.realpathSync(launcher);
  if (
    ["snap", "snapd"].includes(path.basename(resolved)) ||
    resolved === "/snap" ||
    resolved.startsWith("/snap/")
  )
    return true;
  // A launcher it cannot read is no snap it can tell, as in Python.
  let text;
  try {
    const head = Buffer.alloc(4096);
    const descriptor = fs.openSync(resolved, "r");
    const read = fs.readSync(descriptor, head, 0, head.length, 0);
    fs.closeSync(descriptor);
    text = head.subarray(0, read).toString("latin1");
  } catch {
    return false;
  }
  return text.includes("snap run") || text.includes("/snap/bin/");
}

// By the numbers in a build's name, then the name: as text, 99 ranks above 100.
function newestFirst(a, b) {
  const x = (a.match(/\d+/g) ?? []).map(Number),
    y = (b.match(/\d+/g) ?? []).map(Number);
  for (let i = 0; i < Math.min(x.length, y.length); i++)
    if (x[i] !== y[i]) return y[i] - x[i];
  return y.length - x.length || (a < b ? 1 : a > b ? -1 : 0);
}
