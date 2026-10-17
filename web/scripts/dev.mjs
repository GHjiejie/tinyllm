import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const root = resolve(web, "..");
const localPython = join(
  root,
  ".venv",
  process.platform === "win32" ? "Scripts/python.exe" : "bin/python",
);
const python =
  process.env.TINYLLM_PYTHON ||
  (existsSync(localPython) ? localPython : "python");
const children = new Set();
let stopping = false;

function shutdown(code = 0) {
  if (stopping) return;
  stopping = true;
  process.exitCode = code;
  for (const child of children) child.kill("SIGTERM");
  const force = setTimeout(() => {
    for (const child of children) child.kill("SIGKILL");
    process.exit(code);
  }, 12000);
  force.unref();
  Promise.all(
    [...children].map(
      (child) => new Promise((done) => child.once("exit", done)),
    ),
  ).then(() => {
    clearTimeout(force);
    process.exit(code);
  });
}

function launch(command, args, cwd) {
  const child = spawn(command, args, {
    cwd,
    stdio: "inherit",
    env: process.env,
  });
  children.add(child);
  child.once("error", (error) => {
    console.error(error.message);
    shutdown(1);
  });
  child.once("exit", (code) => {
    children.delete(child);
    if (!stopping) shutdown(code || 1);
  });
  return child;
}

for (const signal of ["SIGINT", "SIGTERM"])
  process.on(signal, () => shutdown());

try {
  const response = await fetch("http://127.0.0.1:5181/api/health", {
    signal: AbortSignal.timeout(500),
  }).catch(() => null);
  if (response)
    throw new Error(
      "端口 5181 已有服务运行。请使用 npm run dev 连接现有后端，或先停止该服务。",
    );
  launch(
    python,
    ["-m", "tinyllm.dashboard", "--host", "127.0.0.1", "--port", "5181"],
    root,
  );
  let ready = false;
  for (let attempt = 0; attempt < 100 && !stopping; attempt += 1) {
    const health = await fetch("http://127.0.0.1:5181/api/health", {
      signal: AbortSignal.timeout(500),
    }).catch(() => null);
    if (stopping) break;
    if (health?.ok) {
      ready = true;
      break;
    }
    await delay(100);
  }
  if (!stopping) {
    if (!ready)
      throw new Error("训练后端未能启动。请检查上方 Python 环境和端口错误。");
    launch(
      process.execPath,
      [
        join(web, "node_modules/vite/bin/vite.js"),
        "--host",
        "127.0.0.1",
        "--port",
        "5180",
        "--strictPort",
      ],
      web,
    );
  }
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  if (children.size === 0) process.exitCode = 1;
  else shutdown(1);
}
