import { Phonon } from "./phonon.js";
import { portraits } from "../portraits.js";
import { player } from "../player.js";

const voice = document.querySelector("#voice");
const pace = document.querySelector("#pace");
const cpu = new URLSearchParams(location.search).get("cpu") === "force";
const render = (level) =>
  portraits(
    document.querySelector("canvas"),
    voice.selectedIndex % 9,
    false,
    level,
  );
voice.onchange = () => render(0);
// Pages cannot set isolation headers. Enable threads only on this demo's
// CPU route and its worker assets. Private browsing may allow just one thread.
async function enableThreads() {
  const sw = navigator.serviceWorker;
  if (!sw || crossOriginIsolated || navigator.hardwareConcurrency < 2)
    return false;
  if (
    !cpu &&
    (await navigator.gpu
      ?.requestAdapter({ powerPreference: "high-performance" })
      .catch(() => null))
  )
    return false;
  const key = "phonon-31m-isolation";
  const url = new URL(location.href);
  if (url.searchParams.has("cpu") && sessionStorage.getItem(key)) return false;
  await Promise.all(
    ["./?cpu", "./cpu/"].map(async (scope) => {
      const r = await sw.register("./coi.js", { scope });
      const w = r.installing ?? r.waiting ?? r.active;
      if (w && w.state !== "activated")
        await new Promise((resolve, reject) => {
          setTimeout(reject, 5000);
          w.addEventListener("statechange", () => {
            if (w.state === "activated") resolve();
            if (w.state === "redundant") reject();
          });
        });
    }),
  );
  sessionStorage.setItem(key, "1");
  location.replace(cpu ? "./?cpu=force" : "./?cpu");
  return true;
}
if (!(await enableThreads().catch(() => false)))
  player({
    open: (signal) =>
      Phonon.load({
        backend: cpu ? "cpu" : "auto",
        progress: (percent) => {
          if (!signal.aborted)
            document.querySelector("output").textContent =
              "Loading model · " + percent + "%";
        },
      }),
    options: () => ({ voice: voice.value, speed: Number(pace.value) }),
    render,
    refresh(api) {
      document.querySelector("#size").textContent = api
        ? "Model loaded · Voices download individually"
        : "43.7 MB weights · Downloads on first play";
      document.querySelector("#backend").textContent =
        api?.backend.name === "webgpu"
          ? "WebGPU"
          : api || cpu
            ? "CPU"
            : "WebGPU or CPU";
      render(0);
    },
  });
