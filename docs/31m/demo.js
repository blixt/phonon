import { sizeLabel } from "../size.js";
import { enableThreads } from "../threads.js";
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
function showSize() {
  document.querySelector("#size").textContent =
    sizeLabel("phonon-31m-en", "en/" + voice.value) + " · First play";
}
voice.onchange = () => {
  showSize();
  render(0);
};
if (!(await enableThreads(cpu).catch(() => false)))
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
      showSize();
      document.querySelector("#backend").textContent =
        api?.backend.name === "webgpu"
          ? "WebGPU"
          : api || cpu
            ? "CPU"
            : "WebGPU or CPU";
      render(0);
    },
  });
