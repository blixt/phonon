import { sizeLabel } from "../size.js";
import { enableThreads } from "../threads.js";
import { voices } from "./voices.js";
import { Phonon, DEFAULT_VOICE } from "./phonon.js";
import { player } from "../player.js";

const model = document.querySelector("#model");
const language = document.querySelector("#language");
const input = document.querySelector("textarea");
const samples = {
  en: input.value.trim(),
  fr: "Bonjour ! Regardez les mots s’allumer pendant que je parle.",
  de: "Guten Tag! Achte darauf, wie die Wörter aufleuchten, während ich spreche.",
  es: "¡Hola! Mira cómo se iluminan las palabras mientras hablo.",
  pt: "Olá! Veja como as palavras se iluminam enquanto eu falo.",
};
const voice = document.querySelector("#voice");
const pace = document.querySelector("#pace");
const cpu = new URLSearchParams(location.search).get("cpu") === "force";
const render = (level) =>
  window.portraits(
    document.querySelector("canvas"),
    voice.selectedIndex % 9,
    false,
    level,
  );
const modelId = () =>
  "phonon-40m-" + (model.value === "single" ? language.value : "multilingual");
function showSize() {
  document.querySelector("#size").textContent =
    sizeLabel(modelId(), language.value + "/" + voice.value) + " · First play";
}
voice.onchange = () => {
  showSize();
  render(0);
};
function chooseLanguage() {
  const lang = language.value;
  document.querySelector(".method").href = "../compare/?lang=" + lang + "#download";
  voice.replaceChildren(...voices[lang].map((name) => new Option(name, name)));
  voice.value = DEFAULT_VOICE[lang];
  showSize();
  input.lang = lang;
  if (Object.values(samples).includes(input.value.trim()))
    input.value = samples[lang];
  render(0);
}
if (language.value !== "en") chooseLanguage();
if (!(await enableThreads(cpu).catch(() => false))) {
  const unload = player({
    open: (signal) =>
      Phonon.load({
        model: modelId(),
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
  model.onchange = unload;
  language.onchange = () => {
    chooseLanguage();
    if (model.value === "single") unload();
    else document.querySelector("output").textContent = "Ready";
  };
}
