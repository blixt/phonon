import { openModel } from "./model.js";
import { portraits } from "../portraits.js";
import { player } from "../player.js";
const $ = (s) => document.querySelector(s);
const model = $("select"),
  voices = $("#voices");
const names = [
  "Harper",
  "Tilly",
  "Sterling",
  "Marlowe",
  "Reuben",
  "Brooklyn",
  "Freya",
  "Russell",
  "Toby",
];
let selected = 1;
const fixed = () => model.value === "4.5";
const render = (level) =>
  portraits($("canvas"), fixed() ? selected : 5, fixed(), level);
function choose(api) {
  const list = fixed() ? names : ["Delia"];
  voices.replaceChildren(
    ...list.map((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.setAttribute("aria-pressed", String(!fixed() || i === selected));
      b.onclick = () => {
        selected = i;
        choose(api);
        voices.children[i].focus();
      };
      return b;
    }),
  );
  const size = { 4.5: "6.22", 6.8: "7.87", 13: "12.79" }[model.value];
  $("#size").textContent =
    size + " MB model · " + (api ? "loaded" : "downloads on first play");
  render(0);
}

model.onchange = player({
  open: (signal) => openModel(model.value, signal),
  options: (api) => ({ voice: fixed() ? api.voices[selected] : undefined }),
  render,
  refresh: choose,
});
