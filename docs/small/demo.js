import { sizeLabel } from "../size.js";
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
function choose() {
  const list = fixed() ? names : ["Delia"];
  voices.replaceChildren(
    ...list.map((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.setAttribute("aria-pressed", String(!fixed() || i === selected));
      b.onclick = () => {
        selected = i;
        choose();
        voices.children[i].focus();
      };
      return b;
    }),
  );
  $("#size").textContent = sizeLabel(model.value) + " · First play";
  render(0);
}

model.onchange = player({
  open: (signal) => openModel(model.value, signal),
  options: (api) => ({ voice: fixed() ? api.voices[selected] : undefined }),
  render,
  refresh: choose,
});
