import { sizeLabel } from "../size.js";
import { openModel } from "./model.js";
import { player } from "../player.js";
const $ = (s) => document.querySelector(s);
const model = $("select"),
  voices = $("#voices");
const buttons = [...voices.children];
const delia = document.createElement("button");
delia.textContent = "Delia";
delia.setAttribute("aria-pressed", "true");
let selected = buttons.findIndex(
  (b) => b.getAttribute("aria-pressed") === "true",
);
const fixed = () => model.value === "4.5";
const render = (level) =>
  window.portraits($("canvas"), fixed() ? selected : 5, fixed(), level);
buttons.forEach((button, index) => {
  button.onclick = () => {
    buttons[selected].setAttribute("aria-pressed", "false");
    selected = index;
    button.setAttribute("aria-pressed", "true");
    render(0);
  };
});
function choose() {
  if (fixed() && voices.firstElementChild !== buttons[0])
    voices.replaceChildren(...buttons);
  if (!fixed() && voices.firstElementChild !== delia)
    voices.replaceChildren(delia);
  $("#size").textContent = sizeLabel(model.value) + " · First play";
  render(0);
}

model.onchange = player({
  open: (signal) => openModel(model.value, signal),
  options: (api) => ({ voice: fixed() ? api.voices[selected] : undefined }),
  render,
  refresh: choose,
});
