const colors = [
  "#ff9586",
  "#e4fb68",
  "#a7dcfe",
  "#ebb4ff",
  "#ffbf62",
  "#80e6b7",
  "#ffdc56",
  "#ff98be",
  "#c8bcff",
];
const petals = [5, 9, 0, 6, 12, 4, 8, 7, 3];
const ink = "#1a1740";
function portraits(canvas, index, fixed, level = 0) {
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, canvas.width, canvas.height);
  const ellipse = (x, y, w, h, fill = ink) => {
    g.fillStyle = fill;
    g.beginPath();
    g.ellipse(x, y, w, h, 0, 0, Math.PI * 2);
    g.fill();
  };
  const draw = (i, x, y, r) => {
    const active = i === index;
    g.save();
    g.translate(x, y);
    const scale = r / 100;
    g.scale(scale, scale);
    g.fillStyle = colors[i];
    g.beginPath();
    for (let n = 0; n < 360; n++) {
      const a = (n * Math.PI) / 180;
      const len =
        84 + (i === 4 ? 15 : 10) * Math.cos(petals[i] * (a + Math.PI / 2));
      g.lineTo(len * Math.cos(a), len * Math.sin(a));
    }
    g.closePath();
    g.fill();
    const dx = active ? 0 : index - i > 0 ? 5 : -5;
    for (const s of [-1, 1]) {
      ellipse(s * 24, -12, 16, 22, "white");
      ellipse(s * 24 + dx, -10, 8, 13);
    }
    if (active && level > 0.05) ellipse(0, 33, 10 + level * 14, 5 + level * 20);
    else {
      g.beginPath();
      g.moveTo(-17, 25);
      g.quadraticCurveTo(0, active ? 50 : 38, 17, 25);
      g.lineWidth = 6;
      g.strokeStyle = ink;
      g.lineCap = "round";
      g.stroke();
    }
    g.restore();
  };
  if (!fixed) {
    draw(index, 560, 220, 186 + 15 * level);
    return;
  }
  for (let i = 0; i < 9; i++) {
    const x = i < 5 ? 140 + 210 * i : 245 + 210 * (i - 5);
    draw(i, x, i < 5 ? 126 : 315, i === index ? 114 + level * 10 : 90);
  }
}

// Draw the starting pose as the HTML is read, before any demo modules arrive.
for (const canvas of document.querySelectorAll("canvas[data-portrait]")) {
  portraits(
    canvas,
    Number(canvas.dataset.portrait),
    canvas.hasAttribute("data-group"),
  );
}
