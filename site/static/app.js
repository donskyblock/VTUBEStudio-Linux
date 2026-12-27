// Copy buttons, and the avatar in the hero. Its pictures are the app's own renders: 13 head turns by
// 5 tilts, each with a small patch for closed eyes.
for (const button of document.querySelectorAll("[data-copy]")) {
  const label = button.textContent;
  button.setAttribute("aria-live", "polite");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Press Ctrl+C";
      const code = button.parentElement.querySelector("code");
      if (code) getSelection().selectAllChildren(code);
    }
    setTimeout(() => (button.textContent = label), 1800);
  });
}

const stage = document.getElementById("stage");
if (stage) hero();

async function hero() {
  const canvas = document.getElementById("avatar");
  const ctx = canvas.getContext("2d");
  for (const input of document.querySelectorAll("[name=scene]")) {
    // The browser may restore an earlier choice on reload.
    if (input.checked) stage.dataset.scene = input.value;
    input.addEventListener("change", () => (stage.dataset.scene = input.value));
  }

  const load = (src) =>
    new Promise((done) => {
      const img = new Image();
      img.onload = () => img.decode().then(() => done(img), () => done(img));
      img.onerror = () => done(null);
      img.src = src;
    });
  const open = {}, shut = {};
  const middle = await load("/media/look/2-6.webp");
  if (!middle) return;
  open["2-6"] = middle;
  ctx.drawImage(middle, 0, 0);

  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const touch = matchMedia("(hover: none)").matches;
  const hint = document.getElementById("hint");
  if (still) hint.textContent = "Pick a background.";
  else if (touch) hint.textContent = "Drag across the picture. In the app, it's your head.";
  if (still || navigator.connection?.saveData) return;

  const meta = await (await fetch("/media/look/look.json")).json();
  // Nearest poses first, so it can start moving early.
  const cells = [];
  for (let r = 0; r < meta.rows; r++) for (let c = 0; c < meta.cols; c++) cells.push([r, c]);
  cells.sort((a, b) => Math.hypot(a[0] - 2, a[1] - 6) - Math.hypot(b[0] - 2, b[1] - 6));
  (async () => {
    for (let i = 0; i < cells.length; i += 6) {
      await Promise.all(cells.slice(i, i + 6).map(async ([r, c]) => {
        const id = `${r}-${c}`;
        const [a, b] = await Promise.all([open[id] ?? load(`/media/look/${id}.webp`), load(`/media/look/b${id}.webp`)]);
        if (a) open[id] = a;
        if (b) shut[id] = b;
      }));
    }
  })();

  let tx = 0, ty = 0, x = 0, y = 0, lastMove = -1e9, drawn = "2-6", nextBlink = performance.now() + 2500, visible = true;
  addEventListener("pointermove", (e) => {
    const box = stage.getBoundingClientRect();
    tx = Math.max(-1, Math.min(1, (e.clientX - box.left - box.width / 2) / Math.max(box.width * 0.9, innerWidth * 0.4)));
    ty = Math.max(-1, Math.min(1, (e.clientY - box.top - box.height * 0.4) / (innerHeight * 0.55)));
    lastMove = performance.now();
  }, { passive: true });
  new IntersectionObserver(([entry]) => (visible = entry.isIntersecting)).observe(stage);

  let before = performance.now();
  requestAnimationFrame(function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - before) / 1000);
    before = now;
    if (!visible) return;
    if (now - lastMove > 3500) {
      // Nobody's steering, so look around.
      tx = 0.45 * Math.sin(now / 1700) + 0.2 * Math.sin(now / 730);
      ty = 0.3 * Math.sin(now / 1300);
    }
    const ease = 1 - Math.exp(-dt * 7);
    x += (tx - x) * ease;
    y += (ty - y) * ease;
    const r = Math.round((1 - y) / 2 * (meta.rows - 1)); // row 0 looks down
    const c = Math.round((x + 1) / 2 * (meta.cols - 1));
    const id = nearest(r, c);
    if (now > nextBlink + 130) nextBlink = now + 1800 + Math.random() * 3500;
    const blink = now > nextBlink && shut[id];
    const key = id + (blink ? "b" : "");
    if (key === drawn) return;
    drawn = key;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(open[id], 0, 0);
    if (blink) {
      const [row, col] = id.split("-").map(Number);
      const [bx, by, bw, bh] = meta.blink[row * meta.cols + col];
      ctx.clearRect(bx, by, bw, bh);
      ctx.drawImage(blink, bx, by);
    }
  });

  function nearest(r, c) {
    if (open[`${r}-${c}`]) return `${r}-${c}`;
    let best = "2-6", distance = Infinity;
    for (const id in open) {
      const [a, b] = id.split("-");
      const d = Math.hypot(a - r, b - c);
      if (d < distance) [best, distance] = [id, d];
    }
    return best;
  }
}
