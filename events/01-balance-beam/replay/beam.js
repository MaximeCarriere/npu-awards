// Balance beam replay: six recorded walks (one per chip, its walking AI computed on the chip), side by side
// in one scene. The physics ran offline (MuJoCo); here the recorded poses are replayed, the robot posed with
// its own forward kinematics (data/g1.json).
import * as THREE from "three";

const $ = (s) => document.querySelector(s);
const [RACE, G1] = await Promise.all(["data/race.json", "data/g1.json"].map((u) => fetch(u).then((r) => r.json())));
const HZ = RACE.record_hz, STRIDE = RACE.frame.qpos, BEAM = RACE.beam, LANE = 1.75, LEVELS = RACE.levels, WMAX = Math.max(...LEVELS.map((v) => v.wind_n), 1);
const END = BEAM.x0 + BEAM.n * BEAM.plank;
const b64f32 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
// one set of walks per wind level, loaded when first chosen
const cache = {};
const loadLevel = (k) => cache[k] ||= Promise.all(LEVELS[k].lanes.map((l) => fetch(`data/lane-${l.id}-w${LEVELS[k].wind_n}.json`).then((r) => r.json()).then((j) => b64f32(j.f32))));
let lv = 0, LV = LEVELS[0], L = LV.lanes, frames = await loadLevel(0), nFrames = frames.map((f) => f.length / STRIDE);
const yOf = (i) => (i - (L.length - 1) / 2) * LANE;
const widthAt = (x) => BEAM.widths[Math.max(0, Math.min(BEAM.n - 1, Math.floor((x - BEAM.x0) / BEAM.plank)))];
const pct = (v) => `${(v * 100).toFixed(v < 0.01 ? 1 : 0)} %`;

// ---------- cards ----------
let order = [];
const trackSvg = (l) => {
  const X = (d) => (100 * Math.max(0, d) / END).toFixed(2);
  const taper = `M0 7 L${X(2)} 7 L100 ${13 - 6 * 0.2 / 0.7} L100 ${13 + 6 * 0.2 / 0.7} L${X(2)} 19 L0 19 Z`;
  return `<svg class="track" viewBox="0 0 100 26" preserveAspectRatio="none">
    <path d="${taper}" fill="#c8a27a" opacity=".55"/>
    ${l.trials.map((t) => `<line x1="${X(t.distance)}" x2="${X(t.distance)}" y1="3" y2="23" stroke="${l.color}" stroke-width="1.2" vector-effect="non-scaling-stroke" opacity=".55"/>`).join("")}
    <line x1="${X(l.avg.distance)}" x2="${X(l.avg.distance)}" y1="0" y2="26" stroke="#34495e" stroke-width="2" vector-effect="non-scaling-stroke"/>
    <rect id="prog-${l.id}" x="0" y="11" height="4" width="0" fill="${l.color}"/>
  </svg>`;
};
function cards() {
order = [...L.keys()].sort((a, b) => L[b].avg.distance - L[a].avg.distance);
$("#cards").innerHTML = L.map((l, i) => `
  <div class="card" style="--c:${l.color}">
    <span class="rank" id="rank-${i}"></span>
    <div class="brand">${l.brand}</div><div class="npu" title="${l.npu}">${l.npu}</div>
    <div class="row" title="Average difference between this chip's answers and the original float model's, on the same inputs"><span>error per step</span><b class="${l.avg.drift > 0.03 ? "warn" : ""}">${pct(l.avg.drift)}</b></div>
    <div class="res"><span class="n" id="dist-${i}">0.0</span><small>m</small><span class="st" id="st-${i}">walking</span></div>
    ${trackSvg(l)}
    <div class="avg">3 walks: ${l.trials.map((t) => t.distance.toFixed(1)).join(" · ")} m, avg <b>${l.avg.distance.toFixed(1)} m</b></div>
  </div>`).join("");
}
cards();
$("#tags").innerHTML = L.map((l, i) => `<span class="tag" id="tag-${i}" style="--c:${l.color}"><i></i>${l.brand} <b id="tagd-${i}"></b></span>`).join("");

// ---------- scene ----------
const canvas = $("#view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
const BG = 0xdfe5e8;
const scene = new THREE.Scene(); scene.background = new THREE.Color(BG); scene.fog = new THREE.Fog(BG, 14, 34);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8796a3, 1.5));
const sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048); Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 40 }); sun.shadow.bias = -0.0005;
scene.add(sun, sun.target);
const camera = new THREE.PerspectiveCamera(38, 1.6, 0.1, 200); camera.up.set(0, 0, 1);

// the pit: a dark floor far below, and the gap's walls
const pit = new THREE.Mesh(new THREE.PlaneGeometry(80, 40), new THREE.MeshStandardMaterial({ color: 0x5d6d7a, roughness: 1 }));
pit.position.set(END / 2, 0, BEAM.pit); pit.receiveShadow = true; scene.add(pit);
for (let k = 0; k < 40; k++) {     // a grid on the pit floor: depth to the eye
  const g = new THREE.Mesh(new THREE.PlaneGeometry(0.03, 40), new THREE.MeshBasicMaterial({ color: 0x4e5d69 }));
  g.position.set(-10 + k * 2, 0, BEAM.pit + 0.002); scene.add(g);
}
// the start platform
const plat = new THREE.Mesh(new THREE.BoxGeometry(6, L.length * LANE + 1.2, 0.2), new THREE.MeshStandardMaterial({ color: 0xbcc6cc, roughness: 0.9 }));
plat.position.set(BEAM.x0 - 3, 0, -0.1); plat.receiveShadow = true; scene.add(plat);

// the beams: 40 planks each, the sides in the chip's colour, a white centre line
const wood = [new THREE.MeshStandardMaterial({ color: 0xcaa47b, roughness: 0.8 }), new THREE.MeshStandardMaterial({ color: 0xbf976b, roughness: 0.8 })];
const pillarMat = new THREE.MeshStandardMaterial({ color: 0x7f8c95, roughness: 0.7 });
const lineMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 });
L.forEach((l, i) => {
  const y0 = yOf(i), side = new THREE.MeshStandardMaterial({ color: new THREE.Color(l.color), roughness: 0.6 });
  BEAM.widths.forEach((w, k) => {
    const top = wood[k % 2], m = new THREE.Mesh(new THREE.BoxGeometry(BEAM.plank - 0.006, w, 0.2), [top, top, side, side, top, top]);
    m.position.set(BEAM.x0 + (k + 0.5) * BEAM.plank, y0, -0.1); m.castShadow = m.receiveShadow = true; scene.add(m);
    if (k % 4 === 3) {
      const p = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, -BEAM.pit - 0.2), pillarMat);
      p.position.set(BEAM.x0 + (k + 1) * BEAM.plank, y0, (BEAM.pit - 0.2) / 2); p.castShadow = true; scene.add(p);
    }
  });
  const cl = new THREE.Mesh(new THREE.PlaneGeometry(END - BEAM.x0, 0.012), lineMat); cl.position.set((END + BEAM.x0) / 2, y0, 0.001); scene.add(cl);
});

// distance and width signs beside the beams, every 2 m
function sign(text, sub) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 128; const g = c.getContext("2d");
  g.fillStyle = "#34495e"; g.font = "600 64px Geist, Helvetica, Arial"; g.textAlign = "center"; g.fillText(text, 128, 66);
  g.fillStyle = "#34495e99"; g.font = "36px Geist, Helvetica, Arial"; g.fillText(sub, 128, 112);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  return new THREE.Mesh(new THREE.PlaneGeometry(1.1, 0.55), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false }));
}
for (let x = 2; x <= 20; x += 2) {
  for (const s of [-1, 1]) {
    const m = sign(`${x} m`, `${Math.round(widthAt(x - 0.01) * 100)} cm`);
    if (s > 0) continue;
    m.position.set(x, -((L.length / 2) * LANE + 0.45), -0.02); m.rotation.z = -Math.PI / 2; scene.add(m);
  }
  const tick = new THREE.Mesh(new THREE.PlaneGeometry(0.03, L.length * LANE), new THREE.MeshBasicMaterial({ color: 0x34495e, transparent: true, opacity: 0.25, depthWrite: false }));
  tick.position.set(x, 0, BEAM.pit + 0.004); scene.add(tick);
}

// ---------- the G1, posed by its own forward kinematics ----------
const geos = G1.geoms.map((g) => {
  const b = new THREE.BufferGeometry(); b.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(g.v), 3)); b.setIndex(g.f);
  const flat = b.toNonIndexed(); flat.computeVertexNormals(); return flat;
});
const gLocal = G1.geoms.map((g) => new THREE.Matrix4().compose(new THREE.Vector3(...g.pos), new THREE.Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]), new THREE.Vector3(1, 1, 1)));
const bLocal = G1.tree.map((b) => new THREE.Matrix4().compose(new THREE.Vector3(...b.pos), new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]), new THREE.Vector3(1, 1, 1)));
const robots = L.map((l) => {
  const mats = G1.geoms.map((g) => new THREE.MeshStandardMaterial({ color: new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]), roughness: 0.55, metalness: 0.1 }));
  // the pelvis in the chip's colour, to tell them apart
  G1.geoms.forEach((g, k) => { if (g.body === 0) mats[k].color.set(l.color); });
  const meshes = geos.map((geo, k) => { const m = new THREE.Mesh(geo, mats[k]); m.matrixAutoUpdate = false; m.castShadow = true; scene.add(m); return m; });
  return { meshes, mats };
});
const Mb = G1.tree.map(() => new THREE.Matrix4()), T1 = new THREE.Matrix4(), T2 = new THREE.Matrix4(), T3 = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), AX = new THREE.Vector3(), ONE = new THREE.Vector3(1, 1, 1);
function pose(r, q, y0) {
  for (let i = 0; i < G1.tree.length; i++) {
    const b = G1.tree[i];
    if (b.parent < 0) Mb[i].compose(V.set(q[0], q[1] + y0, q[2]), Q.set(q[4], q[5], q[6], q[3]), ONE);
    else {
      Mb[i].multiplyMatrices(Mb[b.parent], bLocal[i]);
      if (b.joint) {
        const jp = b.joint.pos;
        T1.makeTranslation(jp[0], jp[1], jp[2]).multiply(T2.makeRotationAxis(AX.set(...b.joint.axis).normalize(), q[b.joint.q])).multiply(T3.makeTranslation(-jp[0], -jp[1], -jp[2]));
        Mb[i].multiply(T1);
      }
    }
  }
  G1.geoms.forEach((g, k) => r.meshes[k].matrix.multiplyMatrices(Mb[g.body], gLocal[k]));
}

// ---------- footprints: where each foot came down, in the chip's colour ----------
const fpGeo = new THREE.PlaneGeometry(0.2, 0.075);
let prints = [];
function makePrints() {
  prints.forEach((im) => { scene.remove(im); im.dispose(); });
  prints = L.map((l, i) => {
    const im = new THREE.InstancedMesh(fpGeo, new THREE.MeshBasicMaterial({ color: new THREE.Color(l.color), transparent: true, opacity: 0.8, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }), Math.max(1, l.race.steps.length));
    const M = new THREE.Matrix4();
    l.race.steps.forEach((s, k) => { M.makeTranslation(s[2] + 0.035, s[3] + yOf(i), 0.003); im.setMatrixAt(k, M); });
    im.count = 0; im.renderOrder = 3; im.frustumCulled = false; scene.add(im); return im;
  });
}
makePrints();
// where it fell: a red cross on the beam
const offMarks = L.map((l, i) => {
  const g = new THREE.Group(), mat = new THREE.MeshBasicMaterial({ color: 0xd64541 });
  for (const a of [Math.PI / 4, -Math.PI / 4]) { const b = new THREE.Mesh(new THREE.PlaneGeometry(0.42, 0.06), mat); b.rotation.z = a; g.add(b); }
  g.visible = false; scene.add(g);
  return { g, ev: null };
});
function placeMarks() { offMarks.forEach((m, i) => { m.ev = L[i].race.events.find((e) => e.kind === "fall"); m.g.position.set(m.ev ? m.ev.x : 0, yOf(i), 0.006); }); }
placeMarks();

// ---------- the wind: streaks blowing across, as strong as the gust ----------
const NSTREAK = 260, sp = new Float32Array(NSTREAK * 6), streakPts = Array.from({ length: NSTREAK }, () => [Math.random(), Math.random(), Math.random(), 0.6 + Math.random() * 0.8]);
const streakGeo = new THREE.BufferGeometry(); streakGeo.setAttribute("position", new THREE.BufferAttribute(sp, 3));
const streakMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false });
const streaks = new THREE.LineSegments(streakGeo, streakMat); streaks.frustumCulled = false; streaks.renderOrder = 5; scene.add(streaks);
const gustAt = (tt) => { const g = LV.gust_n, u = Math.min(g.length - 1, tt * HZ), k = Math.floor(u), a = u - k; return g.length ? g[k] * (1 - a) + g[Math.min(g.length - 1, k + 1)] * a : 0; };
const SPAN_Y = L.length * LANE + 6;
function wind(dt, tt, x0) {
  const g = LV.wind_n ? gustAt(tt) : 0, a = Math.abs(g) / WMAX, v = Math.sign(g) * (3 + 9 * a);
  streakMat.opacity = Math.min(0.85, a * 1.3);
  streakPts.forEach((p, k) => {
    p[1] = (p[1] + (v * p[3] * dt) / SPAN_Y + 1) % 1;
    const x = x0 - 4 + p[0] * 22, y = -SPAN_Y / 2 + p[1] * SPAN_Y, z = -1 + p[2] * 3.4, len = (0.25 + 1.6 * a) * p[3] * Math.sign(g || 1);
    sp.set([x, y, z, x, y - len, z], k * 6);
  });
  streakGeo.attributes.position.needsUpdate = true;
  return g;
}

// ---------- replay ----------
let t = 0, speed = 2, playing = false, last = 0, camX = 0, bannerUntil = 0, over = 1, allDone = false, started = false;
const Qf = new Float32Array(STRIDE);
function frameAt(i, tt) {
  const f = frames[i], n = nFrames[i], u = Math.min(n - 1, tt * HZ), k = Math.floor(u), a = u - k, k2 = Math.min(n - 1, k + 1);
  for (let j = 0; j < STRIDE; j++) Qf[j] = f[k * STRIDE + j] * (1 - a) + f[k2 * STRIDE + j] * a;
  const qn = Math.hypot(Qf[3], Qf[4], Qf[5], Qf[6]) || 1; for (let j = 3; j < 7; j++) Qf[j] /= qn;
  return Qf;
}
const state = L.map(() => ({ off: false, x: 0, steps: 0 }));
const now = () => performance.now() / 1000;
function banner(l, text) { const b = $("#banner"); b.style.setProperty("--c", l.color); b.innerHTML = `<i></i>${text}`; b.className = "banner on"; bannerUntil = now() + 2.2 / Math.max(1, speed / 2); }
function reset() {
  t = 0; camX = 0; allDone = false;
  state.forEach((s, i) => { Object.assign(s, { off: false, x: 0, steps: 0 }); $(`#rank-${i}`).textContent = ""; $(`#st-${i}`).textContent = "walking"; $(`#st-${i}`).className = "st"; $(`#tag-${i}`).classList.remove("off"); offMarks[i].g.visible = false; });
  $("#banner").className = "banner";
}
// the mini-map: the beam from above, narrowing from 70 to 20 cm, with a marker where the camera is
const MM = { w: 200, h: 34, x: (x) => 4 + (x - BEAM.x0) / (END - BEAM.x0) * 192 };
(() => {
  const k = 26 / Math.max(...BEAM.widths), top = [], bot = [];
  BEAM.widths.forEach((w, i) => { for (const e of [0, 1]) { const x = MM.x(BEAM.x0 + (i + e) * BEAM.plank).toFixed(1); top.push(`${x},${(17 - w * k / 2).toFixed(1)}`); bot.unshift(`${x},${(17 + w * k / 2).toFixed(1)}`); } });
  $("#minimap").innerHTML = `<polygon points="${top.concat(bot).join(" ")}" fill="#caa47b"/><rect id="mmark" x="3" y="0" width="2.5" height="${MM.h}" fill="#34495e"/>`;
})();
const P = new THREE.Vector3();
function update(dt) {
  if (playing) t += dt * speed;
  let all = true, sx = 0, ns = 0, maxX = 0;
  L.forEach((l, i) => {
    const s = state[i], end = l.race.frames / HZ, tt = Math.min(t, end), q = frameAt(i, tt);
    pose(robots[i], q, yOf(i));
    while (s.steps < l.race.steps.length && l.race.steps[s.steps][0] <= tt) s.steps++;
    prints[i].count = s.steps;
    const ev = offMarks[i].ev;
    if (!s.off) s.x = Math.max(s.x, q[0]);
    if (ev && !s.off && tt >= ev.t) {
      s.off = true; s.x = ev.x; offMarks[i].g.visible = true;
      $(`#st-${i}`).textContent = "off the beam"; $(`#st-${i}`).className = "st off"; $(`#tag-${i}`).classList.add("off");
      if (playing) banner(l, `${l.brand} steps off at ${ev.x.toFixed(1)} m, where the beam is ${Math.round(widthAt(ev.x) * 100)} cm wide`);
    }
    $(`#dist-${i}`).textContent = Math.max(0, s.x).toFixed(1);
    $(`#tagd-${i}`).textContent = s.off ? `off at ${s.x.toFixed(1)} m` : `${Math.max(0, s.x).toFixed(1)} m`;
    $(`#prog-${l.id}`).setAttribute("width", (100 * Math.max(0, s.x) / END).toFixed(2));
    if (!s.off) { sx += q[0]; ns++; }
    maxX = Math.max(maxX, s.x);
    // the tag floats over the robot's head (or where it fell)
    P.set(s.off ? s.x : q[0], yOf(i) + (s.off ? 0 : q[1]), s.off ? 0.35 : q[2] + 0.75).project(camera);
    const tag = $(`#tag-${i}`), W = canvas.clientWidth, H = canvas.clientHeight;
    tag.style.transform = `translate(${((P.x + 1) / 2 * W).toFixed(1)}px, ${((1 - P.y) / 2 * H).toFixed(1)}px) translate(-50%, -100%)`;
    tag.style.visibility = P.z < 1 ? "visible" : "hidden";
    all = all && t >= end;
  });
  // the camera follows the robots still walking (or the last to fall)
  const want = ns ? sx / ns : maxX;
  camX += (want - camX) * (1 - Math.exp(-dt / 0.6));
  // once all are off: rise to look down on the whole beam, every footprint in view
  over += ((allDone || !started ? 1 : 0) - over) * (1 - Math.exp(-dt / 0.9));
  const mix = (a, b) => a + (b - a) * over, mid = (END + BEAM.x0) / 2;
  const tf = Math.tan((camera.fov / 2) * Math.PI / 180), hTop = Math.max((L.length * LANE / 2 + 0.6) / tf, (END - BEAM.x0) / 2 / (tf * camera.aspect)) * 1.16;
  camera.up.set(0, over, 1 - over).normalize();     // top view: the beams run left to right
  // following: further back on narrower screens, so all six lanes stay in view
  const k = window.camK ?? Math.max(1, 1.6 / camera.aspect), fx = camX + 2.6;
  if (window.camSide) {   // video only: from the side and above, the six beams stacked top to bottom
    const [D, H, A] = window.camSide;
    camera.position.set(mix(camX + A, mid), mix(-D, -0.4), mix(H, hTop)); camera.lookAt(mix(camX + A, mid), mix(0.2, -0.4), mix(0, 0));
  } else {
    camera.position.set(mix(fx - 8.8 * k, mid), mix(-3.4 * k, -0.4), mix(-0.35 + 4.75 * k, hTop)); camera.lookAt(mix(fx, mid), mix(0, -0.4), mix(-0.35, 0));
  }
  scene.fog.near = 14 + 30 * over; scene.fog.far = 34 + 30 * over;
  const g = wind(dt, t, camX);
  if (LV.wind_n) {      // the gauge: arrow the way the wind blows on screen, length by strength
    const a = P.set(camX + 4, 0, 0).project(camera).clone(), b = P.set(camX + 4, Math.sign(g || 1), 0).project(camera);
    const ang = Math.atan2(-(b.y - a.y) * canvas.clientHeight, (b.x - a.x) * canvas.clientWidth) * 180 / Math.PI;
    $("#warrow").style.transform = `rotate(${ang.toFixed(1)}deg) scaleX(${(0.35 + 0.65 * Math.abs(g) / LV.wind_n).toFixed(2)})`;
    $("#warrow").style.opacity = (0.25 + 0.75 * Math.abs(g) / LV.wind_n).toFixed(2);
    $("#wforce").textContent = `${Math.abs(g).toFixed(1)} N`;
  }
  sun.position.set(camX - 4, -6, 12); sun.target.position.set(camX + 2, 0, 0);
  $("#width").textContent = `${Math.round(widthAt(Math.max(0, camX)) * 100)} cm`;
  $("#mmark").setAttribute("x", (MM.x(Math.max(0, Math.min(END, camX))) - 1).toFixed(1));
  $("#clock").textContent = `${t.toFixed(1)} s`;
  if (bannerUntil && now() > bannerUntil) { $("#banner").className = "banner"; bannerUntil = 0; }
  if (all && playing) {
    playing = false; allDone = true; $("#go").disabled = false; $("#go").firstChild.textContent = "Walk again ";
    order.forEach((i, k) => { $(`#rank-${i}`).textContent = ["1st", "2nd", "3rd", "4th", "5th", "6th"][k]; });
  }
}
function render() {
  const c = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(c.width * renderer.getPixelRatio()) || canvas.height !== Math.round(c.height * renderer.getPixelRatio())) {
    renderer.setSize(c.width, c.height, false); camera.aspect = c.width / c.height; camera.updateProjectionMatrix();
  }
  renderer.render(scene, camera);
}
let inView = false, drawn = false;
new IntersectionObserver((es) => { inView = es[0].isIntersecting; }).observe(canvas.parentElement);   // no drawing while the race is scrolled away
function loop(tm) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (tm - last) / 1000 || 0); last = tm;
  if (!inView && drawn) return;
  drawn = true;
  render(); update(dt);
}
let cd = [];
$("#go").onclick = () => {      // a countdown from 3 while the camera glides down from above to behind the robots
  reset(); started = true; playing = false; $("#go").disabled = true;
  cd.forEach(clearTimeout);
  const show = (txt) => { const e = $("#count"); e.textContent = txt; e.hidden = !txt; e.classList.remove("pop"); void e.offsetWidth; e.classList.add("pop"); };
  cd = ["3", "2", "1", "Go!"].map((txt, k) => setTimeout(() => show(txt), k * 1000));
  cd.push(setTimeout(() => { playing = true; }, 3000), setTimeout(() => show(""), 3700));
};
async function setLevel(k) {
  document.querySelectorAll("#wind button").forEach((x) => x.classList.toggle("on", +x.dataset.k === k));
  playing = false; started = false; cd.forEach(clearTimeout); $("#count").hidden = true; $("#go").disabled = true;
  const f = await loadLevel(k);
  lv = k; LV = LEVELS[k]; L = LV.lanes; frames = f; nFrames = f.map((a) => a.length / STRIDE);
  cards(); makePrints(); placeMarks(); reset();
  $("#wgauge").hidden = !LV.wind_n; $("#wmax").textContent = `gusts up to ${LV.wind_n} N`;
  $("#go").firstChild.textContent = "Start "; $("#go").disabled = false;
}
$("#wind").innerHTML = LEVELS.map((v, k) => `<button data-k="${k}"${k ? "" : ' class="on"'}>${v.wind_n ? `${v.wind_n} N` : "none"}</button>`).join("");
document.querySelectorAll("#wind button").forEach((b) => b.onclick = () => setLevel(+b.dataset.k));
document.querySelectorAll("#speed button").forEach((b) => b.onclick = () => { speed = +b.dataset.s; document.querySelectorAll("#speed button").forEach((x) => x.classList.toggle("on", x === b)); });
$("#loading").hidden = true; $("#go").disabled = false;
window.__beam = { get t() { return t; }, set t(v) { t = v; }, start: () => $("#go").click(), get playing() { return playing; }, level: setLevel };
requestAnimationFrame(loop);
