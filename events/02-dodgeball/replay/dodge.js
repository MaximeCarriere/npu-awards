// Dodgeball sprint replay: six recorded races (one per chip, same throws), each in its own panel.
// The physics ran offline (MuJoCo, the G1 and its walking policy); here the recorded poses are replayed:
// the robot is posed with its own forward kinematics (data/g1.json), the balls from their recorded positions.
import * as THREE from "three";

const $ = (s) => document.querySelector(s);
const sd = (a) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / (a.length - 1)); };
const [RACE, G1] = await Promise.all(["data/race.json", "data/g1.json"].map((u) => fetch(u).then((r) => r.json())));
const L = RACE.lanes, HZ = RACE.record_hz, NB = RACE.frame.balls, STRIDE = RACE.frame.qpos + 3 * NB, SEP = 60;
const b64f32 = (s) => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
const frames = await Promise.all(L.map((l) => fetch(`data/lane-${l.id}.json`).then((r) => r.json()).then((j) => b64f32(j.f32))));

// ---------- cards and panels ----------
const HALF = (RACE.rules.fov_deg / 2) * Math.PI / 180;
const eyes = (n) => `<svg width="30" height="30" viewBox="-15 -15 30 30">${[0, 1, 2, 3, 4, 5].map((k) => {
  const on = k < n, a = (2 * Math.PI * k) / Math.max(n, 1) + Math.PI / 2, p = (t) => [10 * Math.cos(a + t), -10 * Math.sin(a + t)];
  const [x1, y1] = p(-HALF), [x2, y2] = p(HALF);
  return on ? `<path d="M0 0 L${x1.toFixed(1)} ${y1.toFixed(1)} A10 10 0 0 0 ${x2.toFixed(1)} ${y2.toFixed(1)} Z" fill="currentColor" opacity=".55"/>` : "";
}).join("")}<circle r="3.2" fill="#34495e"/><circle r="12" fill="none" stroke="#34495e38"/></svg>`;
const ms = (v) => (v < 1 ? `${(v * 1000).toFixed(0)} µs` : `${v.toFixed(v < 10 ? 1 : 0)} ms`);
// ranks: fewest hits over all the races (the replay is one of them, RACE.rec_seed)
$("#cards").innerHTML = L.map((l, i) => `
  <div class="card" style="--c:${l.color}">
    <span class="rank" id="rank-${i}"></span>
    <div class="brand">${l.brand}</div><div class="npu" title="${l.npu}">${l.npu}</div>
    <div class="eyes" style="color:${l.color}">${eyes(l.cams)}<span>${l.cams ? `<b>${l.cams}</b> cam${l.cams === 1 ? "" : "s"} · ${l.cams * RACE.rules.fov_deg}°` : `<b class="warn">blind</b> <span class="grey">· its NPU build answers wrongly</span>`}</span></div>
    <div class="row"><span>detections/s</span><b>${l.fps.toFixed(0)}</b></div>
    <div class="row"><span>sees a ball after</span><b>${ms(l.det_p50)}</b></div>
    <div class="row" title="On our test frame, the objects the float model finds that this NPU's build finds too"><span>objects found</span><b class="${l.check && l.check.agree < l.check.fp32 ? "warn" : ""}">${l.check ? `${l.check.agree} / ${l.check.fp32}` : "–"}</b></div>
    <div class="row"><span>walking AI</span><b>${ms(l.walk_p50)}</b></div>
    <div class="res"><span class="n" id="hits-${i}">0</span><small>/ 10 avoided</small><small style="margin-left:auto">ball <b id="time-${i}">0</b> / 10</small></div>
    <div class="avg">${RACE.races} races: <b>${(10 - l.avg.hits).toFixed(2)} ± ${sd(l.avg.race_hits).toFixed(1)} / 10</b></div>
  </div>`).join("");
$("#panels").innerHTML = L.map((l, i) => `
  <div class="panel" id="panel-${i}" style="--c:${l.color}">
    <span class="lab"><i></i>${l.brand}<small>${l.cams ? `${l.cams} cam · ${ms(l.det_p50)}` : "blind"}</small></span>
    <span class="live" id="live-${i}"></span><span class="flash" id="flash-${i}"></span>
  </div>`).join("");

// ---------- scene ----------
const canvas = $("#view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true; renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.setScissorTest(true);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xe3e8ea);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c2cc, 1.7));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(-20, -30, 60); scene.add(sun);

// the 100 m straight, one per lane, far apart so each panel sees only its own
for (let i = 0; i < L.length; i++) {
  const y0 = i * SEP, band = new THREE.Mesh(new THREE.PlaneGeometry(130, 6), new THREE.MeshStandardMaterial({ color: new THREE.Color(L[i].color).lerp(new THREE.Color(0xffffff), 0.82), roughness: 1 , polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 }));
  band.position.set(50, y0, 0.001); scene.add(band);
  const line = (x, w, col) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, 6), new THREE.MeshBasicMaterial({ color: col })); m.position.set(x, y0, 0.003); scene.add(m); };
  for (let x = 10; x < 100; x += 10) line(x, 0.06, 0xffffff);
  line(0, 0.2, 0x34495e);
  for (const s of [-3, 3]) { const e = new THREE.Mesh(new THREE.PlaneGeometry(130, 0.06), new THREE.MeshBasicMaterial({ color: 0xffffff })); e.position.set(50, y0 + s, 0.003); scene.add(e); }
}
const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, L.length * SEP + 200), new THREE.MeshStandardMaterial({ color: 0xdde3e6, roughness: 1 , polygonOffset: true, polygonOffsetFactor: 4, polygonOffsetUnits: 4 }));
ground.position.set(50, (L.length - 1) * SEP / 2, 0); scene.add(ground);

// ---------- the G1, posed by its own forward kinematics ----------
const geos = G1.geoms.map((g) => {
  const b = new THREE.BufferGeometry(); b.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(g.v), 3)); b.setIndex(g.f);
  const flat = b.toNonIndexed(); flat.computeVertexNormals(); return flat;
});
const gLocal = G1.geoms.map((g) => new THREE.Matrix4().compose(new THREE.Vector3(...g.pos), new THREE.Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]), new THREE.Vector3(1, 1, 1)));
const bLocal = G1.tree.map((b) => new THREE.Matrix4().compose(new THREE.Vector3(...b.pos), new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]), new THREE.Vector3(1, 1, 1)));
const robots = L.map((l) => {
  const mats = G1.geoms.map((g) => new THREE.MeshStandardMaterial({ color: new THREE.Color(g.rgba[0], g.rgba[1], g.rgba[2]), roughness: 0.55, metalness: 0.1, emissive: 0x000000 }));
  const meshes = geos.map((geo, k) => { const m = new THREE.Mesh(geo, mats[k]); m.matrixAutoUpdate = false; m.castShadow = true; scene.add(m); return m; });
  // a band of the lane's colour round the chest, to tell them apart
  return { meshes, mats };
});
const Mb = G1.tree.map(() => new THREE.Matrix4()), T1 = new THREE.Matrix4(), T2 = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), AX = new THREE.Vector3();
function pose(r, q, y0) {
  for (let i = 0; i < G1.tree.length; i++) {
    const b = G1.tree[i];
    if (b.parent < 0) {
      Mb[i].compose(V.set(q[0], q[1] + y0, q[2]), Q.set(q[4], q[5], q[6], q[3]), T1.identity() && new THREE.Vector3(1, 1, 1));
    } else {
      Mb[i].multiplyMatrices(Mb[b.parent], bLocal[i]);
      if (b.joint) {
        const jp = b.joint.pos;
        T1.makeTranslation(jp[0], jp[1], jp[2]).multiply(T2.makeRotationAxis(AX.set(...b.joint.axis).normalize(), q[b.joint.q])).multiply(new THREE.Matrix4().makeTranslation(-jp[0], -jp[1], -jp[2]));
        Mb[i].multiply(T1);
      }
    }
  }
  G1.geoms.forEach((g, k) => r.meshes[k].matrix.multiplyMatrices(Mb[g.body], gLocal[k]));
}

// ---------- balls and the cameras' view on the ground ----------
const ballGeo = new THREE.SphereGeometry(RACE.rules.ball_r, 24, 16);
const lanesV = L.map((l, i) => {
  const balls = Array.from({ length: NB }, () => {
    const m = new THREE.Mesh(ballGeo, new THREE.MeshStandardMaterial({ color: 0xe8590c, roughness: 0.6 })); m.castShadow = true; scene.add(m);
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.025, 8, 32), new THREE.MeshBasicMaterial({ color: 0x00b894 })); ring.visible = false; scene.add(ring);
    // a trail: where the ball was over the last half second
    const TN = 14, tg = new THREE.BufferGeometry(); tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(TN * 3), 3));
    const trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: 0xe8590c, transparent: true, opacity: 0.55 })); trail.frustumCulled = false; scene.add(trail);
    return { m, ring, trail, TN };
  });
  const wedges = Array.from({ length: l.cams }, () => {
    const w = new THREE.Mesh(new THREE.CircleGeometry(2.2, 40, -HALF, 2 * HALF), new THREE.MeshBasicMaterial({ color: new THREE.Color(l.color).multiplyScalar(0.7), transparent: true, opacity: 0.38, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 }));
    scene.add(w); return w;
  });
  const cam = new THREE.PerspectiveCamera(42, 1.6, 0.1, 300); cam.up.set(0, 0, 1);
  return { balls, wedges, cam, camP: new THREE.Vector3(-8, i * SEP - 6, 5), y0: i * SEP };
});

// ---------- replay ----------
let t = 0, speed = 2, playing = false, last = 0;
const state = L.map(() => ({ ev: 0, hits: 0, falls: 0, thrown: 0, seen: new Set(), flashUntil: 0, done: false }));
let intro = 0, introStart = 0;   // 0: the front view, before the start; 1: behind the robot (the race)
const nFrames = frames.map((f) => f.length / STRIDE);
const Qf = new Float32Array(STRIDE);
function frameAt(i, tt) {
  const f = frames[i], n = nFrames[i], u = Math.min(n - 1, tt * HZ), k = Math.floor(u), a = u - k, k2 = Math.min(n - 1, k + 1);
  for (let j = 0; j < STRIDE; j++) Qf[j] = f[k * STRIDE + j] * (1 - a) + f[k2 * STRIDE + j] * a;
  const qn = Math.hypot(Qf[3], Qf[4], Qf[5], Qf[6]) || 1; for (let j = 3; j < 7; j++) Qf[j] /= qn;
  return Qf;
}
const now = () => performance.now() / 1000;
function flash(i, text, cls, s = 0.7) { const el = $(`#flash-${i}`); el.textContent = text; el.className = `flash on ${cls || ""}`; state[i].flashUntil = now() + s / Math.max(1, speed / 2); }
function reset() {
  t = 0; state.forEach((s, i) => { Object.assign(s, { ev: 0, hits: 0, dodged: 0, falls: 0, thrown: 0, seen: new Set(), flashUntil: 0, done: false }); $(`#rank-${i}`).textContent = ""; $(`#time-${i}`).textContent = "0"; $("#result").hidden = true; robots[i].mats.forEach((m) => m.emissive.setHex(0)); });
}
function update(dt) {
  if (playing) t += dt * speed;
  if (introStart) intro = Math.min(1, (now() - introStart) / 3);
  let all = true;
  L.forEach((l, i) => {
    const s = state[i], race = l.race, end = race.frames / HZ;
    const tt = Math.min(t, end), q = Float32Array.from(frameAt(i, tt)), V0 = lanesV[i];
    pose(robots[i], q, V0.y0);
    // events up to now
    while (s.ev < race.events.length && race.events[s.ev].t <= tt) {
      const e = race.events[s.ev++];
      if (e.kind === "hit") { s.hits++; flash(i, "HIT", "", 0.8); robots[i].mats.forEach((m) => m.emissive.setHex(0x991b1b)); s.redUntil = now() + 0.3; }
      if (e.kind === "seen") s.seen.add(e.ball);
      if (e.kind === "dodged") { s.dodged = (s.dodged || 0) + 1; if (!s.flashUntil) flash(i, "DODGED", "dodge", 0.6); }
      if (e.kind === "throw") { s.seen.delete(e.ball); s.thrown++; }
      if (e.kind === "fall") { s.falls++; flash(i, "DOWN", "", 1.6); }
      if (e.kind === "finish") flash(i, `${10 - s.hits} / 10`, "fin", 3);
    }
    if (s.redUntil && now() > s.redUntil) { robots[i].mats.forEach((m) => m.emissive.setHex(0)); s.redUntil = 0; }
    if (s.flashUntil && now() > s.flashUntil) { $(`#flash-${i}`).className = "flash"; s.flashUntil = 0; }
    // balls
    for (let b = 0; b < NB; b++) {
      const o = 19 + 3 * b, x = q[o], y = q[o + 1], z = q[o + 2], vis = x > -40, B = V0.balls[b];
      B.m.visible = vis; B.m.position.set(x, y + V0.y0, z);
      B.ring.visible = vis && s.seen.has(b) && z > 0.3; B.ring.position.copy(B.m.position); B.ring.lookAt(V0.cam.position);
      const pa = B.trail.geometry.attributes.position;
      for (let k = 0; k < B.TN; k++) {
        const tk = Math.max(0, tt - (k * 0.5) / B.TN), qk = frameAt(i, tk);   // note: frameAt reuses its buffer
        const xk = qk[o], yk = qk[o + 1], zk = qk[o + 2];
        pa.setXYZ(k, xk, yk + V0.y0, zk);
      }
      pa.needsUpdate = true; B.trail.visible = vis && z > 0.15;
    }
    // the cameras' fields of view, turning with the body
    const w = q[3], qx = q[4], qy = q[5], qz = q[6], yaw = Math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz));
    V0.wedges.forEach((wd, k) => { wd.position.set(q[0], q[1] + V0.y0, 0.02); wd.renderOrder = 2; wd.rotation.z = yaw + (2 * Math.PI * k) / l.cams; });
    // chase camera
    // before the start: in front of the robot, a little above, so its cameras' view shows; during the
    // countdown the camera glides round behind it
    const k = intro < 1 ? 0.5 - 0.5 * Math.cos(Math.PI * intro) : 1;
    const front = new THREE.Vector3(q[0] + 5.2, q[1] + V0.y0 - 1.2, 3.6), back = new THREE.Vector3(q[0] - 4.6, q[1] + V0.y0 - 2.6, 2.5);
    const want = front.lerp(back, k);
    if (k < 1) V0.camP.copy(want); else V0.camP.lerp(want, 1 - Math.exp(-dt / 0.25));
    V0.cam.position.copy(V0.camP); V0.cam.lookAt(q[0] + 1.6 * k, q[1] + V0.y0, 0.75);
    const done = t >= end;
    $(`#live-${i}`).innerHTML = `ball ${s.thrown}/10 · <b class="${s.hits ? "hit" : ""}">${s.hits} hit${s.hits === 1 ? "" : "s"}</b>${s.falls ? ` · ${s.falls} down` : ""}`;
    $(`#hits-${i}`).textContent = s.thrown - s.hits;
    $(`#time-${i}`).textContent = s.thrown;
    if (done && !s.done) s.done = true;
    all = all && done;
  });
  $("#clock").textContent = `${t.toFixed(1)} s`;
  if (all && playing) {
    playing = false; $("#go").disabled = false; $("#go").firstChild.textContent = "Run it again ";
    // ranks from the average over all races; equal scores share a place
    const sc = L.map((l) => Math.round((10 - l.avg.hits) * 100) / 100);
    L.forEach((l, i) => { const k = 1 + sc.filter((v) => v > sc[i]).length; $(`#rank-${i}`).textContent = ["1st", "2nd", "3rd", "4th", "5th", "6th"][k - 1] + (sc.filter((v) => v === sc[i]).length > 1 ? " =" : ""); });
    const best = Math.max(...sc), win = L.filter((l, i) => sc[i] === best).map((l) => l.brand);
    const names = win.length > 1 ? `${win.slice(0, -1).join(", ")} and ${win.at(-1)} tie` : `${win[0]} wins`;
    $("#result").innerHTML = `<b>${names}</b>: ${best.toFixed(2)} balls avoided out of 10, on average over ${RACE.races} races.<br>They see all around; one camera sees only ahead.`;
    $("#result").hidden = false;
  }
}
function render() {
  const c = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(c.width * renderer.getPixelRatio())) renderer.setSize(c.width, c.height, false);
  L.forEach((l, i) => {
    const p = $(`#panel-${i}`).getBoundingClientRect(), x = p.left - c.left, y = c.bottom - p.bottom;
    renderer.setViewport(x, y, p.width, p.height); renderer.setScissor(x, y, p.width, p.height);
    const cam = lanesV[i].cam; cam.aspect = p.width / p.height; cam.updateProjectionMatrix();
    renderer.render(scene, cam);
  });
}
let inView = false, drawn = false;
new IntersectionObserver((es) => { inView = es[0].isIntersecting; }).observe(canvas.parentElement);   // no drawing while the race is scrolled away
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now;
  if (!inView && drawn) return;
  drawn = true;
  update(dt); render();
}
let cd = [];
$("#go").onclick = () => {      // a countdown from 3, then the race
  reset(); playing = false; $("#go").disabled = true; intro = 0; introStart = now(); $("#scrim").hidden = false;
  cd.forEach(clearTimeout);
  const show = (txt) => { const e = $("#count"); e.textContent = txt; e.hidden = !txt; e.classList.remove("pop"); void e.offsetWidth; e.classList.add("pop"); };
  cd = ["3", "2", "1", "Go!"].map((txt, k) => setTimeout(() => show(txt), k * 1000));
  cd.push(setTimeout(() => { playing = true; $("#scrim").hidden = true; }, 3000), setTimeout(() => show(""), 3700));
};
document.querySelectorAll("#speed button").forEach((b) => b.onclick = () => { speed = +b.dataset.s; document.querySelectorAll("#speed button").forEach((x) => x.classList.toggle("on", x === b)); });
$("#loading").hidden = true; $("#go").disabled = false;
window.__dodge = { get t() { return t; }, set t(v) { t = v; }, start: () => $("#go").click(), get playing() { return playing; } };
requestAnimationFrame(loop);
