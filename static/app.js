// app.js

// show the rep counter on screen (set to false to hide it, since it is the weakest part)
const SHOW_REPS = true;
// the mediapipe version to load (replace "latest" with an exact version once it works, before deploying)
const MP_VERSION = "latest";
// the pose model file (the same file used in training)
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";
// samples per second (must match the training pipeline)
const FPS = 15;
// how many frames go in each request to the server
const BATCH = 5;
// the time between samples in milliseconds
const STEP = 1000 / FPS;
// the cpu delegate is closest to the python pipeline; add ?delegate=gpu to the address to try the gpu
const DELEGATE = new URLSearchParams(location.search).get("delegate") === "gpu" ? "GPU" : "CPU";
// pairs of landmark numbers to join with lines
const BONES = [[11, 12], [23, 24], [11, 23], [12, 24], [11, 13], [13, 15], [12, 14], [14, 16],
               [23, 25], [25, 27], [24, 26], [26, 28]];
// the landmarks drawn as dots
const JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
// a colour for each label in the report
const COLORS = { squat: "#3b82f6", pushup: "#ef4444", jumping_jack: "#f59e0b",
                 lunge: "#10b981", bicep_curl: "#8b5cf6", rest: "#9ca3af" };

// a short helper to find an element by id
const $ = (id) => document.getElementById(id);
// the page elements we use
const video = $("cam"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const tutorial = $("tutorial"), tutorialMsg = $("tutorialMsg"), tutorialName = $("tutorialName");
const startBtn = $("startBtn"), stopBtn = $("stopBtn");

// state shared by the functions below
let landmarker = null;      // the pose detector (loaded on the first start)
let stream = null;          // the webcam stream
let running = false;        // true while a workout is in progress
let sid = "";               // the session id sent to the server
let batch = [];             // frames waiting to be sent
let inflight = false;       // true while a request is waiting for the server
let t0 = 0;                 // the time the workout started (ms)
let nextSample = 0;         // the time of the next sample (ms)
let sampleTimes = [];       // recent sample times, to measure the real rate
let lastLabel = "-";        // what the server last said
let currentTutorial = null; // the tutorial currently shown

// turn a label like jumping_jack into "jumping jack"
const pretty = (s) => (s || "").replace(/_/g, " ");
// round a number to a number of decimals
const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
// show a message under the title
const setStatus = (msg) => { $("status").textContent = msg; };


// switch the tutorial video to a different exercise (or none)
function setTutorial(name) {
  // nothing to do if it is already showing
  if (name === currentTutorial) return;
  // remember the new one
  currentTutorial = name;
  // no exercise being counted: show the hint instead of a video
  if (!name) {
    tutorial.hidden = true;
    tutorial.removeAttribute("src");
    tutorial.load();
    tutorialMsg.hidden = false;
    tutorialMsg.textContent = "Start an exercise to see its tutorial here.";
    tutorialName.textContent = "";
    return;
  }
  // show the video for this exercise and play it on a loop
  tutorialMsg.hidden = true;
  tutorial.hidden = false;
  tutorial.src = `/static/tutorials/${name}.mp4`;
  tutorial.play().catch(() => {});
  tutorialName.textContent = pretty(name);
}
// if the video file is missing, say so instead of showing a black box
tutorial.addEventListener("error", () => {
  tutorial.hidden = true;
  tutorialMsg.hidden = false;
  tutorialMsg.textContent = currentTutorial ? `Tutorial video for "${pretty(currentTutorial)}" coming soon.` : "";
});


// draw the skeleton on the overlay (landmarks are in video pixels, like the canvas)
function draw(lm) {
  // clear the previous picture
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  // nothing to draw if nobody was detected
  if (!lm) return;
  // draw the bones
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#38bdf8";
  for (const [a, b] of BONES) {
    ctx.beginPath();
    ctx.moveTo(lm[a][0], lm[a][1]);
    ctx.lineTo(lm[b][0], lm[b][1]);
    ctx.stroke();
  }
  // draw the joints
  ctx.fillStyle = "#facc15";
  for (const j of JOINTS) {
    ctx.beginPath();
    ctx.arc(lm[j][0], lm[j][1], 5, 0, 2 * Math.PI);
    ctx.fill();
  }
}


// show what the server said
function showState(s) {
  // remember the label
  lastLabel = s.label;
  // the big label with its confidence
  $("hudLabel").textContent = `${pretty(s.label)} ${Math.round(s.confidence * 100)}%`;
  // the real sample rate over the last second or two
  let fps = 0;
  if (sampleTimes.length > 1) fps = (sampleTimes.length - 1) * 1000 / (sampleTimes[sampleTimes.length - 1] - sampleTimes[0]);
  // the small info line
  let info = `${fps.toFixed(1)} fps (target ${FPS})`;
  if (SHOW_REPS && s.counting) info += `  |  ${pretty(s.counting)}: ${s.reps[s.counting] || 0} reps`;
  $("hudInfo").textContent = info;
  // the tutorial follows the exercise being counted
  setTutorial(s.counting || null);
}


// send the waiting frames to the server
async function send() {
  // only one request at a time, and only if there is something to send
  if (inflight || batch.length === 0) return;
  // never send more than the server accepts (drop the oldest if we fell behind)
  if (batch.length > 30) batch.splice(0, batch.length - 30);
  // take the frames out of the waiting list
  const frames = batch.splice(0, batch.length);
  inflight = true;
  try {
    // post the frames
    const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ sid, frames }) });
    // the server is full
    if (r.status === 503) { setStatus("The server is busy right now. Please try again in a minute."); running = false; return; }
    // anything else unexpected
    if (!r.ok) { setStatus(`Server error (${r.status}).`); return; }
    // show the answer if the workout is still going
    if (running) showState(await r.json());
  } catch (e) {
    // a network problem
    setStatus("Connection problem. Retrying...");
  } finally {
    // allow the next request
    inflight = false;
  }
}


// take one sample: run the pose model on the current camera frame
function sample(now) {
  // the video size in pixels
  const w = video.videoWidth, h = video.videoHeight;
  // run the pose model (the timestamp must always increase)
  const res = landmarker.detectForVideo(video, now);
  // landmarks in pixels, in the same layout as training: x, y, z, visibility
  let lm = null;
  if (res.landmarks && res.landmarks.length > 0) {
    lm = res.landmarks[0].map((p) => [round(p.x * w, 1), round(p.y * h, 1), round(p.z * w, 1), round(p.visibility ?? 0, 2)]);
  }
  // draw the skeleton
  draw(lm);
  // remember when this sample happened (keep the last 30)
  sampleTimes.push(now);
  if (sampleTimes.length > 30) sampleTimes.shift();
  // add the frame to the waiting list, with its time in seconds since the start
  batch.push({ t: round((now - t0) / 1000, 3), lm });
  // send when a full batch is ready
  if (batch.length >= BATCH) send();
}


// the main loop, called by the browser before every screen update
function loop(now) {
  // stop when the workout ends
  if (!running) return;
  // sample at 15 per second (the screen refreshes faster than that)
  if (video.readyState >= 2 && now >= nextSample) {
    // schedule the next sample, without falling behind the clock
    nextSample = Math.max(nextSample + STEP, now);
    // never let one bad frame stop the loop
    try { sample(now); } catch (e) { console.error(e); }
  }
  // ask for the next screen update
  requestAnimationFrame(loop);
}


// load the pose model the first time
async function loadModel() {
  // load the mediapipe library (the exact file path is from the package layout; see the notes)
  const { FilesetResolver, PoseLandmarker } = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`);
  // load the files the library needs
  const vision = await FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`);
  // create the pose detector
  landmarker = await PoseLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: DELEGATE },
    runningMode: "VIDEO",
    numPoses: 1,
  });
}


// start a workout
async function startWorkout() {
  startBtn.disabled = true;
  $("report").hidden = true;
  try {
    // load the model if needed
    if (!landmarker) { setStatus("Loading the pose model..."); await loadModel(); }
    // open the webcam
    setStatus("Opening the camera...");
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    // make the overlay the same size as the video
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    // reset the state for a new session
    sid = crypto.randomUUID();
    batch = []; sampleTimes = []; inflight = false;
    setTutorial(null);
    $("hudLabel").textContent = "warming up";
    // start the clock and the loop
    t0 = performance.now();
    nextSample = t0;
    running = true;
    stopBtn.disabled = false;
    setStatus("Workout running. Stand back so your whole body is in view, and keep this tab visible.");
    requestAnimationFrame(loop);
  } catch (e) {
    // something failed (camera denied, model could not load, and so on)
    console.error(e);
    setStatus(`Could not start: ${e.message}`);
    startBtn.disabled = false;
  }
}


// finish the workout and show the report
async function stopWorkout() {
  if (!running) return;
  running = false;
  stopBtn.disabled = true;
  // switch the camera off
  stream.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  draw(null);
  setStatus("Building your report...");
  // wait for any request in progress, then send what is left
  while (inflight) await new Promise((r) => setTimeout(r, 50));
  if (batch.length) await send();
  try {
    // ask the server for the report
    const r = await fetch("/api/finish", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sid }) });
    renderReport(r.ok ? await r.json() : null);
    setStatus("Done. Start another workout any time.");
  } catch (e) {
    setStatus("Could not get the report.");
  }
  // allow a new workout
  startBtn.disabled = false;
}


// make an svg element with attributes and optional text
function svgEl(tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}
// format seconds as m:ss
function mmss(s) { const t = Math.round(s); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; }


// draw the timeline graph and the table
function renderReport(r) {
  $("report").hidden = false;
  const chart = $("chart"), table = $("table");
  chart.replaceChildren();
  table.replaceChildren();
  // nothing was recorded
  if (!r || !r.duration_s) { $("summary").textContent = "No workout was recorded."; return; }
  $("summary").textContent = `Total time ${mmss(r.duration_s)}.`;
  // the rows of the graph: exercises first, rest last (the server already orders them)
  const labels = Object.keys(r.time_by_label);
  // sizes
  const W = 760, left = 110, right = 20, top = 10, rowH = 30, axisH = 28;
  const plotW = W - left - right, H = top + labels.length * rowH + axisH;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  // one row per label
  labels.forEach((lab, i) => {
    const y = top + i * rowH;
    // a faint background stripe
    chart.appendChild(svgEl("rect", { x: left, y: y + 3, width: plotW, height: rowH - 6, fill: "currentColor", opacity: 0.06 }));
    // the row name
    chart.appendChild(svgEl("text", { x: left - 8, y: y + rowH / 2 + 4, "text-anchor": "end", fill: "currentColor", "font-size": 13 }, pretty(lab)));
    // a bar for every block of this label
    for (const b of r.timeline.filter((b) => b.label === lab)) {
      const x = left + (b.start / r.duration_s) * plotW;
      const w = Math.max(2, ((b.end - b.start) / r.duration_s) * plotW);
      chart.appendChild(svgEl("rect", { x, y: y + 3, width: w, height: rowH - 6, rx: 3, fill: COLORS[lab] || "#6b7280" }));
    }
  });
  // the time axis: pick a tick spacing that gives about 8 ticks or fewer
  const step = [5, 10, 15, 30, 60, 120, 300, 600].find((s) => r.duration_s / s <= 8) || 600;
  const axisY = top + labels.length * rowH;
  for (let s = 0; s <= r.duration_s; s += step) {
    const x = left + (s / r.duration_s) * plotW;
    chart.appendChild(svgEl("line", { x1: x, x2: x, y1: top, y2: axisY, stroke: "currentColor", opacity: 0.12 }));
    chart.appendChild(svgEl("text", { x, y: axisY + 18, "text-anchor": "middle", fill: "currentColor", "font-size": 12 }, mmss(s)));
  }
  // the table: exercise, time, share (and reps if shown)
  const head = document.createElement("tr");
  for (const h of ["Exercise", "Time", "Share"].concat(SHOW_REPS ? ["Reps"] : [])) {
    const th = document.createElement("th"); th.textContent = h; head.appendChild(th);
  }
  table.appendChild(head);
  for (const lab of labels) {
    const tr = document.createElement("tr");
    // the name with a colour swatch
    const name = document.createElement("td");
    const sw = document.createElement("span"); sw.className = "swatch"; sw.style.background = COLORS[lab] || "#6b7280";
    name.appendChild(sw); name.appendChild(document.createTextNode(pretty(lab)));
    tr.appendChild(name);
    // time and percentage
    const cells = [mmss(r.time_by_label[lab]), `${r.percent_by_label[lab]}%`];
    if (SHOW_REPS) cells.push(lab === "rest" ? "-" : String((r.reps || {})[lab] ?? 0));
    for (const c of cells) { const td = document.createElement("td"); td.textContent = c; tr.appendChild(td); }
    table.appendChild(tr);
  }
}


// wire up the buttons
startBtn.addEventListener("click", startWorkout);
stopBtn.addEventListener("click", stopWorkout);
// wake the server as soon as the page opens (it sleeps when idle on the free plan)
fetch("/healthz").then(() => { setStatus("Ready. Click Start workout."); startBtn.disabled = false; })
                 .catch(() => setStatus("Cannot reach the server."));