"""Single-page darkroom UI served by :mod:`tonecraft.studio` (no external assets)."""

STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tonecraft studio</title>
<style>
:root{--bg:#0e0e10;--panel:#151518;--panel2:#1b1b1f;--line:#26262b;--text:#e7e7ea;--muted:#8c8c96;--accent:#d9a25f;--accent2:#6fb6c8;--ok:#7cc68a}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
header{height:48px;display:flex;align-items:center;gap:14px;padding:0 16px;border-bottom:1px solid var(--line);background:var(--panel)}
header h1{font-size:15px;letter-spacing:.08em;margin:0;font-weight:600}
header h1 span{color:var(--accent)}
header .sp{flex:1}
header .meta{color:var(--muted);font-size:12px}
button{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:7px 12px;font:inherit;cursor:pointer;transition:.15s}
button:hover{border-color:#3a3a42;background:#202026}
button.primary{background:var(--accent);color:#1a1206;border-color:var(--accent);font-weight:600}
button.primary:hover{filter:brightness(1.08)}
button.on{border-color:var(--accent);color:var(--accent)}
button:disabled{opacity:.4;cursor:default}
main{display:grid;grid-template-columns:300px 1fr 300px;height:calc(100% - 48px)}
aside{background:var(--panel);overflow-y:auto;padding:14px;border-right:1px solid var(--line)}
aside.right{border-right:0;border-left:1px solid var(--line)}
section{margin-bottom:18px}
h2{font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin:0 0 8px;font-weight:600}
.drop{border:1px dashed #3a3a42;border-radius:10px;padding:14px;text-align:center;color:var(--muted);cursor:pointer;transition:.15s;position:relative}
.drop.hover{border-color:var(--accent);color:var(--text)}
.drop img{max-width:100%;max-height:90px;border-radius:6px;display:block;margin:6px auto 0}
.drop input{display:none}
.row{display:flex;gap:8px;align-items:center}
.ctl{margin:9px 0}
.ctl label{display:flex;justify-content:space-between;color:var(--muted);font-size:12px;margin-bottom:3px}
.ctl label b{color:var(--text);font-weight:500;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--accent);height:16px}
select{width:100%;background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:6px}
.report{list-style:none;padding:0;margin:8px 0 0}
.report li{padding:6px 8px;border-left:2px solid var(--ok);background:var(--panel2);border-radius:0 6px 6px 0;margin-bottom:5px;font-size:12px}
.looks{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.look{background:var(--panel2);border:1px solid var(--line);border-radius:9px;overflow:hidden;cursor:pointer;transition:.15s;position:relative}
.look:hover{border-color:#3a3a42}
.look.sel{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.look img{width:100%;aspect-ratio:3/2;object-fit:cover;display:block;background:#000}
.look .n{padding:5px 7px 0;font-size:12px;font-weight:600}
.look .r{padding:0 7px 6px;font-size:10.5px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.look .s{position:absolute;top:5px;right:5px;background:rgba(0,0,0,.7);border-radius:20px;padding:1px 7px;font-size:10.5px}
.look .s.top{background:var(--accent);color:#1a1206;font-weight:700}
.stage{position:relative;display:flex;align-items:center;justify-content:center;overflow:hidden;background:#0a0a0b}
.empty{color:var(--muted);text-align:center;max-width:380px}
.empty .big{font-size:22px;color:var(--text);margin-bottom:8px;font-weight:300;letter-spacing:.02em}
.viewer{position:relative;max-width:calc(100% - 40px);max-height:calc(100% - 90px);user-select:none;display:none}
.viewer img{display:block;max-width:100%;max-height:calc(100vh - 180px);border-radius:3px}
.viewer .before{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;clip-path:inset(0 50% 0 0)}
.handle{position:absolute;top:0;bottom:0;width:2px;background:#fff;left:50%;cursor:ew-resize;box-shadow:0 0 8px rgba(0,0,0,.6)}
.handle::after{content:"";position:absolute;top:50%;left:-13px;width:28px;height:28px;margin-top:-14px;border-radius:50%;background:#fff;box-shadow:0 1px 6px rgba(0,0,0,.5)}
.tag{position:absolute;top:10px;padding:2px 8px;border-radius:4px;background:rgba(0,0,0,.6);font-size:11px;letter-spacing:.08em;text-transform:uppercase}
.tag.l{left:10px}.tag.r{right:10px}
.toolbar{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);display:flex;gap:8px;background:rgba(21,21,24,.92);border:1px solid var(--line);border-radius:10px;padding:8px;backdrop-filter:blur(6px)}
.busy{position:absolute;top:12px;left:50%;transform:translateX(-50%);font-size:11px;color:var(--muted);opacity:0;transition:.2s}
.busy.show{opacity:1}
.chips{display:flex;flex-wrap:wrap;gap:5px}
.chip{background:var(--panel2);border:1px solid var(--line);border-radius:20px;padding:2px 9px;font-size:11px;color:var(--muted)}
.swatches{display:flex;height:16px;border-radius:4px;overflow:hidden;margin-top:6px}
.swatches div{flex:1}
.hint{color:var(--muted);font-size:11px}
.toast{position:fixed;bottom:16px;right:16px;background:#3a1e1e;border:1px solid #6b2f2f;color:#ffd6d6;padding:10px 14px;border-radius:8px;display:none;max-width:360px}
</style>
</head>
<body>
<header>
  <h1>tone<span>craft</span> studio</h1>
  <span class="meta" id="meta">drop a photo to begin</span>
  <span class="sp"></span>
  <span class="hint">hold <b>Space</b> to see the original</span>
</header>
<main>
<aside>
  <section>
    <h2>Photo</h2>
    <div class="drop" id="dropPhoto"><input type="file" accept="image/*" id="filePhoto">Drop or click to open a photo<img id="thumbPhoto" hidden></div>
  </section>
  <section>
    <h2>Auto</h2>
    <div class="row"><button class="primary" id="btnAuto" disabled>Auto-Calibrate</button><button id="btnAutoOff" disabled>Off</button></div>
    <div class="ctl"><label>Strength <b id="v_auto_strength">100%</b></label><input type="range" id="auto_strength" min="0" max="1.5" step="0.05" value="1"></div>
    <ul class="report" id="report"></ul>
  </section>
  <section>
    <h2>Scene</h2>
    <div class="chips" id="scene"><span class="chip">no photo</span></div>
    <div class="swatches" id="palette"></div>
  </section>
  <section>
    <h2>Recommended looks</h2>
    <div class="looks" id="looks"><span class="hint">Upload a photo to get looks ranked for it.</span></div>
    <div class="ctl"><label>Look strength <b id="v_look_strength">100%</b></label><input type="range" id="look_strength" min="0" max="1.5" step="0.05" value="1"></div>
    <div class="ctl"><label>Blend with</label><select id="blend_look"><option value="">none</option></select></div>
    <div class="ctl"><label>Blend amount <b id="v_blend_weight">50%</b></label><input type="range" id="blend_weight" min="0" max="1" step="0.05" value="0.5"></div>
  </section>
</aside>
<div class="stage" id="stage">
  <div class="empty" id="empty"><div class="big">Your photo, perfectly balanced.</div>Drop a photo anywhere. Auto-Calibrate fixes white balance and exposure, the recommender ranks looks for this scene, and the mixer fine-tunes every colour. Nothing leaves your computer.</div>
  <div class="viewer" id="viewer">
    <img id="imgAfter" alt="graded">
    <img id="imgBefore" class="before" alt="original">
    <div class="handle" id="handle"></div>
    <span class="tag l">Before</span><span class="tag r">After</span>
  </div>
  <div class="busy" id="busy">rendering…</div>
  <div class="toolbar" id="toolbar" hidden>
    <button id="btnReset">Reset</button>
    <button class="primary" data-fmt="jpeg">Download JPEG</button>
    <button data-fmt="png">PNG</button>
    <button data-fmt="cube" title="3D LUT of the colour grade for Lightroom, Resolve, Premiere…">Export .cube</button>
  </div>
</div>
<aside class="right">
  <section>
    <h2>Light</h2>
    <div id="sliders1"></div>
  </section>
  <section>
    <h2>Colour mixer</h2>
    <div class="ctl"><label>Band</label><select id="band"></select></div>
    <div id="sliders2"></div>
  </section>
  <section>
    <h2>Split toning</h2>
    <div id="sliders3"></div>
  </section>
  <section>
    <h2>Reference match</h2>
    <div class="drop" id="dropRef"><input type="file" accept="image/*" id="fileRef">Drop a reference photo to match its colours<img id="thumbRef" hidden></div>
    <div class="ctl"><label>Match strength <b id="v_match_strength">100%</b></label><input type="range" id="match_strength" min="0" max="1.5" step="0.05" value="1"></div>
  </section>
</aside>
</main>
<div class="toast" id="toast"></div>
<script>
const $ = (id) => document.getElementById(id);
const LIGHT = [["exposure","Exposure",-2,2,0.05," EV"],["contrast","Contrast",-1,1,0.02,""],["warmth","Warmth",-1,1,0.02,""],["tint","Tint",-1,1,0.02,""],["vibrance","Vibrance",-1,1,0.02,""],["saturation","Saturation",-1,1,0.02,""],["skin_protect","Skin protection",0,1,0.05,""]];
const BAND = [["hue","Hue",-40,40,1,"°"],["chroma","Saturation",0,2,0.02,"×"],["lightness","Luminance",-0.2,0.2,0.005,""]];
const SPLIT = [["shadow_hue","Shadow hue",0,360,1,"°"],["shadow_amount","Shadow amount",0,1,0.02,""],["highlight_hue","Highlight hue",0,360,1,"°"],["highlight_amount","Highlight amount",0,1,0.02,""],["balance","Balance",-1,1,0.02,""]];
const DEFAULT_SPLIT = {shadow_hue:220,shadow_amount:0,highlight_hue:60,highlight_amount:0,balance:0};
let S = fresh();
let session = null, seq = 0, timer = null, beforeSrc = "";
function fresh(){return {auto:false,auto_strength:1,look:null,look_strength:1,blend_look:null,blend_weight:0.5,match:false,match_strength:1,mix:{exposure:0,contrast:0,warmth:0,tint:0,vibrance:0,saturation:0,skin_protect:0,bands:{},split:{...DEFAULT_SPLIT}}};}
function slider(parent, key, label, min, max, step, unit, get, set){
  const d = document.createElement("div"); d.className = "ctl";
  d.innerHTML = '<label>'+label+' <b></b></label><input type="range" min="'+min+'" max="'+max+'" step="'+step+'">';
  const inp = d.querySelector("input"), out = d.querySelector("b");
  const show = () => { const v = +inp.value; out.textContent = (unit==="×"?v.toFixed(2):(Math.abs(v)<10&&step<1?(v>0&&min<0?"+":"")+v.toFixed(2):Math.round(v)))+unit; };
  inp.value = get(); show();
  inp.addEventListener("input", () => { set(+inp.value); show(); schedule(); });
  inp.addEventListener("dblclick", () => { inp.value = key.endsWith("chroma")?1:(key==="shadow_hue"?220:key==="highlight_hue"?60:0); set(+inp.value); show(); schedule(); });
  d.refresh = () => { inp.value = get(); show(); };
  parent.appendChild(d); return d;
}
const controls = [];
function buildControls(){
  LIGHT.forEach(([k,l,a,b,s,u]) => controls.push(slider($("sliders1"),k,l,a,b,s,u,()=>S.mix[k],v=>S.mix[k]=v)));
  BAND.forEach(([k,l,a,b,s,u]) => controls.push(slider($("sliders2"),"band_"+k,l,a,b,s,u,()=>{const bd=S.mix.bands[$("band").value];return bd?bd[k]:(k==="chroma"?1:0);},v=>{const n=$("band").value;S.mix.bands[n]=Object.assign({hue:0,chroma:1,lightness:0},S.mix.bands[n]||{},{[k]:v});})));
  SPLIT.forEach(([k,l,a,b,s,u]) => controls.push(slider($("sliders3"),k,l,a,b,s,u,()=>S.mix.split[k],v=>S.mix.split[k]=v)));
  $("band").addEventListener("change", () => controls.forEach(c=>c.refresh()));
  [["auto_strength",""],["look_strength",""],["blend_weight",""],["match_strength",""]].forEach(([k]) => {
    const el = $(k); el.addEventListener("input", () => { S[k] = +el.value; $("v_"+k).textContent = Math.round(100*S[k])+"%"; schedule(); });
  });
  $("blend_look").addEventListener("change", e => { S.blend_look = e.target.value || null; schedule(); });
}
async function api(path, body){
  const r = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})});
  if (!r.ok){ let m = r.statusText; try { m = (await r.json()).error; } catch(e){} throw new Error(m); }
  return r;
}
function toast(msg){ const t = $("toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(t._h); t._h = setTimeout(()=>t.style.display="none", 5000); }
function readFile(file){ return new Promise((res, rej) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.onerror = rej; fr.readAsDataURL(file); }); }
async function openPhoto(file){
  if (!file) return;
  $("meta").textContent = "analyzing " + file.name + "…";
  try {
    const r = await (await api("/api/upload", {image: await readFile(file), kind:"photo", name:file.name})).json();
    session = r.session; S = fresh(); beforeSrc = r.preview;
    $("imgBefore").src = r.preview; $("imgAfter").src = r.preview;
    $("thumbPhoto").src = r.preview; $("thumbPhoto").hidden = false;
    $("empty").style.display = "none"; $("viewer").style.display = "block"; $("toolbar").hidden = false;
    $("btnAuto").disabled = false; $("btnAutoOff").disabled = false; $("report").innerHTML = ""; $("thumbRef").hidden = true;
    controls.forEach(c => c.refresh());
    $("meta").textContent = file.name + " · " + r.width + "×" + r.height;
    showScene(r.analysis); loadSuggestions();
  } catch(e){ toast(e.message); $("meta").textContent = "drop a photo to begin"; }
}
function showScene(a){
  const pct = (x) => Math.round(100*x) + "%";
  const chips = [a.mood, "skin " + pct(a.skin), "key " + a.key.toFixed(2), "contrast " + a.contrast.toFixed(2), "~" + Math.round(a.cast_k) + "K", a.harmony];
  $("scene").innerHTML = chips.map(c => '<span class="chip">'+c+'</span>').join("");
  $("palette").innerHTML = a.palette.map(h => '<div style="background:'+h+'" title="'+h+'"></div>').join("");
}
async function loadSuggestions(){
  $("looks").innerHTML = '<span class="hint">ranking looks for this photo…</span>';
  try {
    const r = await (await api("/api/suggest", {session, auto: S.auto})).json();
    $("looks").innerHTML = "";
    r.recommendations.forEach((rec, i) => {
      const d = document.createElement("div"); d.className = "look" + (S.look===rec.look?" sel":""); d.dataset.look = rec.look;
      d.innerHTML = '<img src="'+rec.thumb+'"><span class="s'+(i===0?" top":"")+'">'+Math.round(rec.score)+'</span><div class="n">'+rec.look+'</div><div class="r" title="'+rec.reasons.join("\n")+'">'+(rec.reasons[0]||"")+'</div>';
      d.onclick = () => { S.look = S.look===rec.look ? null : rec.look; document.querySelectorAll(".look").forEach(x => x.classList.toggle("sel", x.dataset.look===S.look)); schedule(0); };
      $("looks").appendChild(d);
    });
  } catch(e){ toast(e.message); }
}
function schedule(delay){ if (!session) return; clearTimeout(timer); timer = setTimeout(render, delay===undefined?90:delay); }
async function render(){
  const my = ++seq; $("busy").classList.add("show");
  try {
    const r = await (await api("/api/render", {session, settings:S})).json();
    if (my === seq){ $("imgAfter").src = r.preview; $("busy").textContent = r.steps.join(" · ") + " · " + r.ms + " ms"; }
  } catch(e){ toast(e.message); }
  finally { if (my === seq) setTimeout(() => $("busy").classList.remove("show"), 900); }
}
async function auto(){
  try {
    const r = await (await api("/api/auto", {session})).json();
    S.auto = true; $("btnAuto").classList.add("on");
    $("report").innerHTML = r.report.map(x => "<li>"+x+"</li>").join("");
    schedule(0); loadSuggestions();
  } catch(e){ toast(e.message); }
}
async function download(fmt){
  try {
    const r = await api("/api/export", {session, settings:S, format:fmt});
    const blob = await r.blob(); const cd = r.headers.get("Content-Disposition") || "";
    const name = (cd.match(/filename="([^"]+)"/)||[])[1] || ("tonecraft." + fmt);
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  } catch(e){ toast(e.message); }
}
function setupDrop(zone, input, handler){
  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", () => handler(input.files[0]));
  ["dragenter","dragover"].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); e.stopPropagation(); zone.classList.add("hover"); }));
  ["dragleave","drop"].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); e.stopPropagation(); zone.classList.remove("hover"); }));
  zone.addEventListener("drop", e => handler(e.dataTransfer.files[0]));
}
async function openRef(file){
  if (!file || !session) { if (!session) toast("open a photo first"); return; }
  $("meta").textContent = "learning colours from " + file.name + "…";
  try {
    const r = await (await api("/api/upload", {image: await readFile(file), kind:"reference", session})).json();
    $("thumbRef").src = r.reference; $("thumbRef").hidden = false; S.match = true; schedule(0);
    $("meta").textContent = "matched to " + file.name;
  } catch(e){ toast(e.message); }
}
function setupWipe(){
  const v = $("viewer"), h = $("handle"), b = $("imgBefore"); let drag = false;
  const move = (x) => { const r = v.getBoundingClientRect(); const p = Math.max(0, Math.min(1, (x - r.left)/r.width)); h.style.left = (100*p)+"%"; b.style.clipPath = "inset(0 "+(100-100*p)+"% 0 0)"; };
  v.addEventListener("pointerdown", e => { drag = true; v.setPointerCapture(e.pointerId); move(e.clientX); });
  v.addEventListener("pointermove", e => drag && move(e.clientX));
  v.addEventListener("pointerup", () => drag = false);
  document.addEventListener("keydown", e => { if (e.code==="Space" && session && e.target.tagName!=="INPUT"){ e.preventDefault(); b.style.clipPath = "inset(0 0 0 0)"; } });
  document.addEventListener("keyup", e => { if (e.code==="Space" && session){ move(h.getBoundingClientRect().left + 1); } });
}
async function init(){
  const r = await (await fetch("/api/looks")).json();
  r.looks.forEach(l => { const o = document.createElement("option"); o.value = l.name; o.textContent = l.name; $("blend_look").appendChild(o); });
  r.bands.forEach(b => { const o = document.createElement("option"); o.value = b; o.textContent = b; $("band").appendChild(o); });
  buildControls(); setupWipe();
  setupDrop($("dropPhoto"), $("filePhoto"), openPhoto);
  setupDrop($("dropRef"), $("fileRef"), openRef);
  document.body.addEventListener("dragover", e => e.preventDefault());
  document.body.addEventListener("drop", e => { e.preventDefault(); if (e.dataTransfer.files[0]) openPhoto(e.dataTransfer.files[0]); });
  $("btnAuto").onclick = auto;
  $("btnAutoOff").onclick = () => { S.auto = false; $("btnAuto").classList.remove("on"); $("report").innerHTML = ""; schedule(0); };
  $("btnReset").onclick = () => { S = fresh(); controls.forEach(c => c.refresh()); ["auto_strength","look_strength","match_strength"].forEach(k => { $(k).value = 1; $("v_"+k).textContent = "100%"; }); $("btnAuto").classList.remove("on"); $("report").innerHTML = ""; document.querySelectorAll(".look").forEach(x => x.classList.remove("sel")); $("imgAfter").src = beforeSrc; };
  document.querySelectorAll("[data-fmt]").forEach(b => b.onclick = () => download(b.dataset.fmt));
}
init();
<\/script>
</body>
</html>
"""
