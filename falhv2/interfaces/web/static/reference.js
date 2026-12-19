"use strict";
const $ = id => document.getElementById(id);
const canvas = $("canvas"), view = canvas.getContext("2d");
const photo = document.createElement("canvas"), overlay = document.createElement("canvas");
const ink = overlay.getContext("2d", {willReadFrequently: true});
const modes = document.querySelectorAll("[data-mode]");
const samples = [], historyMasks = [];
let library, image, mode = "auto", negative = false, busy = false;
let stroke, hasMask = false;
const existing = () => library?.rows.find(row => row.query === $("query").value);
const quoted = text => JSON.stringify(text);

function message(text, style = "") {
  $("status").textContent = text;
  $("status").className = style;
}
async function api(route, data = {}) {
  const response = await fetch("/api/" + route, {
    method: "POST", headers: {"Content-Type":"application/json","X-Reference-UI":"1"},
    body: JSON.stringify(data)
  });
  if (response.ok && route === "export") return response.blob();
  if (!response.headers.get("Content-Type")?.includes("application/json"))
    throw Error("服务不可用，请检查连接和端口转发");
  const result = await response.json();
  if (!response.ok) throw Error(result.error);
  return result;
}
async function run(label, operation) {
  if (busy || stroke) return;
  busy = true;
  message(label, "busy");
  update();
  try {
    message(await operation());
  } catch (error) {
    message(error.message, "error");
  } finally {
    busy = false;
    update();
  }
}

function update() {
  const query = $("query").value, ref = existing();
  const positive = samples.filter(s => !s.negative).length;
  document.querySelectorAll("button").forEach(b => b.disabled = busy);
  $("query").readOnly = busy || samples.length > 0;
  $("threshold").readOnly = busy;
  $("rows").querySelectorAll("button").forEach(b => b.disabled = busy || samples.length > 0);
  $("match").className = query.trim() !== query ? "warn" : "";
  $("match").textContent = (query.trim() !== query ? "含首尾空格 · " : "") + (ref ?
    "追加到 " + quoted(query) + " · 已有 " + ref.positive + " 正 / " + ref.negative + " 反" :
    query ? "新建 " + quoted(query) : "完全匹配，首尾空格也会保留");
  $("threshold").placeholder = ref?.threshold != null ? "保留原值 " + ref.threshold :
    "沿用全局 " + (library?.threshold ?? "");
  $("pos").setAttribute("aria-pressed", !negative);
  $("neg").setAttribute("aria-pressed", negative);
  $("counts").textContent = positive + " 正例 · " + (samples.length - positive) + " 反例";
  $("save").textContent = ref ? "追加到向量库" : "写入向量库";
  $("save").disabled = busy || !samples.length || (!ref && !positive);
  $("encode").disabled = busy || !library || !hasMask || !query.trim();
  $("undo").disabled = busy || !historyMasks.length;
  $("clear").disabled = $("export").disabled = busy || !hasMask;
  modes.forEach(b => {
    b.disabled = busy || !image;
    b.setAttribute("aria-pressed", mode === b.dataset.mode);
  });
  $("width").hidden = mode === "auto";
}

async function refresh() {
  library = await api("library");
  $("connection").textContent = "●  本机服务已连接";
  $("path").textContent = library.directory;
  $("total").textContent = library.rows.length + " 个" +
    (library.skipped ? " · 已跳过 " + library.skipped + " 个异常或不兼容文件" : "");
  $("rows").replaceChildren();
  if (!library.rows.length) $("rows").textContent = "暂无可用的参考向量";
  for (const ref of library.rows) {
    const button = document.createElement("button");
    button.textContent = quoted(ref.query);
    const info = document.createElement("small");
    info.textContent = ref.positive + " 正 / " + ref.negative + " 反";
    button.append(info);
    button.onclick = () => {
      $("query").value = ref.query;
      $("threshold").value = "";
      update();
      $("query").focus();
    };
    $("rows").append(button);
  }
  return "已读取向量库。选择已有名称可追加样本。";
}
$("query").oninput = () => { $("threshold").value = ""; update(); };
$("refresh").onclick = () => run("读取中…", refresh);
$("pos").onclick = () => { negative = false; update(); };
$("neg").onclick = () => { negative = true; update(); };
modes.forEach(button => button.onclick = () => {
  mode = button.dataset.mode;
  $("help").textContent = mode === "auto" ? "单击或拖框重新分割会替换当前选区，可撤销。" :
    "拖动滑块调整画笔直径，在图片上拖动修改青色选区。";
  update();
});

async function decode(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}
function render() {
  view.drawImage(photo, 0, 0);
  view.globalAlpha = 0.48;
  view.drawImage(overlay, 0, 0);
  view.globalAlpha = 1;
}
async function load(src) {
  const img = await decode(src);
  const scale = Math.min(1, 1440 / Math.max(img.width, img.height));
  for (const surface of [photo, overlay, canvas]) {
    surface.width = Math.max(1, Math.round(img.width * scale));
    surface.height = Math.max(1, Math.round(img.height * scale));
  }
  const ctx = photo.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  image = photo.toDataURL();
  historyMasks.length = 0;
  mode = "auto";
  hasMask = false;
  $("help").textContent = "单击目标或拖框自动分割。青色区域为待编码的物体。";
  $("empty").hidden = true;
  canvas.hidden = false;
  render();
  return "画面已载入 · " + canvas.width + " × " + canvas.height + " 像素";
}
function upload(file) {
  if (!file) return;
  run("正在读取照片…", async () => {
    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) throw Error("请上传 PNG、JPEG 或 WebP");
    const url = URL.createObjectURL(file);
    try { return await load(url); } finally { URL.revokeObjectURL(url); }
  });
}
$("uploadBtn").onclick = () => $("file").click();
$("file").onchange = e => { upload(e.target.files[0]); e.target.value = ""; };
$("stage").ondragover = e => e.preventDefault();
$("stage").ondrop = e => { e.preventDefault(); upload(e.dataTransfer.files[0]); };
$("camera").onclick = () => run("正在读取相机…", async () => load((await api("camera")).image));

function pixels() {
  const rgba = ink.getImageData(0, 0, canvas.width, canvas.height).data;
  const bits = new Uint8Array(rgba.length / 4);
  for (let i = 0; i < bits.length; i++) bits[i] = rgba[i * 4 + 3] >= 128 ? 255 : 0;
  return bits;
}
function remember() {
  if (historyMasks.length >= 12) historyMasks.shift();
  historyMasks.push(pixels());
}
function applyMask(bits) {
  const result = ink.createImageData(canvas.width, canvas.height);
  for (let i = 0; i < bits.length; i++) {
    result.data[4*i+1] = 242;
    result.data[4*i+2] = 204;
    result.data[4*i+3] = bits[i];
  }
  ink.putImageData(result, 0, 0);
  hasMask = bits.includes(255);
  render();
  update();
}
function maskPNG() {
  const output = document.createElement("canvas");
  output.width = canvas.width;
  output.height = canvas.height;
  const ctx = output.getContext("2d");
  ctx.drawImage(overlay, 0, 0);
  ctx.globalCompositeOperation = "source-in";
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, output.width, output.height);
  ctx.globalCompositeOperation = "destination-over";
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, output.width, output.height);
  return output.toDataURL();
}
$("undo").onclick = () => applyMask(historyMasks.pop());
$("clear").onclick = () => { remember(); applyMask(new Uint8Array(canvas.width * canvas.height)); };
function point(event) {
  const rect = canvas.getBoundingClientRect();
  const clamp = (v, n) => Math.max(0, Math.min(n - 1, Math.floor(v * n)));
  return [clamp((event.clientX - rect.left) / rect.width, canvas.width),
          clamp((event.clientY - rect.top) / rect.height, canvas.height)];
}
function move(event) {
  if (!stroke || event.pointerId !== stroke.id) return;
  const [x, y] = point(event);
  if (mode === "auto") {
    render();
    view.strokeStyle = "#00ffcc";
    view.lineWidth = 2;
    view.strokeRect(stroke.x, stroke.y, x - stroke.x, y - stroke.y);
  } else {
    ink.save();
    ink.globalCompositeOperation = mode === "erase" ? "destination-out" : "source-over";
    ink.lineWidth = Number($("width").value);
    ink.lineCap = "round";
    ink.strokeStyle = "#00f2cc";
    ink.beginPath();
    ink.moveTo(stroke.x, stroke.y);
    ink.lineTo(x + .01, y + .01);
    ink.stroke();
    ink.restore();
    stroke.x = x;
    stroke.y = y;
    render();
  }
}
canvas.onpointerdown = event => {
  if (busy || stroke || event.button !== 0) return;
  const [x,y] = point(event);
  stroke = {x,y,id:event.pointerId};
  canvas.setPointerCapture(event.pointerId);
  if (mode !== "auto") remember();
  move(event);
};
canvas.onpointermove = move;
canvas.onpointercancel = () => {
  if (stroke && mode !== "auto") applyMask(historyMasks.pop());
  stroke = null;
  render();
};
canvas.onpointerup = event => {
  if (!stroke || stroke.id !== event.pointerId) return;
  const {x,y} = stroke;
  stroke = null;
  if (mode !== "auto") return applyMask(pixels());
  const [u,v] = point(event);
  const coords = Math.abs(x-u) < 4 || Math.abs(y-v) < 4 ? [x,y] :
    [Math.min(x,u),Math.min(y,v),Math.max(x,u),Math.max(y,v)];
  render();
  run("SAM2 正在分割，首次加载需要一些时间…", async () => {
    const result = await api("select", {image, coords});
    const img = await decode(result.mask);
    remember();
    ink.drawImage(img, 0, 0);
    const rgba = ink.getImageData(0, 0, canvas.width, canvas.height).data;
    const bits = new Uint8Array(rgba.length / 4);
    for (let i=0; i<bits.length; i++) bits[i] = rgba[i*4];
    applyMask(bits);
    return "请检查青色区域，可补画、擦除或重新框选。";
  });
};

$("export").onclick = () => run("正在打包照片和掩码…", async () => {
  const zip = await api("export", {image, mask:maskPNG()});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(zip);
  link.download = "reference-" + Date.now() + ".zip";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  return "已导出当前照片和二值掩码，可用于离线注册。";
});

function thumbnail() {
  const out = document.createElement("canvas");
  out.width = out.height = 116;
  const ctx = out.getContext("2d");
  const bits = pixels(), w = canvas.width;
  let x0 = w, x1 = 0, y0 = canvas.height, y1 = 0;
  for (let i = 0; i < bits.length; i++) {
    if (!bits[i]) continue;
    const x = i % w, y = Math.floor(i / w);
    x0 = Math.min(x0,x); x1 = Math.max(x1,x);
    y0 = Math.min(y0,y); y1 = Math.max(y1,y);
  }
  const size = 1.25 * Math.max(x1-x0+1, y1-y0+1);
  ctx.drawImage(canvas, (x0+x1-size)/2, (y0+y1-size)/2, size, size, 0,0,116,116);
  return out.toDataURL();
}
function drawSamples() {
  $("samples").replaceChildren();
  if (!samples.length) $("samples").textContent = "生成的向量会先显示在这里";
  samples.forEach((s,i) => {
    const button = document.createElement("button"), img = new Image(), badge = document.createElement("span");
    button.title = "移除" + (s.negative ? "反例" : "正例") + " " + (i+1);
    if (s.negative) button.className = "negative";
    img.src = s.thumb;
    badge.textContent = (s.negative ? "反" : "正") + " ×";
    button.append(img,badge);
    button.onclick = () => run("移除中…", async () => {
      await api("discard", {token:s.token});
      samples.splice(i,1);
      drawSamples();
      return "已移除暂存样本。";
    });
    $("samples").append(button);
  });
}
$("encode").onclick = () => run("TextRegion 正在编码，首次加载需要一些时间…", async () => {
  const result = await api("encode", {image, mask:maskPNG()});
  if (samples.some(s => s.fingerprint === result.fingerprint)) {
    await api("discard", {token:result.token});
    throw Error("这张图的同一选区已暂存，请换一个视角。");
  }
  samples.push({...result, negative, thumb:thumbnail()});
  drawSamples();
  negative = false;
  if (!existing() && samples.every(s => s.negative)) return "已暂存反例。新名称还需要至少一个正例。";
  return "已暂存 " + result.dimension + " 维向量。可继续采集，点击缩略图可移除。暂存有效期为 2 小时。";
});
$("save").onclick = () => run("正在保存…", async () => {
  const input = $("threshold");
  if (!input.checkValidity()) throw Error("阈值应在 -1 至 1 之间，或留空");
  const query = $("query").value;
  const tokens = type => samples.filter(s => s.negative === type).map(s => s.token);
  const result = await api("save", {query, append:!!existing(), threshold:input.value === "" ? null : input.valueAsNumber,
    positive:tokens(false), negative:tokens(true)});
  samples.length = 0;
  drawSamples();
  input.value = "";
  historyMasks.length = 0;
  applyMask(new Uint8Array(canvas.width * canvas.height));
  const msg = "已为 " + quoted(query) + " 保存 " + result.saved + " 个向量。";
  try { await refresh(); } catch { return msg + " 请刷新列表核对。"; }
  return msg;
});
window.onbeforeunload = event => {
  if (samples.length) { event.preventDefault(); event.returnValue = ""; }
};
drawSamples();
run("正在读取向量库…", refresh);
