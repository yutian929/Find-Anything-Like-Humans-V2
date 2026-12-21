import {MapCamera, sceneBounds, validPose} from './camera.mjs';

const byId = id => document.getElementById(id);
const canvas = byId('scene');
const ctx = canvas.getContext('2d', {alpha: false});
const camera = new MapCamera();
let world = {}, cloud = null;
let framePending = false, gridImage = null, gridKey = null;
let rotateTool = false;

function requestDraw() {
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(() => {
    framePending = false;
    drawScene();
  });
}

function updateView() {
  const {clientWidth: width, clientHeight: height} = canvas;
  const autoFit = camera.mode === 'waiting' || camera.mode === 'full';
  const bounds = autoFit ? sceneBounds(world, cloud) : null;
  if (width && height) camera.update(world.pose, bounds, width, height);
  const online = validPose(world.pose);
  byId('locate').disabled = !online;
  byId('follow').disabled = !online && camera.mode !== 'follow';
  for (const id of ['fit', 'overhead', 'zoom-in', 'zoom-out']) byId(id).disabled = !hasScene();
  byId('position').dataset.online = String(online);
  byId('position').textContent = online
    ? '机器人　X ' + world.pose.x.toFixed(2) + ' m　Y ' + world.pose.y.toFixed(2) + ' m'
    : '等待机器人定位';
  requestDraw();
}

function hasScene() {
  return !!(world.grid || validPose(world.pose) || world.objects?.boxes?.length ||
            world.anchors?.length || cloud?.points?.length);
}

function raster(grid) {
  const key = grid.content_sha256 ?? grid.revision;
  if (gridImage && key != null && gridKey === key) return gridImage;
  const image = document.createElement('canvas');
  image.width = grid.width;
  image.height = grid.height;
  const layer = image.getContext('2d');
  const pixels = layer.createImageData(grid.width, grid.height);
  const colors = {'.': [231, 236, 239], '#': [17, 27, 36], '?': [63, 74, 85]};
  let i = 0;
  for (const row of grid.rows) {
    for (const cell of row) {
      const rgb = colors[cell] || colors['?'];
      pixels.data[i++] = rgb[0];
      pixels.data[i++] = rgb[1];
      pixels.data[i++] = rgb[2];
      pixels.data[i++] = 255;
    }
  }
  layer.putImageData(pixels, 0, 0);
  gridImage = image;
  gridKey = key;
  return image;
}

function drawFloor(grid, project) {
  const [x, y] = grid.origin;
  const {width, height, resolution} = grid;
  // The first raster row is the +Y edge. Canvas clips the transformed image
  // to the viewport, while the complete raster remains available for panning.
  const top = y + height * resolution;
  const [u, v] = project([x, top]);
  const [rx, ry] = project([x + width * resolution, top]);
  const [bx, by] = project([x, y]);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.transform((rx-u)/width, (ry-v)/width, (bx-u)/height, (by-v)/height, u, v);
  ctx.drawImage(raster(grid), 0, 0);
  ctx.restore();
}

function drawCloud(project, width, height, scale) {
  const size = Math.max(2, Math.min(4, scale * 0.032));
  const visible = [];
  for (const p of cloud?.points || []) {
    const [x, y, depth] = project(p);
    if (x >= -2 && y >= -2 && x < width && y < height) visible.push({x, y, depth, p});
  }
  visible.sort((a, b) => a.depth - b.depth);
  for (const {x, y, p} of visible) {
    ctx.fillStyle = 'rgb(' + p[3] + ',' + p[4] + ',' + p[5] + ')';
    ctx.fillRect(x - size/2, y - size/2, size, size);
  }
}

// Order the two horizontal rings once per map update, not on every mouse move.
function boxRings({corners_map: corners}) {
  if (corners.length !== 8) return null;
  const zs = corners.map(p => p[2]);
  const rings = [Math.min(...zs), Math.max(...zs)].map(z =>
    corners.filter(p => Math.abs(p[2] - z) < 0.01));
  if (rings.some(r => r.length !== 4)) return null;
  const cx = corners.reduce((s, p) => s + p[0], 0) / 8;
  const cy = corners.reduce((s, p) => s + p[1], 0) / 8;
  const angle = p => Math.atan2(p[1] - cy, p[0] - cx);
  for (const ring of rings) ring.sort((a, b) => angle(a) - angle(b));
  return rings;
}

function drawBoxes(project) {
  ctx.strokeStyle = 'rgba(0, 153, 87, 0.78)';
  ctx.lineWidth = 1.15;
  ctx.beginPath();
  for (const rings of world.rings || []) {
    const [lower, upper] = rings.map(r => r.map(project));
    for (const ring of [lower, upper]) {
      ctx.moveTo(ring[0][0], ring[0][1]);
      for (const [x, y] of ring.slice(1)) ctx.lineTo(x, y);
      ctx.closePath();
    }
    for (let i = 0; i < 4; i++) {
      ctx.moveTo(lower[i][0], lower[i][1]);
      ctx.lineTo(upper[i][0], upper[i][1]);
    }
  }
  ctx.stroke();
}

function drawAnchor(anchor, project) {
  const [x, y] = anchor.position, yaw = anchor.yaw_rad;
  const [u, v] = project([x, y, 0.03]);
  const [ex, ey] = project([x + Math.cos(yaw) * 0.32, y + Math.sin(yaw) * 0.32, 0.03]);
  const color = {fresh: '#248c36', unvisited: '#b87800', stale: '#c43b32'}[anchor.status] || '#555';
  const angle = Math.atan2(ey - v, ex - u);
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(u, v);
  ctx.lineTo(ex, ey);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - 7 * Math.cos(angle-0.45), ey - 7 * Math.sin(angle-0.45));
  ctx.lineTo(ex - 7 * Math.cos(angle+0.45), ey - 7 * Math.sin(angle+0.45));
  ctx.fill();
  ctx.beginPath();
  ctx.arc(u, v, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#23303b';
  ctx.fill();
  ctx.stroke();
}

function drawRobot(pose, project) {
  const {x, y, yaw_rad: yaw} = pose;
  const [u, v] = project([x, y]);
  ctx.save();
  ctx.translate(u, v);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  ctx.fillStyle = '#1269da';
  if (Number.isFinite(yaw)) {
    const [ex, ey] = project([x + Math.cos(yaw) * 0.55, y + Math.sin(yaw) * 0.55]);
    const length = Math.max(26, Math.min(42, Math.hypot(ex - u, ey - v)));
    ctx.rotate(Math.atan2(ey - v, ex - u));
    ctx.beginPath();
    ctx.moveTo(length, 0);
    ctx.lineTo(length - 15, 9);
    ctx.lineTo(length - 15, 3);
    ctx.lineTo(0, 3);
    ctx.lineTo(0, -3);
    ctx.lineTo(length - 15, -3);
    ctx.lineTo(length - 15, -9);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(0, 0, 9, 0, 2 * Math.PI);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function showScale(pixelsPerMetre) {
  const max = 110 / pixelsPerMetre;
  const unit = 10 ** Math.floor(Math.log10(max));
  const metres = [5, 2, 1].find(n => n * unit <= max) * unit;
  const bar = byId('scale');
  const label = metres < 1 ? Math.round(metres * 100) + ' cm' : metres + ' m';
  if (bar.firstElementChild.textContent !== label) bar.firstElementChild.textContent = label;
  bar.lastElementChild.style.width = (metres * pixelsPerMetre) + 'px';
}

function drawScene() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(width * dpr), h = Math.round(height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#242e38';
  ctx.fillRect(0, 0, width, height);
  byId('follow').setAttribute('aria-pressed', camera.mode === 'follow');
  byId('overhead').setAttribute('aria-pressed', camera.overhead);
  byId('scale').hidden = !hasScene();
  if (!hasScene()) {
    ctx.fillStyle = '#e2e8ef';
    ctx.font = '14px system-ui';
    ctx.textAlign = 'center';
    ctx.fillText('等待地图数据', width / 2, height / 2);
    return;
  }

  const {project, scale} = camera.projection(width, height);
  if (world.grid && byId('grid').checked) drawFloor(world.grid, project);
  if (byId('cloud').checked) drawCloud(project, width, height, scale);
  if (byId('boxes').checked) drawBoxes(project);
  if (byId('anchors').checked) {
    for (const a of world.anchors || []) drawAnchor(a, project);
  }
  if (validPose(world.pose)) drawRobot(world.pose, project);
  showScale(scale);
}

// All gestures below change only the view. Positions are CSS pixels relative to
// the canvas, including on high-DPI displays and after a toolbar resize.
const pointers = new Map();
const center = () => [canvas.clientWidth / 2, canvas.clientHeight / 2];

function localPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function move(from, to, factor = 1) {
  camera.move(from, to, factor, canvas.clientWidth, canvas.clientHeight);
  requestDraw();
}

function pair() {
  const [a, b] = pointers.values();
  return {
    midpoint: [(a.x + b.x) / 2, (a.y + b.y) / 2],
    distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
  };
}

canvas.addEventListener('pointerdown', event => {
  if (event.button > 2 || pointers.size >= 2 || !hasScene()) return;
  event.preventDefault();
  canvas.focus({preventScroll: true});
  canvas.setPointerCapture(event.pointerId);
  const [x, y] = localPoint(event);
  const rotate = event.button === 2 || event.shiftKey || (rotateTool && event.button === 0);
  pointers.set(event.pointerId, {x, y, rotate});
});

canvas.addEventListener('pointermove', event => {
  const previous = pointers.get(event.pointerId);
  if (!previous) return;
  const [x, y] = localPoint(event);
  if (previous.x === x && previous.y === y) return;
  const before = pointers.size === 2 ? pair() : null;
  pointers.set(event.pointerId, {x, y, rotate: previous.rotate});
  if (before) {
    const after = pair();
    move(before.midpoint, after.midpoint, after.distance / before.distance);
  } else if (previous.rotate) {
    camera.rotate(x - previous.x, y - previous.y);
    requestDraw();
  } else {
    move([previous.x, previous.y], [x, y]);
  }
});

for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(type, event => pointers.delete(event.pointerId));
}
window.addEventListener('blur', () => pointers.clear());
canvas.addEventListener('contextmenu', event => event.preventDefault());
canvas.addEventListener('dblclick', event => {
  if (hasScene()) move(localPoint(event), center());
});
canvas.addEventListener('wheel', event => {
  event.preventDefault();
  if (!hasScene()) return;
  const unit = [1, 16, canvas.clientHeight][event.deltaMode] || 1;
  const delta = Math.max(-400, Math.min(400, event.deltaY * unit));
  const point = localPoint(event);
  move(point, point, Math.exp(-delta * (event.ctrlKey ? 0.01 : 0.002)));
}, {passive: false});

byId('layers').addEventListener('change', requestDraw);
byId('locate').onclick = () => {
  camera.locate(world.pose);
  updateView();
};
byId('follow').onclick = () => {
  if (camera.mode === 'follow') camera.mode = 'free';
  else camera.locate(world.pose, true);
  updateView();
};
byId('fit').onclick = () => {
  camera.mode = 'full';
  updateView();
};
byId('overhead').onclick = () => {
  camera.toggleOverhead();
  requestDraw();
};
byId('zoom-in').onclick = () => move(center(), center(), 1.4);
byId('zoom-out').onclick = () => move(center(), center(), 1 / 1.4);

function showTool() {
  byId('rotate').setAttribute('aria-pressed', rotateTool);
  canvas.dataset.tool = rotateTool ? 'rotate' : 'pan';
  const touch = matchMedia('(pointer: coarse)').matches;
  byId('drag-guide').textContent = (touch ? '单指' : '左键') + (rotateTool ? '旋转' : '平移');
  byId('zoom-guide').textContent = touch ? '双指缩放' : '滚轮缩放';
}
byId('rotate').onclick = () => {
  rotateTool = !rotateTool;
  showTool();
};
showTool();
matchMedia('(pointer: coarse)').addEventListener('change', showTool);

window.addEventListener('keydown', event => {
  if (event.metaKey || event.altKey || event.ctrlKey || !hasScene()) return;
  const key = event.key.toLowerCase();
  const actions = {r: 'locate', f: 'fit', t: 'overhead', '+': 'zoom-in', '=': 'zoom-in', '-': 'zoom-out'};
  const steps = {arrowleft: [60, 0], arrowright: [-60, 0], arrowup: [0, 60], arrowdown: [0, -60]};
  if (actions[key]) byId(actions[key]).click();
  else if (steps[key]) move([0, 0], steps[key]);
  else return;
  event.preventDefault();
});

const busy = new Set();
let requestId = 0, poseId = 0;
async function read(path) {
  const response = await fetch('/api/' + path, {cache: 'no-store'});
  if (!response.ok) throw Error('HTTP ' + response.status);
  return response.json();
}

async function refresh(path) {
  if (document.hidden || busy.has(path)) return;
  busy.add(path);
  const id = ++requestId;
  try {
    const data = await read(path);
    // A large world response can finish after a newer pose update.
    if (path === 'cloud') cloud = data;
    if (path === 'world') {
      const rings = (data.objects?.boxes || []).map(boxRings).filter(Boolean);
      world = {...data, rings, pose: world.pose};
    }
    if (path !== 'cloud' && id > poseId) {
      poseId = id;
      world.pose = path === 'world' ? data.pose : data;
    }
    updateView();
  } catch (error) {
    if (path === 'pose' && id > poseId) {
      poseId = id;
      world.pose = null;
      updateView();
    } else {
      console.error('地图数据读取失败', path, error);
    }
  } finally {
    busy.delete(path);
  }
}

async function start() {
  let intervals = {map_refresh_s: 10, cloud_refresh_s: 30, pose_refresh_s: 2};
  try {
    intervals = (await read('config')).refresh_intervals_s;
  } catch (error) {
    console.error('可视化配置读取失败，使用默认刷新间隔', error);
  }
  refresh('world');
  refresh('cloud');
  setInterval(() => refresh('pose'), intervals.pose_refresh_s * 1000);
  setInterval(() => refresh('world'), intervals.map_refresh_s * 1000);
  setInterval(() => refresh('cloud'), intervals.cloud_refresh_s * 1000);
}

new ResizeObserver(updateView).observe(canvas);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    refresh('world');
    refresh('cloud');
    refresh('pose');
  }
});
start();
