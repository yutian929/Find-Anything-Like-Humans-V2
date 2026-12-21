// Orthographic view of the map plane. Span is in metres across the shorter
// viewport dimension, independent of the occupancy grid and display density.
const LOCAL_SPAN = 8;
const INITIAL_TILT = Math.PI / 3;
const OVERHEAD = Math.PI / 2;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function validPose(pose) {
  return !!pose && Number.isFinite(pose.x) && Number.isFinite(pose.y);
}

export function sceneBounds(world, cloud) {
  let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
  function include([x, y]) {
    left = Math.min(left, x);
    right = Math.max(right, x);
    bottom = Math.min(bottom, y);
    top = Math.max(top, y);
  }
  const grid = world?.grid;
  if (grid) {
    const [x, y] = grid.origin;
    include([x, y]);
    include([x + grid.width * grid.resolution, y + grid.height * grid.resolution]);
  }
  for (const box of world?.objects?.boxes || []) box.corners_map.forEach(include);
  for (const anchor of world?.anchors || []) include(anchor.position);
  for (const point of cloud?.points || []) include(point);
  if (validPose(world?.pose)) include([world.pose.x, world.pose.y]);
  if (!Number.isFinite(left)) return null;
  return {x: (left + right) / 2, y: (bottom + top) / 2, width: right - left, height: top - bottom};
}

export class MapCamera {
  x = 0;
  y = 0;
  span = LOCAL_SPAN;
  azimuth = 0;
  elevation = INITIAL_TILT;
  lastTilt = INITIAL_TILT;
  mode = 'waiting';

  get overhead() { return this.elevation === OVERHEAD; }

  // Until the first valid pose we can show whatever geometry has arrived.
  // An explicit user gesture always takes precedence over a delayed pose.
  update(pose, bounds, width, height) {
    if (this.mode === 'waiting' && validPose(pose)) {
      this.locate(pose);
    } else if (this.mode === 'follow' && validPose(pose)) {
      this.x = pose.x;
      this.y = pose.y;
    } else if (bounds && (this.mode === 'waiting' || this.mode === 'full')) {
      this.fit(bounds, width, height, this.mode);
    }
  }

  locate(pose, follow = false) {
    if (!validPose(pose)) return;
    this.x = pose.x;
    this.y = pose.y;
    this.span = LOCAL_SPAN;
    this.azimuth = 0;
    this.elevation = this.lastTilt = INITIAL_TILT;
    this.mode = follow ? 'follow' : 'free';
  }

  fit(bounds, width, height, mode = 'full') {
    if (!bounds || width <= 0 || height <= 0) return;
    this.x = bounds.x;
    this.y = bounds.y;
    this.azimuth = 0;
    this.elevation = OVERHEAD;
    const metresPerPixel = Math.max(bounds.width / width, bounds.height / height);
    this.span = Math.max(1, Math.min(width, height) * metresPerPixel * 1.12);
    this.mode = mode;
  }

  // Return a snapshot so the trigonometry is computed only once per draw.
  projection(width, height) {
    const {x, y, azimuth, elevation, span} = this;
    const scale = Math.min(width, height) / span;
    const ca = Math.cos(azimuth), sa = Math.sin(azimuth);
    const se = Math.sin(elevation), ce = Math.cos(elevation);
    return {
      scale,
      project([px, py, z = 0]) {
        const right = ca * (px - x) - sa * (py - y);
        const ahead = sa * (px - x) + ca * (py - y);
        return [width / 2 + scale * right, height / 2 - scale * (se * ahead + ce * z),
                se * z - ce * ahead];
      },
      ground(sx, sy) {
        const right = (sx - width / 2) / scale;
        const ahead = (height / 2 - sy) / (scale * se);
        return [x + ca * right + sa * ahead, y - sa * right + ca * ahead];
      },
    };
  }

  // The same ground point must stay under the moving finger or wheel cursor.
  // Using the old and new midpoints also handles simultaneous pinch and pan.
  move(from, to, factor, width, height) {
    const [x, y] = this.projection(width, height).ground(...from);
    this.span = clamp(this.span / factor, 0.35, Math.max(1000, this.span));
    const [nextX, nextY] = this.projection(width, height).ground(...to);
    this.x += x - nextX;
    this.y += y - nextY;
    if (this.mode !== 'follow' || x !== nextX || y !== nextY) this.mode = 'free';
  }

  rotate(dx, dy) {
    this.azimuth -= dx * 0.007;
    this.elevation = clamp(this.elevation - dy * 0.007, 0.14, OVERHEAD);
    if (!this.overhead) this.lastTilt = this.elevation;
    if (this.mode !== 'follow') this.mode = 'free';
  }

  toggleOverhead() {
    this.elevation = this.overhead ? this.lastTilt : OVERHEAD;
    if (this.mode !== 'follow') this.mode = 'free';
  }
}
