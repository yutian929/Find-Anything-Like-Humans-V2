// Run with node --test tests/test_dashboard_camera.mjs. No DOM or robot required.
import assert from 'node:assert/strict';
import test from 'node:test';
import {MapCamera, sceneBounds} from '../falhv2/interfaces/web/static/camera.mjs';

const pose = {x: -57, y: 17, yaw_rad: 0};
const grid = {origin: [-60, -30], width: 3200, height: 1800, resolution: 0.05};
const bounds = sceneBounds({grid, pose});
const viewport = [1200, 700];

function near(actual, expected) {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-8,
    'expected ' + expected + ', got ' + actual));
}

test('first pose starts a local view independent of grid size and later data', () => {
  const c = new MapCamera();
  c.update(null, bounds, ...viewport);
  assert.equal(c.mode, 'waiting');
  c.update(pose, bounds, ...viewport);
  const view = c.projection(...viewport);
  near(view.project([pose.x, pose.y]), [600, 350, 0]);
  assert.equal(view.scale, 700 / 8);
  c.update({x: 500, y: 100}, bounds, ...viewport);
  near([c.x, c.y, c.span], [-57, 17, 8]);
});

test('a manual pan before localization wins over a late pose', () => {
  const c = new MapCamera();
  c.update(null, bounds, ...viewport);
  c.move([90, 10], [123, 456], 1, ...viewport);
  const previous = [c.x, c.y, c.span];
  c.update(pose, bounds, ...viewport);
  near([c.x, c.y, c.span], previous);
  c.locate(pose);
  near([c.x, c.y, c.span], [pose.x, pose.y, 8]);
});

test('pan and pinch keep a ground point under the pointer at any tilt', () => {
  for (const dy of [1000, 30, -1000]) {
    const c = new MapCamera();
    c.locate(pose);
    c.rotate(390, dy);
    const start = [425, 53], end = [460, 186];
    const ground = c.projection(...viewport).ground(...start);
    c.move(start, end, 1.75, ...viewport);
    near(c.projection(...viewport).project(ground).slice(0, 2), end);
    c.move(end, end, 5000, ...viewport);
    near(c.projection(...viewport).ground(...end), ground);
    c.move(end, end, 0.00001, ...viewport);
    near(c.projection(...viewport).ground(...end), ground);
  }
});

test('new orbit pivot stays centered through rotation, tilt and resize', () => {
  const c = new MapCamera();
  c.locate(pose);
  const click = [200, 160];
  const pivot = c.projection(...viewport).ground(...click);
  c.move(click, [600, 350], 1, ...viewport);
  c.rotate(500, 35);
  const tilt = c.elevation;
  c.toggleOverhead();
  near(c.projection(400, 800).project(pivot), [200, 400, 0]);
  c.toggleOverhead();
  assert.equal(c.elevation, tilt);
  near(c.projection(...viewport).project(pivot), [600, 350, 0]);
});

test('follow keeps zoom and heading, and releases on manual translation', () => {
  const c = new MapCamera();
  c.locate(pose, true);
  c.rotate(15, 5);
  c.move([600, 350], [600, 350], 2, ...viewport);
  const heading = c.azimuth;
  c.update({x: 5, y: 7}, bounds, ...viewport);
  c.update(null, bounds, ...viewport);
  near([c.x, c.y, c.span, c.azimuth], [5, 7, 4, heading]);
  c.move([0, 0], [10, 20], 1, ...viewport);
  const center = [c.x, c.y];
  c.update(pose, bounds, ...viewport);
  near([c.x, c.y], center);
});

test('overview includes grid, objects, anchors and cloud even in portrait mode', () => {
  const scene = {grid, objects: {boxes: [{corners_map: [[-80, -16, 1]]}]},
    anchors: [{position: [25, 90]}]};
  const all = sceneBounds(scene, {points: [[130, 11, 2]]});
  assert.deepEqual(all, {x: 25, y: 30, width: 210, height: 120});
  const c = new MapCamera();
  c.fit(all, ...viewport);
  c.update(pose, all, 360, 740);
  const view = c.projection(360, 740);
  for (const p of [[-80, -30], [130, 90]]) {
    const [x, y] = view.project(p);
    assert.ok(x > 0 && x < 360 && y > 0 && y < 740);
  }
  assert.equal(sceneBounds({}, null), null);
});
