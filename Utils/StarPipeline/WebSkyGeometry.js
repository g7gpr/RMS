// Perspective camera looking outward from the centre of the celestial sphere.
const SkyGeometry = (() => {
  const radians = Math.PI / 180;
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const scale = (a, s) => a.map(v => v * s);
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const normalize = a => scale(a, 1 / Math.hypot(...a));
  function vector(ra, dec) {
    ra *= radians; dec *= radians;
    return [Math.cos(dec)*Math.cos(ra), Math.cos(dec)*Math.sin(ra), Math.sin(dec)];
  }
  function coordinates(v) {
    const ra = ((Math.atan2(v[1], v[0]) / radians) + 360) % 360;
    const dec = Math.atan2(v[2], Math.hypot(v[0], v[1])) / radians;
    return [ra, dec];
  }
  function camera() {
    return {forward: [-1, 0, 0], right: [0, -1, 0], up: [0, 0, 1], fov: 90};
  }
  function center(cam, ra, dec, fov) {
    const alpha = ra * radians, delta = dec * radians;
    cam.forward = vector(ra, dec);
    cam.right = [-Math.sin(alpha), Math.cos(alpha), 0];
    cam.up = [-Math.sin(delta) * Math.cos(alpha), -Math.sin(delta) * Math.sin(alpha), Math.cos(delta)];
    cam.fov = fov;
  }
  function focal(cam, width, height) {
    return Math.hypot(width, height) / (2 * Math.tan(cam.fov * radians / 2));
  }
  function project(v, cam, width, height) {
    const z = dot(v, cam.forward);
    if (z <= 1e-8) return null;
    const f = focal(cam, width, height);
    return [width/2 + f*dot(v, cam.right)/z, height/2 - f*dot(v, cam.up)/z];
  }
  function ray(x, y, cam, width, height) {
    const f = focal(cam, width, height);
    return normalize(add(add(cam.forward, scale(cam.right, (x-width/2)/f)),
                         scale(cam.up, (height/2-y)/f)));
  }
  function rotateCamera(cam, from, to) {
    const axis = cross(from, to), s = Math.hypot(...axis), c = Math.max(-1, Math.min(1, dot(from, to)));
    if (s < 1e-12) return;
    const unit = scale(axis, 1/s);
    const rotate = v => add(add(scale(v, c), scale(cross(unit, v), s)), scale(unit, dot(unit, v)*(1-c)));
    cam.forward = normalize(rotate(cam.forward));
    cam.right = normalize(rotate(cam.right));
    cam.up = normalize(cross(cam.forward, cam.right));
  }
  function pan(cam, oldX, oldY, newX, newY, width, height) {
    rotateCamera(cam, ray(newX, newY, cam, width, height), ray(oldX, oldY, cam, width, height));
  }
  function zoom(cam, factor, x, y, width, height) {
    const before = ray(x, y, cam, width, height);
    const half = Math.tan(cam.fov * radians / 2);
    cam.fov = Math.max(0.1, Math.min(90, 2 * Math.atan(half * factor) / radians));
    rotateCamera(cam, ray(x, y, cam, width, height), before);
  }
  function arc(a, b, maxStepDegrees = 2) {
    const angle = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
    const count = Math.max(1, Math.ceil(angle / (maxStepDegrees * radians)));
    const sin = Math.sin(angle), points = [];
    for (let i = 0; i <= count; i++) {
      const t = i / count;
      points.push(sin < 1e-10 ? normalize(add(scale(a, 1-t), scale(b, t))) :
        add(scale(a, Math.sin((1-t)*angle)/sin), scale(b, Math.sin(t*angle)/sin)));
    }
    return points;
  }
  function shortenSegment(a, b, startTrim, endTrim = startTrim) {
    const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy);
    if (length <= startTrim + endTrim) return null;
    return [[a[0] + dx * startTrim / length, a[1] + dy * startTrim / length],
            [b[0] - dx * endTrim / length, b[1] - dy * endTrim / length]];
  }
  return {vector, coordinates, camera, center, project, ray, pan, zoom, arc, dot, shortenSegment};
})();
