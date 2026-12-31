// Works out how the board is tilted, to draw the mini 3D one the same way.
//
// A pose is {leanX, leanY, spin} in degrees. (leanX, leanY) is the axis the board leans around, and its length is
// how far it leans. spin is clockwise. All zero means seen from directly above, the right way up.

const MAX_LEAN = 50; // any steeper and the letters are hard to read
const FOCAL_LENGTH = 1.05; // of a typical phone camera, compared to the short side of the picture

const toDegrees = radians => radians * 180 / Math.PI;
const toRadians = degrees => degrees * Math.PI / 180;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = a => a.map(v => v / Math.hypot(...a));

// Turn vector v by an angle in radians around an axis of length 1
function turnVector(v, axis, angle) {
    const side = cross(axis, v);
    const along = dot(axis, v) * (1 - Math.cos(angle));
    return v.map((value, i) => value * Math.cos(angle) + side[i] * Math.sin(angle) + axis[i] * along);
}

// The axis and angle that turn one direction into another
function turnBetween(from, to) {
    const axis = cross(from, to);
    const length = Math.hypot(...axis);
    if (length < 1e-9) return { axis: [1, 0, 0], angle: 0 };
    return { axis: axis.map(v => v / length), angle: Math.atan2(length, dot(from, to)) };
}

// transform and n are from findBoard, for a picture of this size
function getPose(transform, n, width, height) {
    const [a, b, c, d, e, f, g, h, w] = transform;
    const focal = Math.min(width, height) * FOCAL_LENGTH;
    // Undo the camera, to get directions in space. As in CSS, x is right, y is down and z is towards us.
    const inSpace = (x, y, z) => [(x - z * width / 2) / focal, (y - z * height / 2) / focal, -z];
    let right = inSpace(a, d, g);
    let down = inSpace(b, e, h);
    let middle = right.map((v, i) => v * n / 2 + down[i] * n / 2 + inSpace(c, f, w)[i]);
    if (middle[2] > 0) [right, down, middle] = [right, down, middle].map(v => v.map(value => -value));

    // Turn to face the board, so that it doesn't seem to lean just because it's at the side of the picture
    const face = turnBetween(normalize(middle), [0, 0, -1]);
    right = normalize(turnVector(right, face.axis, face.angle));
    const up = normalize(cross(right, turnVector(down, face.axis, face.angle)));

    // The lean is what tips the board's up away from us. Undo it, and what's left is the spin.
    const lean = turnBetween([0, 0, 1], up);
    const flat = turnVector(right, lean.axis, -lean.angle);
    const degrees = Math.min(toDegrees(lean.angle), MAX_LEAN);
    return { leanX: lean.axis[0] * degrees, leanY: lean.axis[1] * degrees, spin: toDegrees(Math.atan2(flat[1], flat[0])) };
}

// The same angle, between -180 and 180
function shortestTurn(degrees) {
    return degrees - 360 * Math.round(degrees / 360);
}

// Move a share (0 to 1) of the way from one pose to another
function movePose(from, to, share) {
    return {
        leanX: from.leanX + (to.leanX - from.leanX) * share,
        leanY: from.leanY + (to.leanY - from.leanY) * share,
        spin: shortestTurn(from.spin + shortestTurn(to.spin - from.spin) * share),
    };
}

// The CSS transform for a flat layer of a board size px wide, height px above (or below) its middle
function poseTransform({ leanX, leanY, spin }, size, height) {
    const lean = Math.hypot(leanX, leanY);
    const axis = lean ? `${leanX / lean}, ${leanY / lean}` : '1, 0';
    return `perspective(${size * 4}px) rotate3d(${axis}, 0, ${lean}deg) rotateZ(${spin}deg) translateZ(${height}px)`;
}

// For the tests, which run in Node
if (typeof module !== 'undefined') {
    module.exports = { getPose, movePose, poseTransform, MAX_LEAN, FOCAL_LENGTH };
}
