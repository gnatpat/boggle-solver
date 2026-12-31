const test = require('node:test');
const assert = require('node:assert');
const { getPose, movePose, MAX_LEAN, FOCAL_LENGTH } = require('../static/board3d.js');

const WIDTH = 480, HEIGHT = 640;
const radians = degrees => degrees * Math.PI / 180;

// What findBoard would return for a board in the middle of the picture, with its far edge tipped away by lean
function makeTransform(n, lean, spin, away = 12) {
    const [cos, sin] = [Math.cos(radians(spin)), Math.sin(radians(spin))];
    const focal = WIDTH * FOCAL_LENGTH;
    const middle = (x, y) => -(x + y) * n / 2;
    const across = [cos, -sin, middle(cos, -sin)];
    const near = [sin, cos, middle(sin, cos)];
    const depth = near.map((v, i) => -v * Math.sin(radians(lean)) + (i === 2 ? away : 0));
    return [
        ...across.map((v, i) => v * focal + depth[i] * WIDTH / 2),
        ...near.map((v, i) => v * Math.cos(radians(lean)) * focal + depth[i] * HEIGHT / 2),
        ...depth,
    ];
}

function assertPose(pose, leanX, leanY, spin) {
    for (const [name, value] of Object.entries({ leanX, leanY, spin })) {
        assert.ok(Math.abs(pose[name] - value) < 0.01, `${name} is ${pose[name]}, not ${value}`);
    }
}

test('works out how a board leans and spins', () => {
    for (const n of [4, 5]) {
        for (const lean of [0, 20, 45]) {
            for (const spin of [-44, 0, 30]) {
                assertPose(getPose(makeTransform(n, lean, spin), n, WIDTH, HEIGHT), lean, 0, spin);
            }
        }
    }
});

test('gives the same answer however the transform is scaled', () => {
    const transform = makeTransform(4, 30, 10);
    for (const scale of [0.01, -1, -5]) {
        assertPose(getPose(transform.map(v => v * scale), 4, WIDTH, HEIGHT), 30, 0, 10);
    }
});

test('never leans too far to read', () => {
    assertPose(getPose(makeTransform(4, 72, 15), 4, WIDTH, HEIGHT), MAX_LEAN, 0, 15);
});

test('spins the short way round', () => {
    const flat = { leanX: 0, leanY: 0 };
    assertPose(movePose({ ...flat, spin: 170 }, { ...flat, spin: -170 }, 0.25), 0, 0, 175);
    assertPose(movePose({ leanX: 10, leanY: -20, spin: 0 }, { leanX: 30, leanY: 20, spin: -40 }, 0.5), 20, 0, -20);
});
