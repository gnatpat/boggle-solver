const test = require('node:test');
const assert = require('node:assert');
const { findPeaks, walkGrid, bestWindow } = require('../static/detect.js');

// A map with a round bump at each point
function makeMap(width, height, points) {
    const map = new Float32Array(width * height);
    for (let row = 0; row < height; row++) {
        for (let col = 0; col < width; col++) {
            map[row * width + col] = Math.max(0, ...points.map(({ x, y }) =>
                Math.exp(-((col + 0.5 - x) ** 2 + (row + 0.5 - y) ** 2) / 2)));
        }
    }
    return map;
}

function makeDice(cols, rows) {
    const dice = [];
    for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) dice.push({ x: col * 20 + row * 4, y: row * 14 - col * 2, size: 16 });
    }
    return dice;
}

test('finds the middle of each bump, to within half a pixel', () => {
    const points = [{ x: 5.5, y: 6.5 }, { x: 14.2, y: 6.9 }, { x: 9.8, y: 15.4 }];
    const peaks = findPeaks(makeMap(24, 22, points), 24, 22);
    assert.strictEqual(peaks.length, 3);
    for (const point of points) {
        assert.ok(peaks.some(peak => Math.hypot(peak.x - point.x, peak.y - point.y) < 0.5));
    }
});

test('ignores an empty map and faint bumps', () => {
    assert.deepStrictEqual(findPeaks(new Float32Array(100), 10, 10), []);
    assert.deepStrictEqual(findPeaks(makeMap(10, 10, [{ x: 5, y: 5 }]).map(v => v * 0.2), 10, 10), []);
});

test('counts a flat-topped bump once', () => {
    const map = new Float32Array(100);
    map[44] = map[45] = map[54] = map[55] = 0.9;
    assert.strictEqual(findPeaks(map, 10, 10).length, 1);
});

test('walks from one die to all of a slanted 4x4 board', () => {
    const dice = makeDice(4, 4);
    const cells = walkGrid(dice, dice[5], { x: 20, y: -2 }, { x: 4, y: 14 });
    assert.strictEqual(cells.length, 16);
    assert.strictEqual(bestWindow(cells, 4).length, 16);
    assert.strictEqual(bestWindow(cells, 5), null);
});
