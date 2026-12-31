const test = require('node:test');
const assert = require('node:assert');
const { findPeaks, walkGrid, bestWindow, findGrid, isPartOfBigger, findCloseUp, gridToImage } = require('../static/detect.js');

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
        for (let col = 0; col < cols; col++) dice.push({ x: col * 20 + row * 4, y: row * 14 - col * 2 });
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

test('finds the grid from a low angle, where the rows look much closer together than the columns', () => {
    // Where the dice were in a real photo
    const dice = [
        [169, 190], [217, 193], [262, 194], [309, 197], [161, 214], [214, 217], [265, 218], [317, 218],
        [154, 238], [206, 241], [265, 242], [322, 245], [145, 269], [202, 270], [265, 273], [325, 274],
    ].map(([x, y]) => ({ x, y }));
    const window = bestWindow(findGrid(dice), 4);
    assert.strictEqual(window.length, 16);
    window.forEach(({ col, row, die }) => assert.strictEqual(dice.indexOf(die), row * 4 + col));
});

test('tells a missing row of a bigger board from stray marks', () => {
    const board = makeDice(4, 4).map((die, i) => ({ col: i % 4, row: Math.floor(i / 4), die }));
    const extra = (col, row) => ({ col, row, die: {} });
    assert.ok(!isPartOfBigger(board, board));
    assert.ok(!isPartOfBigger([...board, extra(4, 0), extra(1, 4)], board));
    assert.ok(!isPartOfBigger([...board, extra(0, 4), extra(1, 4)], board));
    assert.ok(isPartOfBigger([...board, extra(0, 4), extra(1, 4), extra(3, 4)], board));
});

test('a close-up shows the same places as the whole photo', () => {
    const grid = { n: 4, transform: [50, 8, 100, -3, 25, 200, 0.001, -0.02, 1] };
    for (const photoWidth of [480, 1200, 3000]) {
        const part = findCloseUp(photoWidth, 480, grid, 84);
        assert.ok([part.x, part.y, part.width, part.height].every(Number.isInteger));
        for (const [col, row] of [[0, 0], [4, 0], [2.5, 1], [4, 4]]) {
            const small = gridToImage(grid.transform, col, row);
            const close = gridToImage(part.grid.transform, col, row);
            const zoom = photoWidth / 480;
            assert.ok(Math.abs(part.x + close.x / part.scale - small.x * zoom) < 0.01);
            assert.ok(Math.abs(part.y + close.y / part.scale - small.y * zoom) < 0.01);
        }
        assert.ok(Math.max(part.width, part.height) * part.scale <= 4 * 84 + 0.01);
    }
});
