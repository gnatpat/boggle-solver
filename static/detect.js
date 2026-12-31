// Finds a Boggle board in an image, at any angle.
//
// 1. findDice: a small network trained by finder.py marks the middle of the top of each die.
// 2. fitGrid:  find the 4x4 or 5x5 grid that the most dice sit on.
// 3. straightenBoard: warp the image so that the grid is square again, using OpenCV.

const DIE_SURE = 0.3; // how sure the network has to be that something is a die. fitGrid ignores strays.

let finderSession = null;

async function loadFinder() {
    const response = await fetch('dice_finder.onnx', { cache: 'no-cache' }); // ask whether it has changed
    finderSession = await ort.InferenceSession.create(await response.arrayBuffer());
}

// Returns {n, found, transform} or null. transform is a 3x3 matrix (9 numbers) from grid
// coordinates to image coordinates: the board's corners are (0, 0) and (n, n).
// src is an RGBA cv.Mat. n is 4, 5, or null to work it out.
async function findBoard(src, n = null) {
    return fitGrid(await findDice(src), n);
}

// Returns [{x, y, size}] for the top of each die in src, an RGBA cv.Mat
async function findDice(src) {
    // The network works on half-size images, and needs sides that divide by 16
    const width = Math.round(src.cols / 32) * 16;
    const height = Math.round(src.rows / 32) * 16;
    const small = new cv.Mat();
    cv.resize(src, small, new cv.Size(width, height), 0, 0, cv.INTER_AREA);
    const pixels = small.data;
    const count = width * height;
    // All of the red, then all of the green, then all of the blue
    const input = new Float32Array(3 * count);
    for (let channel = 0; channel < 3; channel++) {
        for (let i = 0; i < count; i++) {
            input[channel * count + i] = pixels[i * 4 + channel] / 255;
        }
    }
    small.delete();
    const scaleX = src.cols / (width / 2);
    const scaleY = src.rows / (height / 2);
    const { output } = await finderSession.run({ input: new ort.Tensor('float32', input, [1, 3, height, width]) });
    const dice = findPeaks(output.data, width / 2, height / 2)
        .map(({ x, y }) => ({ x: x * scaleX, y: y * scaleY }));

    // fitGrid needs to know roughly how big each die is. The gap to the second nearest is a good guess.
    for (const die of dice) {
        const gaps = dice.filter(other => other !== die).map(other => distance(die, other)).sort((a, b) => a - b);
        die.size = (gaps[1] || gaps[0] || 0) * 0.8;
    }
    return dice;
}

// Returns [{x, y}] for each place in the map that's higher than everything next to it
function findPeaks(map, width, height) {
    const peaks = [];
    for (let row = 1; row < height - 1; row++) {
        for (let col = 1; col < width - 1; col++) {
            const value = map[row * width + col];
            if (value < DIE_SURE) continue;
            let isPeak = true;
            let total = 0;
            let x = 0;
            let y = 0;
            for (let dy = -1; dy <= 1; dy++) {
                for (let dx = -1; dx <= 1; dx++) {
                    const other = map[(row + dy) * width + col + dx];
                    // If two next to each other are equal, only the first counts
                    const isEarlier = dy < 0 || (dy === 0 && dx < 0);
                    if (other > value || (other === value && isEarlier)) isPeak = false;
                    total += other;
                    x += other * dx;
                    y += other * dy;
                }
            }
            // The average of the values around it says where between the pixels it is
            if (isPeak) peaks.push({ x: col + 0.5 + x / total, y: row + 0.5 + y / total });
        }
    }
    return peaks;
}

function distance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
}

function nearest(dice, x, y, maxDistance) {
    let best = null;
    for (const die of dice) {
        const d = Math.hypot(die.x - x, die.y - y);
        if (d < maxDistance) {
            best = die;
            maxDistance = d;
        }
    }
    return best;
}

// Start at one die with a guess at the steps to its right-hand neighbour and the one below, and walk
// outwards die by die. The steps are updated on the way, which is what copes with perspective.
// Returns [{col, row, die}], with the starting die at 0, 0.
function walkGrid(dice, start, right, down) {
    const cells = [{ col: 0, row: 0, die: start, right, down }];
    const seenDice = new Set([start]);
    const seenCells = new Set(['0,0']);
    for (let i = 0; i < cells.length; i++) {
        const { col, row, die, right, down } = cells[i];
        for (const [dc, dr] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
            const key = `${col + dc},${row + dr}`;
            if (seenCells.has(key)) continue;
            const sign = dc + dr;
            const step = dc ? right : down;
            const reach = Math.hypot(step.x, step.y) * 0.35;
            const next = nearest(dice, die.x + sign * step.x, die.y + sign * step.y, reach);
            if (!next || seenDice.has(next)) continue;
            // Move our guess halfway towards the step we really took
            const newStep = {
                x: (step.x + sign * (next.x - die.x)) / 2,
                y: (step.y + sign * (next.y - die.y)) / 2,
            };
            seenDice.add(next);
            seenCells.add(key);
            cells.push({
                col: col + dc,
                row: row + dr,
                die: next,
                right: dc ? newStep : right,
                down: dr ? newStep : down,
            });
        }
    }
    return cells;
}

// Find the n x n window with the most dice in it. Every outside edge must have at least half its dice.
function bestWindow(cells, n) {
    let best = null;
    const cols = cells.map(c => c.col);
    const rows = cells.map(c => c.row);
    for (let left = Math.min(...cols); left <= Math.max(...cols) - n + 1; left++) {
        for (let top = Math.min(...rows); top <= Math.max(...rows) - n + 1; top++) {
            const inside = cells
                .map(c => ({ ...c, col: c.col - left, row: c.row - top }))
                .filter(c => c.col >= 0 && c.col < n && c.row >= 0 && c.row < n);
            const edges = [
                inside.filter(c => c.col === 0), inside.filter(c => c.col === n - 1),
                inside.filter(c => c.row === 0), inside.filter(c => c.row === n - 1),
            ];
            if (edges.some(edge => edge.length < n / 2)) continue;
            if (!best || inside.length > best.length) best = inside;
        }
    }
    return best;
}

// Returns {n, found, transform} or null, like findBoard
function fitGrid(dice, n = null) {
    let best = [];
    let bestScore = 0;
    for (const start of dice) {
        const similar = dice.filter(d => d.size > start.size * 0.6 && d.size < start.size * 1.7);
        const steps = similar
            .map(d => ({ x: d.x - start.x, y: d.y - start.y }))
            .filter(step => {
                const length = Math.hypot(step.x, step.y);
                return length > start.size * 0.5 && length < start.size * 2.2;
            });
        for (const right of steps) {
            // Only steps pointing roughly right, so the board comes out the way up it was seen
            if (right.x <= 0 || Math.abs(right.y) > right.x * 1.01) continue;
            for (const down of steps) {
                // A tilted camera changes the angle between right and down, but down is always clockwise of right
                const turn = (right.x * down.y - right.y * down.x) / Math.hypot(right.x, right.y) / Math.hypot(down.x, down.y);
                if (turn < 0.5) continue;
                const cells = walkGrid(similar, start, right, down);
                if (cells.length < 10) continue;
                // Steps that go diagonally reach just as many dice, but they don't make a square
                const inSquare = Math.max(...[5, 4].map(size => (bestWindow(cells, size) || []).length));
                const score = inSquare * 2 - cells.length;
                if (score > bestScore) {
                    best = cells;
                    bestScore = score;
                }
            }
        }
    }

    for (const size of n ? [n] : [5, 4]) {
        const cells = bestWindow(best, size);
        if (!cells || cells.length < size * size * 0.65) continue;
        // Lots of dice left over means this is really a bigger board. Better to say nothing than be wrong.
        if (best.length - cells.length >= 2) continue;
        const transform = findTransform(cells.map(c => ({ col: c.col, row: c.row, x: c.die.x, y: c.die.y })));
        if (transform) return { n: size, found: cells.length, transform };
    }
    return null;
}

function findTransform(cells) {
    const from = cv.matFromArray(cells.length, 1, cv.CV_32FC2, cells.flatMap(c => [c.col + 0.5, c.row + 0.5]));
    const to = cv.matFromArray(cells.length, 1, cv.CV_32FC2, cells.flatMap(c => [c.x, c.y]));
    const columns = Math.max(...cells.map(c => c.col)) - Math.min(...cells.map(c => c.col)) + 1;
    const xs = cells.map(c => c.x);
    const ys = cells.map(c => c.y);
    const step = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / columns;
    const mask = new cv.Mat();
    const matrix = cv.findHomography(from, to, cv.RANSAC, step * 0.15, mask);
    const agreeing = cv.countNonZero(mask);
    const transform = matrix.empty() ? null : Array.from(matrix.data64F);
    [from, to, mask, matrix].forEach(mat => mat.delete());
    return agreeing >= cells.length * 0.75 ? transform : null;
}

// Grid coordinates to image coordinates
function gridToImage(transform, col, row) {
    const [a, b, c, d, e, f, g, h, i] = transform;
    const w = g * col + h * row + i;
    return { x: (a * col + b * row + c) / w, y: (d * col + e * row + f) / w };
}

// Returns a new cv.Mat of just the board, with each die cellSize pixels wide. The caller must delete it.
function straightenBoard(src, grid, cellSize) {
    const { n, transform } = grid;
    const side = n * cellSize;
    const corners = [[0, 0], [n, 0], [n, n], [0, n]].flatMap(([col, row]) => {
        const point = gridToImage(transform, col, row);
        return [point.x, point.y];
    });
    const from = cv.matFromArray(4, 1, cv.CV_32FC2, corners);
    const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, side, 0, side, side, 0, side]);
    const matrix = cv.getPerspectiveTransform(from, to);
    const board = new cv.Mat();
    cv.warpPerspective(src, board, matrix, new cv.Size(side, side));
    [from, to, matrix].forEach(mat => mat.delete());
    return board;
}

// So that the tests can use this from Node
if (typeof module !== 'undefined') {
    module.exports = { findPeaks, walkGrid, bestWindow };
}
