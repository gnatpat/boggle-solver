// Finds a Boggle board in an image, at any angle, using OpenCV.
//
// 1. findBlobs:   look for light blobs the shape of a die.
// 2. fitGrid:     find the 4x4 or 5x5 grid that the most blobs sit on.
// 3. checkEdges:  make sure that the grid is the whole board, and not just part of it.
// 4. straightenBoard: warp the image so that the grid is square again.
//
// From a low angle the fronts of the dice show too, and run into the dice in front. So if the first try
// finds nothing, findBoard tries again in a way that suits that better but is slower.

const THRESHOLDS = [90, 110, 130, 150, 170, 190, 210];
// The fronts are darker than the tops, so only high thresholds separate them
const TILTED_THRESHOLDS = [160, 175, 190, 205, 220, 235];

// Returns {n, found, transform} or null. transform is a 3x3 matrix (9 numbers) from grid
// coordinates to image coordinates: the board's corners are (0, 0) and (n, n).
// src is an RGBA cv.Mat. n is 4, 5, or null to work it out.
function findBoard(src, n = null) {
    const whiteness = getWhiteness(src);
    try {
        const flat = keepBest(findBlobs(whiteness, THRESHOLDS, false));
        const grid = fitGrid(flat, n);
        const checked = grid && (isTilted(grid) ? checkEdges(whiteness, grid, n, flat) : grid);
        return checked || findTiltedBoard(whiteness, n);
    } finally {
        whiteness.delete();
    }
}

function findTiltedBoard(whiteness, n) {
    const blobs = findBlobs(whiteness, TILTED_THRESHOLDS, true);
    let best = null;
    // Scraps from one threshold get in the way of whole dice from another, so look at them one at a time
    for (const threshold of TILTED_THRESHOLDS) {
        const grid = fitGrid(blobs.filter(blob => blob.threshold === threshold), n);
        if (!grid || grid.found < grid.n * grid.n * 0.8) continue;
        const checked = checkEdges(whiteness, grid, n, blobs);
        if (checked && (!best || checked.found / checked.n ** 2 > best.found / best.n ** 2)) best = checked;
    }
    return best;
}

// Divide each pixel by the brightest thing near it, so that dice in shadow come out as bright as the rest.
// Changes the image in place. reach is how far away "near" is, in pixels.
function evenOutLight(image, reach) {
    // The light changes slowly across the image, so a small copy is good enough and much faster
    const SHRINK = 8;
    const size = Math.round(reach / SHRINK) | 1; // must be odd
    const kernel = cv.Mat.ones(size, size, cv.CV_8U);
    const light = new cv.Mat();
    cv.resize(image, light, new cv.Size(Math.round(image.cols / SHRINK), Math.round(image.rows / SHRINK)), 0, 0, cv.INTER_AREA);
    cv.dilate(light, light, kernel);
    cv.GaussianBlur(light, light, new cv.Size(size, size), 0);
    cv.resize(light, light, new cv.Size(image.cols, image.rows));
    cv.divide(image, light, image, 255);
    kernel.delete();
    light.delete();
}

// Dice are white and trays are colourful, so the darkest of R, G and B separates them better than
// brightness does: orange is bright, but has almost no blue in it. The caller must delete the result.
function getWhiteness(src) {
    const channels = new cv.MatVector();
    cv.split(src, channels);
    const [r, g, b] = [channels.get(0), channels.get(1), channels.get(2)];
    const whiteness = new cv.Mat();
    cv.min(r, g, whiteness);
    cv.min(whiteness, b, whiteness);
    [r, g, b, channels].forEach(mat => mat.delete());

    evenOutLight(whiteness, Math.min(src.cols, src.rows) * 0.16);
    return whiteness;
}

// Returns [{x, y, size, score, threshold}] for everything that looks like a die.
// No single threshold suits every die, so the same die can turn up once for each of them.
function findBlobs(whiteness, thresholds, tilted) {
    const shortSide = Math.min(whiteness.cols, whiteness.rows);
    const minSize = shortSide * (tilted ? 0.02 : 0.04);
    const maxSize = shortSide * 0.25;
    const maxStretch = tilted ? 3.5 : 1.7;
    const kernelSize = Math.max(3, Math.round(shortSide / 120));
    const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(kernelSize, kernelSize));
    const thresh = new cv.Mat();
    const contours = new cv.MatVector();
    const hierarchy = new cv.Mat();
    const hull = new cv.Mat();
    const blobs = [];
    for (const threshold of thresholds) {
        cv.threshold(whiteness, thresh, threshold, 255, cv.THRESH_BINARY);
        cv.morphologyEx(thresh, thresh, cv.MORPH_OPEN, kernel); // separate dice that just touch
        cv.findContours(thresh, contours, hierarchy, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE);
        for (let i = 0; i < contours.size(); i++) {
            if (hierarchy.data32S[i * 4 + 3] !== -1) continue; // a hole, e.g. a letter
            const contour = contours.get(i);
            const rect = cv.minAreaRect(contour);
            const area = cv.contourArea(contour);
            cv.convexHull(contour, hull);
            const hullArea = cv.contourArea(hull);
            contour.delete();
            const { width, height } = rect.size;
            const short = Math.min(width, height);
            const long = Math.max(width, height);
            if (short < minSize || long > maxSize || long > short * maxStretch) continue;
            const fill = area / (width * height);
            if (tilted) {
                // Letters reach the edges of a squashed die and take bites out of it, so go by its outline
                if (area < hullArea * 0.35 || hullArea < width * height * 0.6) continue;
            } else if (fill < 0.72) continue;
            blobs.push({
                x: rect.center.x,
                y: rect.center.y,
                size: Math.sqrt(width * height),
                score: fill * short / long,
                threshold,
            });
        }
    }
    [kernel, thresh, contours, hierarchy, hull].forEach(mat => mat.delete());
    return blobs;
}

// Where several blobs are the same die, keep the squarest
function keepBest(blobs) {
    const dice = [];
    for (const blob of [...blobs].sort((a, b) => b.score - a.score)) {
        if (dice.every(die => distance(die, blob) > Math.max(die.size, blob.size) * 0.5)) {
            dice.push(blob);
        }
    }
    return dice;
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

// Does the camera seem to be looking at the board from an angle, so that it's squashed in one direction?
function isTilted({ n, transform }) {
    const middle = gridToImage(transform, n / 2, n / 2);
    const right = gridToImage(transform, n / 2 + 1, n / 2);
    const down = gridToImage(transform, n / 2, n / 2 + 1);
    const [a, b, c, d] = [right.x - middle.x, right.y - middle.y, down.x - middle.x, down.y - middle.y];
    // 1 if the squares are still square, and less the more they're squashed
    return 2 * Math.abs(a * d - b * c) / (a * a + b * b + c * c + d * d) < 0.9;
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

// Places around the edge of a die's top, where letters don't reach
const RIM = [[0.25, 0.25], [0.5, 0.18], [0.75, 0.25], [0.18, 0.5], [0.82, 0.5], [0.25, 0.75], [0.5, 0.82], [0.75, 0.75]];

// How many of those places are white in this cell?
function countWhite(whiteness, transform, col, row) {
    return RIM.filter(([dx, dy]) => {
        const { x, y } = gridToImage(transform, col + dx, row + dy);
        if (x < 0 || y < 0 || x >= whiteness.cols || y >= whiteness.rows) return false;
        return whiteness.ucharPtr(Math.floor(y), Math.floor(x))[0] > 130;
    }).length;
}

// A grid can have missed a row, or have the fronts of the nearest dice as an extra one. So look at the cells
// around it, and move or grow it until there are no more dice past its edges.
// Returns the grid, a better one, or null if it's not clear.
function checkEdges(whiteness, grid, n, blobs) {
    const white = {};
    for (let col = -2; col < grid.n + 2; col++) {
        for (let row = -2; row < grid.n + 2; row++) {
            white[`${col},${row}`] = countWhite(whiteness, grid.transform, col, row);
        }
    }
    const countDice = (size, atLeast, cell) => {
        let count = 0;
        for (let i = 0; i < size; i++) count += white[cell(i).join()] >= atLeast ? 1 : 0;
        return count;
    };
    // Past the edge nearest to the camera there can be fronts of dice, so white there means nothing
    const isNear = (dc, dr) => {
        const middle = gridToImage(grid.transform, grid.n / 2, grid.n / 2);
        const edge = gridToImage(grid.transform, grid.n / 2 + dc, grid.n / 2 + dr);
        return edge.y - middle.y > Math.hypot(edge.x - middle.x, edge.y - middle.y) * 0.4;
    };
    const near = { left: isNear(-1, 0), right: isNear(1, 0), top: isNear(0, -1), bottom: isNear(0, 1) };

    const options = [];
    for (const size of n ? [n] : [4, 5]) {
        for (let left = -1; left + size <= grid.n + 1; left++) {
            for (let top = -1; top + size <= grid.n + 1; top++) {
                const past = (edge, cell) => !near[edge] && countDice(size, 7, cell) >= size * 0.5;
                if (past('left', i => [left - 1, top + i]) || past('right', i => [left + size, top + i])) continue;
                if (past('top', i => [left + i, top - 1]) || past('bottom', i => [left + i, top + size])) continue;
                let count = 0;
                for (let row = 0; row < size; row++) count += countDice(size, 5, i => [left + i, top + row]);
                if (count >= size * size * 0.85) options.push({ size, left, top });
            }
        }
    }
    if (options.length !== 1) return null;
    const { size, left, top } = options[0];
    if (size === grid.n && left === 0 && top === 0) return grid;

    // Fit it again, using the blobs nearest to where the dice should be
    const cells = [];
    for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
            const middle = gridToImage(grid.transform, left + col + 0.5, top + row + 0.5);
            const next = gridToImage(grid.transform, left + col + 0.5, top + row + 1.5);
            const blob = nearest(blobs, middle.x, middle.y, distance(middle, next) * 0.4);
            if (blob) cells.push({ col, row, x: blob.x, y: blob.y });
        }
    }
    const transform = cells.length >= size * size * 0.65 && findTransform(cells);
    return transform ? { n: size, found: cells.length, transform } : null;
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
