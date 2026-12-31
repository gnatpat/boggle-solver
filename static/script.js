// Ask for a big picture. From a low angle the far dice are tiny in the default one.
const constraints = { "video": { "facingMode": "environment", "width": { "ideal": 1600 }, "height": { "ideal": 1200 } } }
const SHORT_SIDE = 480;   // shrink camera frames to this before looking for the board
const CELL_SIZE = 84;     // pixels per die in the straightened board
const HINT_AFTER = 2000;  // ms of looking at a board before pointing out the dice that aren't settled
const CAMERA_WAIT = 3000;  // ms to wait for a picture before opening the camera again
const CAMERA_ATTEMPTS = 3;
const TURN_TIME = 500;     // ms for the letters to swing round by a quarter turn
const GLIDE_TIME = 150;    // ms, roughly, for the mini board to catch up with the real one
const SETTLE_TIME = 400;   // ms for the mini board to become the normal one
const TRAY_TIME = 900;     // ms for the orange tray to stay and then fade, after that
const SLICES = 12;         // in the sides of the dice on the mini board
const DATA_COLLECTION = false;
let predictions = [];
let boardSolved = false;
let foundWords = [];         // [{word, path}] for the words listed under the board
let highlightedEntry = null;
let currentAnimation = null;
let hideKeyboardCallback = null;
let spellingOptions = [];
let sizeOptions = [];
let loadedTries = {};

let stream = null;
let votes = null;
let scanId = 0;              // goes up each time a scan starts or stops, so that old ones know to give up
let boardFirstSeen = null;
let boardLastSeen = null;
let lastFrame = null;        // the latest camera frame, and where the board was in it
let lastGrid = null;
let pose = null;             // how the mini board is tilted now, and where it's heading. See board3d.js
let targetPose = null;

async function startCamera() {
    const id = ++scanId;
    document.querySelector('#start-camera').disabled = true;
    document.querySelector('.snapshot-canvas').style.display = "none";
    document.querySelector('#boggle-board').innerHTML = '';
    document.querySelector('#boggle-board').style.display = "none";
    document.querySelector('#turn-buttons').style.display = "none";
    removeSlices();
    pose = targetPose = null;
    const holder = document.querySelector('#board-holder');
    holder.classList.add('mini');
    document.querySelector('.video-container').append(holder);
    document.querySelector('#results').innerHTML = '';
    document.querySelector('#post-board-controls').style.display = "none";
    document.querySelector('#solve-button-container').style.display = "none";
    clearHighlightedWord();
    foundWords = [];
    boardSolved = false;
    predictions = [];
    votes = null;
    boardFirstSeen = null;
    boardLastSeen = null;

    setScanStatus('Opening the camera...');
    let problem = null;
    try {
        if (!await openCamera(id)) problem = "The camera isn't sending a picture. Try again, or close other apps that use it.";
    } catch (err) {
        console.error("Error accessing camera: ", err);
        problem = "Couldn't open the camera. Check that this page is allowed to use it.";
    }
    if (id !== scanId) return; // stopped while it was opening
    if (problem) {
        stopCamera();
        setScanStatus(problem);
        return;
    }
    setScanStatus('Loading...');
    scanLoop(id);
}

// Phones sometimes open the camera without ever sending a picture, e.g. if it was only just in use.
// Closing it and opening it again can fix that. Returns whether there's a picture.
async function openCamera(id) {
    const video = document.querySelector('.video-preview');
    for (let attempt = 0; attempt < CAMERA_ATTEMPTS && id === scanId; attempt++) {
        const newStream = await navigator.mediaDevices.getUserMedia(constraints);
        if (id !== scanId) {
            newStream.getTracks().forEach(track => track.stop());
            return false;
        }
        stream = newStream;
        video.style.display = "block";
        document.querySelector('#overlay').style.display = "block";
        video.srcObject = stream;
        video.play().catch(err => console.error("Error playing video: ", err));
        const started = performance.now();
        while (id === scanId && performance.now() - started < CAMERA_WAIT) {
            if (video.videoWidth) return true;
            await sleep(50);
        }
        closeStream();
        await sleep(300);
    }
    return false;
}

function closeStream() {
    document.querySelector('.video-preview').srcObject = null;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
}

function setScanStatus(text) {
    document.querySelector('#scan-status').textContent = text;
}

function nextFrame() {
    return new Promise(resolve => requestAnimationFrame(resolve));
}

async function scanLoop(id) {
    const video = document.querySelector('.video-preview');
    const photo = document.createElement('canvas'); // the whole picture
    const frame = document.createElement('canvas'); // a small copy
    while (id === scanId) {
        await nextFrame();
        if (id !== scanId || !video.videoWidth || !window.cv || !cv.Mat || !finderSession || !inferenceSession) continue;
        try {
            await scanFrame(id, video, photo, frame);
        } catch (error) {
            console.error("Error scanning frame:", error);
        }
    }
}

// Look at one frame of the video: find the board, read it, and add it to the votes
async function scanFrame(id, video, photo, frame) {
    photo.width = video.videoWidth;
    photo.height = video.videoHeight;
    photo.getContext('2d').drawImage(video, 0, 0);
    const scale = SHORT_SIDE / Math.min(video.videoWidth, video.videoHeight);
    frame.width = Math.round(video.videoWidth * scale);
    frame.height = Math.round(video.videoHeight * scale);
    const ctx = frame.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(video, 0, 0, frame.width, frame.height);

    const src = cv.imread(frame);
    let grid = null;
    let board = null;
    try {
        grid = await findBoard(src, getChosenSize());
        if (grid) board = straightenPhoto(photo, frame.width, grid, CELL_SIZE);
    } finally {
        src.delete();
    }
    if (id !== scanId) { // stopped while we were looking
        if (board) board.delete();
        return;
    }
    lastFrame = frame;
    lastGrid = grid;
    drawOutline(document.querySelector('#overlay'), frame, grid);
    if (!grid) {
        if (performance.now() - boardLastSeen > 300) document.querySelector('#board-holder').classList.add('lost');
        if (!boardLastSeen || performance.now() - boardLastSeen > 1000) {
            setScanStatus('Point the camera at the board');
        }
        return;
    }

    try {
        const readings = await readBoard(board, grid.n);
        if (id !== scanId) return; // stopped while we were reading
        const before = votes;
        votes = addReadings(votes, grid.n, readings);
        boardLastSeen = performance.now();
        if (votes !== before) boardFirstSeen = boardLastSeen;
        if (votes.turned) turnLetters(votes.turned);
        showVotes();
        showMini(id, getPose(grid.transform, grid.n, frame.width, frame.height));
        markUnsure(document.querySelector('#overlay'), grid);
        if (isFinished(votes)) {
            if (DATA_COLLECTION) sendDice(board, grid.n);
            finishScan();
        }
    } finally {
        board.delete();
    }
}

function drawOutline(canvas, frame, grid) {
    canvas.width = frame.width;
    canvas.height = frame.height;
    if (!grid) return;
    const { n, transform } = grid;
    const ctx = canvas.getContext('2d');
    ctx.strokeStyle = '#2ecc71';
    ctx.lineWidth = 5;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    [[0, 0], [n, 0], [n, n], [0, n]].forEach(([col, row]) => {
        const { x, y } = gridToImage(transform, col, row);
        ctx.lineTo(x, y);
    });
    ctx.closePath();
    ctx.stroke();
}

// Colour in the dice that aren't settled, on top of the picture
function markUnsure(canvas, { n, transform }) {
    if (performance.now() - boardFirstSeen < HINT_AFTER) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'rgba(255, 214, 0, 0.45)';
    ctx.strokeStyle = '#ffd600';
    ctx.lineWidth = 4;
    votes.dice.forEach((die, i) => {
        if (settledLetter(die)) return;
        const col = i % n;
        const row = Math.floor(i / n);
        ctx.beginPath();
        [[0.06, 0.06], [0.94, 0.06], [0.94, 0.94], [0.06, 0.94]].forEach(([dx, dy]) => {
            const { x, y } = gridToImage(transform, col + dx, row + dy);
            ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
    });
}

// Tilt the mini board like the real one
function showMini(id, newPose) {
    document.querySelector('#board-holder').classList.remove('lost');
    targetPose = newPose;
    if (pose) return; // it's already gliding
    pose = newPose;
    addSlices();
    let last = performance.now();
    const glide = now => {
        if (id !== scanId) return;
        pose = movePose(pose, targetPose, 1 - Math.exp(-Math.max(0, now - last) / GLIDE_TIME));
        last = now;
        drawMini();
        requestAnimationFrame(glide);
    };
    glide(last);
}

function drawMini() {
    const board = document.querySelector('#boggle-board');
    board.style.setProperty('--upright', `${-pose.spin}deg`);
    getLayers().forEach(({ element, height }) => {
        element.style.transform = poseTransform(pose, board.offsetWidth, height);
    });
}

// The parts of the mini board from the bottom up, and how high each one is, so that it turns around its middle
function getLayers() {
    const board = document.querySelector('#boggle-board');
    const layers = [...document.querySelectorAll('.board-slice'), board];
    const dieHeight = board.offsetWidth / getBoardSize() * 0.7;
    return layers.map((element, i) => ({ element, height: (i / (layers.length - 1) - 0.5) * dieHeight }));
}

function addSlices() {
    removeSlices();
    const board = document.querySelector('#boggle-board');
    for (let i = 0; i <= SLICES; i++) {
        const slice = document.createElement('div');
        slice.className = i ? 'board-slice' : 'board-slice tray';
        slice.style.gridTemplateColumns = board.style.gridTemplateColumns;
        slice.style.gridTemplateRows = board.style.gridTemplateRows;
        slice.append(...predictions.map(() => document.createElement('div')));
        board.before(slice);
    }
}

function removeSlices() {
    document.querySelectorAll('.board-slice').forEach(slice => slice.remove());
}

// The scan is over, so the mini board becomes the normal one: move it there, and lay it flat
function settleBoard() {
    const holder = document.querySelector('#board-holder');
    const board = document.querySelector('#boggle-board');
    const middle = () => {
        const { left, top, width, height } = holder.getBoundingClientRect();
        return { x: left + width / 2, y: top + height / 2 };
    };
    const from = middle();
    const miniWidth = board.offsetWidth;
    const heights = getLayers().map(layer => layer.height);

    holder.classList.remove('mini', 'lost');
    document.querySelector('#path-canvas').before(holder);
    getLayers().forEach(({ element }) => { element.style.transform = ''; });
    updateFontSizes();
    if (!pose || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        fadeTray();
        return;
    }

    const to = middle();
    const width = board.offsetWidth;
    const scale = miniWidth / width;
    const flat = { leanX: 0, leanY: 0, spin: 0 };
    const options = { duration: SETTLE_TIME, easing: 'ease-in-out', id: 'swing' };
    getLayers().forEach(({ element }, i) => {
        const animation = element.animate([
            { transform: `translate(${from.x - to.x}px, ${from.y - to.y}px) scale(${scale}) ${poseTransform(pose, width, heights[i] / scale)}` },
            { transform: `translate(0px, 0px) scale(1) ${poseTransform(flat, width, 0)}` },
        ], options);
        if (element === board) animation.onfinish = animation.oncancel = fadeTray;
    });
    board.querySelectorAll('.tile-text').forEach(text => {
        text.animate([{ transform: `rotate(${-pose.spin}deg)` }, { transform: 'rotate(0deg)' }], options);
    });
}

// Leave the tray under the letters for a moment, and then fade it out
function fadeTray() {
    const tray = document.querySelector('.board-slice.tray');
    document.querySelectorAll('.board-slice:not(.tray)').forEach(slice => slice.remove());
    if (!tray) return;
    tray.animate([{ opacity: 1 }, { opacity: 1, offset: 0.4 }, { opacity: 0 }], TRAY_TIME).onfinish = () => tray.remove();
}

// Show the letters so far on the mini board
function showVotes() {
    if (predictions.length !== votes.dice.length) {
        predictions = votes.dice.map(() => null);
        renderBoard();
    }
    document.querySelector('#boggle-board').classList.add('scanning');
    document.querySelector('#use-this').style.display = "inline-block";
    const waiting = performance.now() - boardFirstSeen > HINT_AFTER;
    const tiles = document.querySelectorAll('.boggle-tile');
    let settledCount = 0;
    votes.dice.forEach((die, i) => {
        const settled = settledLetter(die);
        if (settled) settledCount++;
        setTileText(tiles[i], bestGuess(die), i % votes.n, Math.floor(i / votes.n), votes.n);
        tiles[i].querySelector('.tile-text').classList.toggle('highlight', Boolean(settled));
        tiles[i].classList.toggle('unsure', !settled && waiting);
    });
    if (waiting && settledCount < votes.dice.length) {
        setScanStatus('Tilt the phone a little, so the light moves off the yellow dice');
    } else {
        setScanStatus(`Reading... ${settledCount} of ${votes.dice.length}`);
    }
}

function stopCamera() {
    scanId++;
    closeStream();
    document.querySelector('.video-preview').style.display = "none";
    document.querySelector('#overlay').style.display = "none";
    document.querySelector('#use-this').style.display = "none";
    document.querySelector('#start-camera').disabled = false;
}

// Stop the camera and move on to the board
function finishScan() {
    if (!votes) return;
    stopCamera();
    const snapshot = document.querySelector('.snapshot-canvas');
    drawOutline(snapshot, lastFrame, lastGrid);
    const ctx = snapshot.getContext('2d');
    ctx.globalCompositeOperation = 'destination-over'; // put the picture behind the outline
    ctx.drawImage(lastFrame, 0, 0);
    snapshot.style.display = "block";

    const board = document.querySelector('#boggle-board');
    board.classList.remove('scanning');
    document.querySelector('#turn-buttons').style.display = "flex";
    const unsure = votes.dice.filter(die => !settledLetter(die)).length;
    document.querySelectorAll('.boggle-tile').forEach((tile, i) => {
        tile.querySelector('.tile-text').classList.add('highlight');
        tile.classList.toggle('unsure', !settledLetter(votes.dice[i]));
    });
    setScanStatus(unsure ? 'Check the yellow letters, and tap any that are wrong' : '');

    document.querySelector('#post-board-controls').style.display = "block";
    document.querySelector('#solve-button-container').style.display = "block";
    const solveButton = document.querySelector('#solve-button');
    setSolveButtonState();
    solveButton.onclick = async () => {
        if (!getCurrentTrie()) {
            console.error("Trie not loaded");
            return;
        }
        solveButton.disabled = true;
        solveBoard();
        document.querySelector('#solve-button-container').style.display = "none";
    };
    settleBoard();
    document.querySelector('#boggle-board-container').scrollIntoView({ behavior: "smooth", block: "start", inline: "nearest" });
}

// 4, 5, or null to work it out from the picture
function getChosenSize() {
    return parseInt(document.querySelector('#boggle-size').value) || null;
}

function getBoardSize() {
    return Math.sqrt(predictions.length);
}

function setSolveButtonState() {
    const solveButton = document.querySelector('#solve-button');
    // check if predictions has any nulls
    if (predictions.length === 0 || predictions.includes(null)) {
        solveButton.disabled = true;
    } else {
        solveButton.disabled = false;
    }
}

const canvasToBlob = canvas =>
    new Promise(resolve => canvas.toBlob(resolve, "image/png"));

// Send a photo of each die to the labelling server in main.py
async function sendDice(board, n) {
    const canvas = document.createElement('canvas');
    cv.imshow(canvas, board);
    const formData = new FormData();
    for (let i = 0; i < n * n; i++) {
        const die = document.createElement('canvas');
        die.width = CELL_SIZE;
        die.height = CELL_SIZE;
        die.getContext('2d').drawImage(canvas, -(i % n) * CELL_SIZE, -Math.floor(i / n) * CELL_SIZE);
        formData.append(`cube${i}_raw`, await canvasToBlob(die), `cube${i}_raw.png`);
    }
    await fetch("/upload-images", { method: "POST", body: formData });
}

function setTileText(tile, text, x, y, boardSize) {
    predictions[y * boardSize + x] = text;
    setSolveButtonState();
    const tileText = tile.querySelector('.tile-text');
    tileText.textContent = text;
}

// Turn the letters clockwise by a number of quarter turns, along with everything that says where they are
function turnLetters(turns) {
    const n = getBoardSize();
    const board = document.querySelector('#boggle-board');
    const unsure = [...board.children].map(tile => tile.classList.contains('unsure'));
    const angle = getAngle(board);
    predictions = turnBoard(predictions, n, turns);
    renderBoard();
    turnBoard(unsure, n, turns).forEach((isUnsure, i) => board.children[i].classList.toggle('unsure', isUnsure));
    for (const entry of foundWords) {
        for (let t = 0; t < turns; t++) entry.path = entry.path.map(([x, y]) => [n - 1 - y, x]);
    }
    if (highlightedEntry) highlightWord(highlightedEntry);
    if (pose && stream) {
        // The mini board is following the real one, so it should stay where it is
        pose.spin -= turns * 90;
        addSlices();
        drawMini();
        return;
    }
    removeSlices(); // the tray, if it's still fading
    swingLetters(angle - (turns === 3 ? -1 : turns) * 90); // three turns clockwise is quicker the other way
}

// How far round the board is, in degrees, if it's still swinging from the last turn
function getAngle(board) {
    const { a, b } = new DOMMatrix(getComputedStyle(board).transform);
    return Math.atan2(b, a) * 180 / Math.PI;
}

// The letters are already in their new places. Start them from where they were, and swing them round.
// Each tile turns the other way as the board turns, so that its letter stays upright.
function swingLetters(from) {
    const board = document.querySelector('#boggle-board');
    stopSwinging();
    const swing = (element, angle) => element.animate(
        [{ transform: `rotate(${angle}deg)` }, { transform: 'rotate(0deg)' }],
        { duration: TURN_TIME, easing: 'ease-in-out', id: 'swing' });
    [board, document.querySelector('#path-canvas')].forEach(element => swing(element, from));
    [...board.children].forEach(tile => swing(tile, -from));
}

function stopSwinging() {
    document.getAnimations().filter(animation => animation.id === 'swing').forEach(animation => animation.cancel());
}

function renderBoard() {
    const gridSize = getBoardSize();
    const board = document.querySelector('#boggle-board');
    board.innerHTML = ''; // Clear previous content
    board.style.display = "grid";
    board.style.gridTemplateColumns = `repeat(${gridSize}, 1fr)`;
    board.style.gridTemplateRows = `repeat(${gridSize}, 1fr)`;
    for (let index = 0; index < predictions.length; index++) {
        const prediction = predictions[index];
        const x = index % gridSize;
        const y = Math.floor(index / gridSize);
        const tile = document.createElement('div');
        tile.className = 'boggle-tile';
        tile.id = `tile-${x}-${y}`;
        const tileText = document.createElement('span');
        tileText.className = 'tile-text';
        tileText.classList.add('highlight');
        tileText.id = `tile-text-${x}-${y}`;
        tile.appendChild(tileText);
        setTileText(tile, prediction, x, y, gridSize);
        board.appendChild(tile);
        tile.onclick = () => {
            clearHighlightedWord();
            tileText.textContent = '';
            const keyboardLetterClick = (letter) => {
                setTileText(tile, letter, x, y, gridSize);
                tile.classList.remove('unsure');
                if (!document.querySelector('.boggle-tile.unsure')) setScanStatus('');
                if (boardSolved) {
                    document.querySelector('#results').innerHTML = '';
                    solveBoard();
                }
            };
            const hideKeyboardFunc = () => {
                const val = tileText.textContent;
                if (val.length === 0) {
                    setTileText(tile, predictions[y * gridSize + x], x, y, gridSize);
                }
            };
            openKeyboard(keyboardLetterClick, hideKeyboardFunc);
            // scroll tile into view. Use two requestAnimationFrame to ensure keyboard is shown first
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    tile.scrollIntoView({ behavior: 'smooth', block: 'center', inline: 'center' });
                });
            });
        };
    }

    updateFontSizes();
}

// Set font size based on cell width
function updateFontSizes() {
    for (const cell of document.querySelector('#boggle-board').children) {
        cell.style.fontSize = `${0.7 * cell.offsetWidth}px`; // 70% of cell width
    }
}
window.addEventListener('resize', updateFontSizes);

async function fetchAndDecompressJSON(url) {
    const response = await fetch(url, { cache: 'no-cache' }); // ask whether it has changed
    if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
    }
    const compressedData = await response.arrayBuffer();
    const compressedUint8Array = new Uint8Array(compressedData);
    const decompressedData = pako.ungzip(compressedUint8Array, { to: 'string' });
    return JSON.parse(decompressedData);
}

function getChild(node, char) {
    let currentNode = node;
    for (const c of char) {
        currentNode = currentNode[c];
        if (!currentNode) {
            return null;
        }
    }
    return currentNode;
}

function findAllWords(board, trie, boardSize) {
    const directions = [
        [-1, -1], [-1, 0], [-1, 1],
        [ 0, -1],          [ 0, 1],
        [ 1, -1], [ 1, 0], [ 1, 1]
    ];

    const foundWords = [];

    function search(x, y, currentWord, node, visited, route) {
        const die = board[y][x].toLowerCase();
        // letter may be two letters (e.g. 'qu')
        const childNode = getChild(node, die);
        if (!childNode) {
            return;
        }
        visited.add(`${x},${y}`);
        route.push([x, y]);
        currentWord += die;
        if ('$' in childNode) {
            foundWords.push({ word: currentWord, path: route.slice() });
        }
        for (const [dx, dy] of directions) {
            const newX = x + dx;
            const newY = y + dy;
            if (newX < 0 || newX >= boardSize || newY < 0 || newY >= boardSize) {
                continue;
            }
            if (visited.has(`${newX},${newY}`)) {
                continue
            }
            search(newX, newY, currentWord, childNode, visited, route);
        }
        visited.delete(`${x},${y}`);
        route.pop();
    }

    for (let i = 0; i < boardSize; i++) {
        for (let j = 0; j < boardSize; j++) {
            search(i, j, '', trie, new Set(), []);
        }
    }
    // deduplicate foundWords
    const uniqueWords = {};
    for (const entry of foundWords) {
        if (!(entry.word in uniqueWords)) {
            uniqueWords[entry.word] = entry.path;
        }
    }
    return uniqueWords;
}

function highlightPath(path) {
    if (!path) return;
    stopSwinging(); // so that the path is drawn where the tiles will end up
    // clear previous highlights
    document.querySelectorAll('.tile-text').forEach(tile => {
        tile.classList.remove('highlight');
    });
    path.forEach(([x, y]) => {
        const tile = document.querySelector(`#tile-text-${x}-${y}`);
        if (tile) {
            tile.classList.add('highlight');
        }
    });
    // draw path on canvas
    const canvas = document.querySelector('#path-canvas');
    const board = document.querySelector('#boggle-board');
    canvas.width = board.clientWidth;
    canvas.height = board.clientHeight;
    canvas.style.width = `${board.clientWidth}px`;
    canvas.style.height = `${board.clientHeight}px`;
    canvas.style.position = 'absolute';
    canvas.style.top = `${board.offsetTop}px`;
    canvas.style.left = `${board.offsetLeft}px`;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const color = 'rgba(53, 117, 253, 1)';
    const radius = 8;
    const lastIndex = path.length - 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = 7;
    ctx.lineCap = 'round';
    path.forEach(([x, y], index) => {
        const center = getTileCenter(x, y);
        if (center) {
            const [centerX, centerY] = center;
            if (index === 0) {
                // draw filled in circle at start
                ctx.beginPath();
                ctx.moveTo(centerX + radius, centerY);
                ctx.arc(centerX, centerY, radius, 0, 2 * Math.PI);
                ctx.fillStyle = color;
                ctx.fill();
                ctx.stroke();

                ctx.beginPath();
                // move to center
                ctx.moveTo(centerX, centerY);
            } else {
                ctx.lineTo(centerX, centerY);
                ctx.stroke();
                ctx.beginPath();
                ctx.moveTo(centerX, centerY);
            }
            if (index === lastIndex) {
                ctx.stroke();
                // draw arrowhead
                const [prevX, prevY] = getTileCenter(path[index - 1][0], path[index - 1][1]);
                const angle = Math.atan2(centerY - prevY, centerX - prevX);
                const arrowLength = 15;
                const arrowAngle = Math.PI / 4; // 45 degrees
                ctx.beginPath();
                ctx.moveTo(centerX, centerY);
                ctx.lineTo(centerX - arrowLength * Math.cos(angle - arrowAngle), centerY - arrowLength * Math.sin(angle - arrowAngle));
                ctx.moveTo(centerX, centerY);
                ctx.lineTo(centerX - arrowLength * Math.cos(angle + arrowAngle), centerY - arrowLength * Math.sin(angle + arrowAngle));
                ctx.stroke();
            }
        }
    });
    ctx.stroke();

}

function getTile(x, y) {
    return document.querySelector(`#tile-${x}-${y}`);
}

function getTileTextTag(x, y) {
    return document.querySelector(`#tile-text-${x}-${y}`);
}

function getTileCenter(x, y) {
    const tile = getTile(x, y);
    const board = document.querySelector('#boggle-board');
    if (tile && board) {
        const rect = tile.getBoundingClientRect();
        const boardRect = board.getBoundingClientRect();
        const centerX = rect.left - boardRect.left + rect.width / 2;
        const centerY = rect.top - boardRect.top + rect.height / 2;
        return [centerX, centerY];
    }
    return null;
}

function hidePathCanvas() {
    const canvas = document.querySelector('#path-canvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.style.width = '0px';
    canvas.style.height = '0px';
}

function solveBoard() {
    const gridSize = getBoardSize();
    if (predictions.length !== gridSize * gridSize) {
        console.error("Predictions length does not match grid size");
        return;
    }
    const board = [];
    for (let i = 0; i < gridSize; i++) {
        board.push(predictions.slice(i * gridSize, (i + 1) * gridSize));
    }
    foundWords = Object.entries(findAllWords(board, getCurrentTrie(), gridSize)).map(([word, path]) => ({ word, path }));
    // group by length
    const grouped = {};
    foundWords.forEach(entry => {
        const len = entry.word.length;
        if (!grouped[len]) {
            grouped[len] = [];
        }
        grouped[len].push(entry);
    });
    // sort each group alphabetically
    for (const len in grouped) {
        grouped[len].sort((a, b) => a.word.localeCompare(b.word));
    }
    const sizes = Object.keys(grouped).sort((a, b) => b - a);
    const resultsDiv = document.querySelector('#results');
    resultsDiv.innerHTML = '';
    const template = document.querySelector('#word-length-section');
    const wordEntryTemplate = document.querySelector('#word-entry');
    sizes.forEach(len => {
        const section = template.content.cloneNode(true);
        section.querySelector('.word-length').textContent = `${len} letter words (${grouped[len].length})`;
        const ul = section.querySelector('.word-list');
        grouped[len].forEach(entry => {
            const li = wordEntryTemplate.content.cloneNode(true);
            const wordSpan = li.querySelector('.word');
            wordSpan.textContent = entry.word;
            wordSpan.onclick = () => {
                highlightWord(entry);
            };
            ul.appendChild(li);
        });
        resultsDiv.appendChild(section);
    });
    if (!boardSolved) {
        const boardElement = document.querySelector('#boggle-board-container');
        const topOfBoard = boardElement.getBoundingClientRect().top + window.scrollY;
        window.scrollTo({ top: topOfBoard, behavior: 'smooth' });
    }
    boardSolved = true;
    // scroll results into view
}

function highlightWord(entry) {
    highlightedEntry = entry;
    const path = entry.path;
    const word = entry.word;
    highlightPath(path);
    startAnimation(path);
    document.querySelector('#current-path-info').style.display = 'flex';
    const wordLength = word.length;
    document.querySelector('#highlighted-word').textContent = `${word} (${wordLength})`;
}

function clearHighlightedWord() {
    highlightedEntry = null;
    // highlight all tiles
    document.querySelectorAll('.tile-text').forEach(tile => {
        tile.classList.add('highlight');
    });
    hidePathCanvas();
    if (currentAnimation) {
        currentAnimation.stopped = true;
    }
    document.querySelector('#current-path-info').style.display = 'none';
}

// Simple sleep helper
function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

async function animateWordPath(path, controller, delay = 200, pause = 1000) {
    if (!path || path.length === 0) return;

    await sleep(300); // initial delay before starting

    while (!controller.stopped) {
        // Highlight tiles in order
        for (const [x, y] of path) {
            if (controller.stopped) break;
            const tile = getTileTextTag(x, y);
            tile.classList.add('animation-highlight');
            // remove after slightly longer delay
            window.setTimeout(() => {
                tile.classList.remove('animation-highlight');
            }, 250);
            await sleep(delay);
        }

        if (controller.stopped) break;

        // Keep highlighted for a pause
        await sleep(pause);
        if (controller.stopped) break;
    }

    // Ensure tiles are reset at the end
    for (const [x, y] of path) {
        const tile = getTileTextTag(x, y);
        tile.classList.remove('animation-highlight');
    }
}

function startAnimation(path) {
    // Stop previous animation if any
    if (currentAnimation) {
        currentAnimation.stopped = true;
    }

    // Create new controller for this animation
    const controller = { stopped: false };
    currentAnimation = controller;

    // Start animation
    animateWordPath(path, controller);
}

let startTime = null;
let timerId = null;
const duration = 180;
let pausedTime = null;
let wakeLock = null;
let shouldHaveWakeLock = false;

async function requestWakeLock() {
    if ('wakeLock' in navigator) {
        try {
            wakeLock = await navigator.wakeLock.request('screen');
            shouldHaveWakeLock = true;
            wakeLock.addEventListener('release', () => {
                wakeLock = null;
            });
        } catch (err) {
            console.error(`${err.name}, ${err.message}`);
        }
    } else {
        console.warn('Wake Lock API not supported');
    }
}

async function releaseWakeLock() {
    if (wakeLock) {
        try {
            await wakeLock.release();
            wakeLock = null;
            shouldHaveWakeLock = false;
        } catch (err) {
        }
    }
}

function startTimer(startFromPaused = false) {
    if (startFromPaused) {
        if (!pausedTime) return;
        const pausedDuration = performance.now() - pausedTime;
        startTime += pausedDuration;
        pausedTime = null;
    } else {
        startTime = performance.now();
        pausedTime = null;
    }
    if (timerId) {
        clearInterval(timerId);
    }
    requestWakeLock();
    updateTimer(); // initial call to set immediately
    timerId = setInterval(updateTimer, 100);
    document.querySelector('#reset-timer').style.display = 'inline-block';
    document.querySelector('#pause-timer').style.display = 'inline-block';
    document.querySelector('#start-timer').style.display = 'none';
    document.querySelector('#resume-timer').style.display = 'none';
}

function getDisplayTime(time) {
    const seconds = Math.ceil(time / 1000);
    const minutes = Math.floor(seconds / 60);
    const displaySeconds = seconds % 60;
    return `${minutes}:${displaySeconds.toString().padStart(2, '0')}`;
}

function updateTimer() {
    if (!startTime) return;
    const elapsed = performance.now() - startTime;
    const remaining = Math.max(duration * 1000 - elapsed, 0);
    const displayTime = getDisplayTime(remaining);
    const timeRemainingElement = document.querySelector('#time-remaining');
    const currentDisplay = timeRemainingElement.textContent;
    if (currentDisplay !== displayTime) {
        timeRemainingElement.textContent = displayTime;
    }

    if (remaining <= 0) {
        clearInterval(timerId);
        document.querySelector('#time-remaining').textContent = "Time's up!";
        document.querySelector('#pause-timer').style.display = 'none';
        document.querySelector('#resume-timer').style.display = 'none';
        timerId = null;
        pausedTime = null;
        document.querySelector('#timer-sound').play();
    }
}

function pauseTimer() {
    if (timerId) {
        clearInterval(timerId);
        timerId = null;
        pausedTime = performance.now();
    }
    releaseWakeLock();
    document.querySelector('#pause-timer').style.display = 'none';
    document.querySelector('#resume-timer').style.display = 'inline-block';
}

function resetTimer() {
    pauseTimer();
    startTime = null;
    document.querySelector('#time-remaining').textContent = getDisplayTime(duration * 1000);
    document.querySelector('#reset-timer').style.display = 'none';
    document.querySelector('#pause-timer').style.display = 'none';
    document.querySelector('#resume-timer').style.display = 'none';
    document.querySelector('#start-timer').style.display = 'inline-block';
    pausedTime = null;
    const sound = document.querySelector('#timer-sound');
    sound.currentTime = 0;
    sound.pause();
}

function resumeTimer() {
    if (pausedTime) {
        startTimer(true);
    }
}

function visibilityChange() {
    if (document.visibilityState === 'visible') {
        if (shouldHaveWakeLock && !wakeLock) {
            requestWakeLock();
        }
    } else {
        if (wakeLock) {
            releaseWakeLock();
        }
    }
}

function openKeyboard(letterOnClick, hideKeyboardFunc) {
    const backdrop = document.getElementById('keyboard-backdrop');
    const keyboard = document.getElementById('keyboard');
    backdrop.classList.remove('hidden');
    requestAnimationFrame(() => {
        keyboard.classList.add("show");
        const kbHeight = keyboard.offsetHeight;
        document.body.style.paddingBottom = kbHeight + "px";
        // set animation on document body to match keyboard transition
        document.body.style.transition = "padding-bottom 0s ease";
        requestAnimationFrame(() => {
            equalizeKeyWidths();
        });
    });
    document.querySelectorAll('#keyboard button').forEach(btn => {
        // ignore buttons with id cancel
        if (btn.id === 'cancel') return;
        btn.onclick = () => {
            let value = btn.textContent;
            if (value === 'Q') value = 'Qu';
            letterOnClick(value);
            hideKeyboard();
        };
    });
    hideKeyboardCallback = hideKeyboardFunc;
}

function hideKeyboard() {
    const backdrop = document.getElementById('keyboard-backdrop');
    const keyboard = document.getElementById('keyboard');
    keyboard.classList.remove("show");
    // clear body padding after transition
    document.body.style.transition = "padding-bottom 0.3s ease";
    document.body.style.paddingBottom = null;
    keyboard.addEventListener('transitionend', () => {
        backdrop.classList.add('hidden');
    }, { once: true });
    if (hideKeyboardCallback) {
        hideKeyboardCallback();
        hideKeyboardCallback = null;
    }
}


function equalizeKeyWidths() {
    // find the QWERTY row (10 keys)
    const qwertyRow = document.querySelector('.kb-row.top-row');
    if (!qwertyRow) return;

    const qwertyButtons = qwertyRow.querySelectorAll('button');
    if (qwertyButtons.length === 0) return;

    // measure one button’s width
    const keyWidth = qwertyButtons[0].getBoundingClientRect().width;

    // apply to all buttons
    document.querySelectorAll('#keyboard button').forEach(btn => {
        // ignore buttons with id cancel
        if (btn.id === 'cancel') return;
        // ignore top row buttons
        if (btn.parentElement.classList.contains('top-row')) return;
        // ignore special keys
        if (btn.parentElement.classList.contains('specials')) return;
        btn.style.flex = `0 0 ${keyWidth}px`;
    });

    // if the keyboard is visible, adjust body padding
    const keyboard = document.getElementById('keyboard');
    if (keyboard.classList.contains('show')) {
        const kbHeight = keyboard.offsetHeight;
        document.body.style.paddingBottom = kbHeight + "px";
    }
}

// Sizes for word list size (smaller is more common words, larger is more words)
const SIZE_OPTION_LABELS = [
    'Small',
    'Medium',
    'Large',
    'Extra Large',
    'Gigantic'
]

async function loadTrieMetadata() {
    let metadata;
    try {
        const response = await fetch('tries/metadata.json', { cache: 'no-cache' });
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        metadata = await response.json();
    } catch (error) {
        console.error("Error loading trie metadata:", error);
        return;
    }
    spellingOptions = metadata['spellings'];
    sizeOptions = metadata['sizes'];
    const spellingSelect = document.querySelector('#spelling-select');
    const sizeSelect = document.querySelector('#size-select');
    spellingOptions.forEach(spelling => {
        const option = document.createElement('option');
        // Capitalize first letter
        const displaySpelling = spelling.charAt(0).toUpperCase() + spelling.slice(1);
        option.value = spelling;
        option.textContent = displaySpelling;
        spellingSelect.appendChild(option);
    });
    sizeOptions.forEach((size, index) => {
        const option = document.createElement('option');
        const label = SIZE_OPTION_LABELS[index] || `Size ${size}`;
        option.value = size;
        option.textContent = label;
        sizeSelect.appendChild(option);
    });
    spellingSelect.onchange = trieSelectionChanged;
    sizeSelect.onchange = trieSelectionChanged;
}

async function trieSelectionChanged() {
    const spelling = document.querySelector('#spelling-select').value;
    const size = document.querySelector('#size-select').value;
    const key = `${spelling}_${size}`;
    if (boardSolved) {
        clearHighlightedWord();
        document.querySelector('#results').innerHTML = '';
    }
    if (!loadedTries[key]) {
        await loadTrie(spelling, size);
    }
    if (boardSolved && getCurrentTrie()) {
        solveBoard();
    }
}

async function loadTrie(spelling, size) {
    const spellingSelect = document.querySelector('#spelling-select');
    const sizeSelect = document.querySelector('#size-select');
    spellingSelect.disabled = true;
    sizeSelect.disabled = true;
    console.log("Loading trie:", spelling, size);
    document.querySelector('#loading-indicator').style.display = 'block';
    const trie_file = `tries/${spelling}_${size}.txt.json.gz`;
    try {
        const trieData = await fetchAndDecompressJSON(trie_file);
        loadedTries[`${spelling}_${size}`] = trieData;
    } catch (error) {
        console.error("Error loading trie:", error);
        return null;
    } finally {
        document.querySelector('#loading-indicator').style.display = 'none';
        spellingSelect.disabled = false;
        sizeSelect.disabled = false;
    }
}

async function loadInitialTrie() {
    if (spellingOptions.length === 0 || sizeOptions.length === 0) {
        console.error("No spelling or size options available");
        return null;
    }
    const spelling = spellingOptions[1];
    const middleIndex = Math.floor(sizeOptions.length / 2);
    const size = sizeOptions[middleIndex];
    document.querySelector('#spelling-select').value = spelling;
    document.querySelector('#size-select').value = size;
    console.log("Loading initial trie:", spelling, size);
    return await loadTrie(spelling, size);
}

function getCurrentTrie() {
    const spelling = document.querySelector('#spelling-select').value;
    const size = document.querySelector('#size-select').value;
    return loadedTries[`${spelling}_${size}`];
}

window.addEventListener('resize', equalizeKeyWidths);
equalizeKeyWidths();
document.addEventListener('visibilitychange', visibilityChange);
window.addEventListener('pagehide', () => { if (stream) stopCamera(); }); // so that it's free after a refresh

window.onload = async function () {
    equalizeKeyWidths();
    document.querySelector('#start-camera').onclick = startCamera;
    document.querySelector('#use-this').onclick = finishScan;
    document.querySelector('#clear-path').onclick = clearHighlightedWord;
    document.querySelector('#turn-left').onclick = () => turnLetters(3);
    document.querySelector('#turn-right').onclick = () => turnLetters(1);
    document.querySelector('#start-timer').onclick = function() {
        startTimer();
    }
    document.querySelector('#pause-timer').onclick = pauseTimer;
    document.querySelector('#reset-timer').onclick = resetTimer;
    document.querySelector('#resume-timer').onclick = resumeTimer;
    document.querySelector("#cancel").addEventListener("click", hideKeyboard);
    document.querySelector('#keyboard-backdrop').addEventListener('click', hideKeyboard);

    resetTimer();
    await loadFinder();
    await loadReader();
    await loadTrieMetadata();
    await loadInitialTrie();
}