// Reads the letters on a straightened board, using the model trained by model.py

const READER_SIZE = 48; // pixels per die. Must match INPUT_SIZE in model.py
const LETTERS = [...'ABCDEFGHIJKLMNOP', 'Qu', ...'RSTUVWXYZ', 'An', 'Er', 'He', 'In', 'Th'];

let inferenceSession = null;

async function loadReader() {
    const response = await fetch('boggle_cnn.onnx', { cache: 'no-cache' }); // ask whether it has changed
    inferenceSession = await ort.InferenceSession.create(await response.arrayBuffer());
}

// board is an RGBA cv.Mat of n x n dice. Returns [{letter, confidence}], row by row.
async function readBoard(board, n) {
    const side = n * READER_SIZE;
    const small = new cv.Mat();
    cv.resize(board, small, new cv.Size(side, side), 0, 0, cv.INTER_AREA);
    const pixels = small.data;

    // The model wants each die separately, and all of its red, then all of its green, then all of its blue
    const input = new Float32Array(n * n * 3 * READER_SIZE * READER_SIZE);
    let i = 0;
    for (let die = 0; die < n * n; die++) {
        const left = (die % n) * READER_SIZE;
        const top = Math.floor(die / n) * READER_SIZE;
        for (let channel = 0; channel < 3; channel++) {
            for (let y = top; y < top + READER_SIZE; y++) {
                for (let x = left; x < left + READER_SIZE; x++) {
                    input[i++] = pixels[(y * side + x) * 4 + channel] / 255;
                }
            }
        }
    }
    small.delete();

    const tensor = new ort.Tensor('float32', input, [n * n, 3, READER_SIZE, READER_SIZE]);
    const { output } = await inferenceSession.run({ input: tensor });
    const readings = [];
    for (let die = 0; die < n * n; die++) {
        const scores = output.data.slice(die * LETTERS.length, (die + 1) * LETTERS.length);
        const top = Math.max(...scores);
        const total = scores.reduce((sum, score) => sum + Math.exp(score - top), 0);
        readings.push({ letter: LETTERS[scores.indexOf(top)], confidence: 1 / total });
    }
    return readings;
}
