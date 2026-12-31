// Run with: node --test tests/*.test.js
const test = require('node:test');
const assert = require('node:assert');
const { turnBoard, addReadings, settledLetter, bestGuess, isFinished } = require('../static/votes.js');

const BOARD = [...'HALEELUNHTWCLLOT'];
const OTHER = [...'LDETOETHMUPNQBYZ'];
const read = (letters, confidence = 0.95) => letters.map(letter => ({ letter, confidence }));
const letters = votes => votes.dice.map(settledLetter).join('');

function addMany(votes, readings, times) {
    for (let i = 0; i < times; i++) votes = addReadings(votes, Math.sqrt(readings.length), readings);
    return votes;
}

test('turns a board clockwise', () => {
    assert.deepStrictEqual(turnBoard([1, 2, 3, 4], 2, 1), [3, 1, 4, 2]);
    assert.deepStrictEqual(turnBoard(BOARD, 4, 4), BOARD);
});

test('settles after three sure readings', () => {
    let votes = addMany(null, read(BOARD), 2);
    assert.ok(!isFinished(votes));
    votes = addMany(votes, read(BOARD), 1);
    assert.ok(isFinished(votes));
    assert.equal(letters(votes), BOARD.join(''));
});

test('unsure readings never settle a die, but are still the best guess', () => {
    const readings = read(BOARD);
    readings[1].confidence = 0.79;
    const votes = addMany(null, readings, 50);
    assert.equal(settledLetter(votes.dice[1]), null);
    assert.equal(bestGuess(votes.dice[1]), 'A');
    assert.ok(!isFinished(votes));
});

test('a die that keeps changing its mind does not settle', () => {
    const wrong = read(BOARD);
    wrong[0].letter = 'N';
    let votes = null;
    for (let i = 0; i < 6; i++) votes = addMany(addMany(votes, read(BOARD), 1), wrong, 1);
    assert.equal(settledLetter(votes.dice[0]), null);
    assert.equal(settledLetter(votes.dice[1]), 'A');
});

test('one wrong reading is outvoted', () => {
    const wrong = read(BOARD);
    wrong[0].letter = 'N';
    const votes = addMany(addMany(null, wrong, 1), read(BOARD), 4);
    assert.equal(settledLetter(votes.dice[0]), 'H');
});

test('follows the board when the phone is turned', () => {
    for (const turns of [1, 2, 3]) {
        const turned = turnBoard(BOARD, 4, turns);
        let votes = addMany(null, read(BOARD), 1);
        assert.equal(votes.turned, 0);
        votes = addMany(votes, read(turned), 1);
        assert.equal(votes.turned, turns);
        votes = addMany(votes, read(turned), 1);
        assert.equal(votes.turned, 0);
        assert.equal(letters(votes), turned.join(''));
    }
});

test('unsure dice are where the last frame saw them', () => {
    const readings = read(BOARD);
    readings[1].confidence = 0.5;
    const votes = addMany(addMany(null, readings, 3), turnBoard(readings, 4, 1), 1);
    const unsure = votes.dice.map((die, i) => (settledLetter(die) ? -1 : i)).filter(i => i >= 0);
    assert.deepStrictEqual(unsure, [7]); // the top row is now the right column
});

test('ignores a single frame that does not match', () => {
    let votes = addMany(null, read(BOARD), 2);
    votes = addMany(votes, read(OTHER), 1);
    votes = addMany(votes, read([...'ABCDEFGHIJKLMNOPRSTUVWXYZ']), 1);
    votes = addMany(votes, read(BOARD), 1);
    assert.equal(letters(votes), BOARD.join(''));
});

test('starts again for a different board', () => {
    const votes = addMany(addMany(null, read(BOARD), 2), read(OTHER), 6);
    assert.equal(letters(votes), OTHER.join(''));
});

test('starts again for a different size', () => {
    const big = [...'ABCDEFGHIJKLMNOPRSTUVWXYZ'];
    const votes = addMany(addMany(null, read(BOARD), 2), read(big), 6);
    assert.equal(votes.n, 5);
    assert.equal(letters(votes), big.join(''));
});
