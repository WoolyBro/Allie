"use strict";

const path = require("node:path");

const ROOT = path.resolve(__dirname, "..", "..", "..");

// How the tests run Allie: `allie` from PATH (CI installs it), or the
// Python named by ALLIE_PYTHON.
const ALLIE = process.env.ALLIE_PYTHON ? [process.env.ALLIE_PYTHON, "-m", "allie"] : ["allie"];

// A stand-in for Allie that prints `text` after `delay` milliseconds.
function fakeAllie(text, delay = 0) {
  const script = `setTimeout(() => process.stdout.write(${JSON.stringify(text)}), ${delay})`;
  return [process.execPath, "-e", script];
}

module.exports = { ROOT, ALLIE, fakeAllie, example: (name) => path.join(ROOT, "examples", name) };
