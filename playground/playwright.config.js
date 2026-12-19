// Smoke tests for the built playground (npm run build first).
//
//   npm test                       # Playwright's own Chromium (CI)
//   PW_CHANNEL=chrome npm test     # the Chrome already on this machine
//
// The page downloads Pyodide from jsDelivr, so these need the network.
import { defineConfig } from "@playwright/test";

const port = 4174;

export default defineConfig({
  testDir: "tests",
  timeout: 180_000,
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    channel: process.env.PW_CHANNEL || undefined,
  },
  webServer: {
    command: `python3 -m http.server ${port} --bind 127.0.0.1 --directory dist`,
    url: `http://127.0.0.1:${port}/index.html`,
    reuseExistingServer: false,
  },
});
