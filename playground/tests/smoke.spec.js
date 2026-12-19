// The playground's promise, end to end in a real browser: Python starts,
// an honest example runs, the cheat is caught, and a link restores a program.
import { test, expect } from "@playwright/test";

async function ready(page) {
  await page.goto("/");
  await expect(page.getByRole("status")).toHaveText(/^Ready/, { timeout: 150_000 });
}

test("cheat_demo is stopped by the look-ahead check", async ({ page }) => {
  await ready(page);
  await page.getByLabel("Example").selectOption("cheat_demo");
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator("#output")).toContainText("error: look-ahead bias", { timeout: 60_000 });
  await expect(page.getByRole("status")).toHaveText("Exit code 1: see below.");
  // ...and the editor underlines the culprit.
  await expect(page.locator(".cm-lintRange-error").first()).toBeVisible();
});

test("an honest example runs and draws its equity curve", async ({ page }) => {
  await ready(page);
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await expect(page.locator("#output")).toContainText("BACKTEST RESULTS");
  await expect(page.locator("#charts polyline")).toHaveCount(1);
});

test("a shared link brings the program back", async ({ page }) => {
  await ready(page);
  await page.getByLabel("Example").selectOption("rigor");
  await page.getByRole("button", { name: "Share" }).click();
  await expect(page).toHaveURL(/#code=[\w-]+$/);
  await page.reload();
  await expect(page.getByRole("status")).toHaveText(/^Ready/, { timeout: 150_000 });
  await expect(page.locator(".cm-content")).toContainText("rigor.qs -- is a backtest's result real");
  await expect(page.getByLabel("Example")).toHaveValue("");
});
