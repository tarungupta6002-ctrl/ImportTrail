// Capture the Studio dependency graph and its counts for several repositories.
// PLAYWRIGHT_DIR=... PREFIX=before- node evaluation/resolver_fix/graph_screenshots.mjs REPO [REPO ...]
// Needs the API (any) and `npm run dev` running. No model is called.
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(path.join(process.env.PLAYWRIGHT_DIR, 'x.js'))('playwright');
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'screenshots');
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome' });

for (const repo of process.argv.slice(2)) {
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  await page.goto('http://127.0.0.1:5173/#studio-graph');
  await page.locator('#repository-path').fill(repo);
  await page.locator('#repository-path').press('Enter');
  await page.locator('.graph-panel .react-flow__node').first().waitFor({ timeout: 90_000 });
  await page.waitForTimeout(1500);
  await page.getByRole('button', { name: 'Fit all' }).click();
  await page.waitForTimeout(800);
  const name = path.basename(repo);
  console.log(name, (await page.locator('.studio-metrics').innerText()).replace(/\s+/g, ' '));
  await page.locator('.studio-metrics').scrollIntoViewIfNeeded();
  await page.screenshot({ path: path.join(out, `${process.env.PREFIX || ''}${name}.png`) });
  await page.close();
}
await browser.close();
