// Overview and feature pages of the verified repositories, from the saved replies. No external calls.
// PLAYWRIGHT_DIR=... node evaluation/wiki_live/screenshots.mjs REPOS_DIR
// Needs `evaluation/wiki_ui/serve_mock.py CACHE` over a copy of the run's wiki.sqlite3, and `npm run dev`.
import { mkdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { chromium } = createRequire(path.join(process.env.PLAYWRIGHT_DIR, 'x.js'))('playwright');
const [repos] = process.argv.slice(2);
const out = path.join(path.dirname(fileURLToPath(import.meta.url)), 'out', 'verify1', 'screenshots');
mkdirSync(out, { recursive: true });
// Displayed titles (the model's page names): overview, then the two verified feature pages.
const wanted = {
  'nestjs-boilerplate': ['Project Overview', 'File Management System', 'User Management Module'],
  'nextjs-subscription-payments': ['Project Overview', 'Authentication System', 'Webhook API Routes'],
  valtio: ['Project Overview', 'Website Development Guide', 'Vanilla Utilities Reference'],
};
const browser = await chromium.launch({ channel: 'chrome' });
for (const [name, pages] of Object.entries(wanted)) {
  for (const [size, viewport] of Object.entries({ desktop: { width: 1440, height: 900 }, mobile: { width: 390, height: 844 } })) {
    const context = await browser.newContext({ viewport });
    const page = await context.newPage();
    await page.goto('http://127.0.0.1:5173/#studio-graph');
    await page.locator('#repository-path').fill(path.resolve(repos, name));
    await page.locator('#repository-path').press('Enter');
    await page.getByRole('button', { name: 'Build wiki' }).click({ timeout: 120_000 });
    await page.locator('.wiki-columns').waitFor({ timeout: 120_000 });
    for (const title of size === 'mobile' ? pages.slice(0, 1) : pages) {
      const match = new RegExp(title);
      const select = page.getByRole('combobox', { name: 'Wiki page' });
      if (await select.isVisible()) {
        const value = await select.locator('option').filter({ hasText: match }).first().getAttribute('value');
        await select.selectOption(value);
      } else await page.locator('.wiki-tree button.wiki-topic', { hasText: match }).first().click();
      await page.waitForTimeout(1200);
      await page.locator('.wiki-panel').screenshot({ path: path.join(out, `${name}-${size}-${title.toLowerCase().replaceAll(' ', '-')}.png`) });
      console.log(name, size, title, '|', await page.locator('.wiki-columns article h3, .wiki-columns article h2').first().textContent());
    }
    await context.close();
  }
}
await browser.close();
