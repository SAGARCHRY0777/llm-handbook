/**
 * Diagram check — does every ```mermaid block parse?
 *
 * The build hands Mermaid source to the browser as-is, and the browser swaps a
 * block it cannot parse for a "Syntax error" bomb. Nothing else in the build
 * or the checks runs the Mermaid parser, so a broken diagram ships with every
 * other gate green. This parses every block with the exact Mermaid build the
 * site imports (the URL is read from site/template.html, so the two cannot
 * drift), inside a headless browser because Mermaid needs a DOM.
 *
 *   node scripts/diagramcheck.mjs
 *
 * Needs network for the CDN and a Chromium-family browser; see browser.mjs.
 */

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { marked } from "marked";
import { launch } from "./browser.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const CONTENT = join(ROOT, "content");

// An unpinned import (mermaid@11) means the live site can pick up a parser
// change that this check never saw.
const template = readFileSync(join(ROOT, "site", "template.html"), "utf8");
const url = /https:\/\/cdn\.jsdelivr\.net\/npm\/mermaid@[^"']+/.exec(template)?.[0];
if (!url || !/mermaid@\d+\.\d+\.\d+\//.test(url)) {
  console.error(`site/template.html must import Mermaid at an exact x.y.z version, found: ${url}`);
  process.exit(1);
}

// marked's own lexer, so a block counts as a diagram exactly when the build
// would render it as one (indented, nested in a list, ~~~ fences).
const blocks = [];
for (const file of readdirSync(CONTENT).filter((f) => f.endsWith(".md"))) {
  const raw = readFileSync(join(CONTENT, file), "utf8");
  marked.walkTokens(marked.lexer(raw), (t) => {
    if (t.type !== "code" || t.lang !== "mermaid") return;
    const at = raw.indexOf(t.raw);
    blocks.push({ where: at < 0 ? file : `${file}:${raw.slice(0, at).split("\n").length}`, src: t.text });
  });
}
if (!blocks.length) {
  console.error("no ```mermaid blocks found in content/ — refusing to pass vacuously");
  process.exit(1);
}

const browser = await launch();
let errors;
try {
  const page = await browser.newPage();
  errors = await page.evaluate(async (u, srcs) => {
    const mermaid = (await import(u)).default;
    const out = [];
    for (let i = 0; i < srcs.length; i++) {
      try {
        await mermaid.parse(srcs[i]);
      } catch (e) {
        out.push([i, String((e && e.message) || e).replace(/\s+/g, " ").slice(0, 300)]);
      }
    }
    return out;
  }, url, blocks.map((b) => b.src));
} finally {
  await browser.close();
}

for (const [i, msg] of errors) console.error(`ERROR  ${blocks[i].where}: ${msg}`);
const counts = `${blocks.length - errors.length}/${blocks.length} diagram(s) parse with ${url.match(/mermaid@[^/]+/)[0]}`;
if (errors.length) {
  console.error(`\nFAILED — ${counts}`);
  process.exit(1);
}
console.log(`ok — ${counts}`);
