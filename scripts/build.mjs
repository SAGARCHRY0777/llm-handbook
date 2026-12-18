/**
 * Static site build: content/*.md -> docs/*.html
 *
 * Deliberately small. The content is the product, so the generator stays a
 * single file you can read in one sitting rather than a framework you have to
 * keep upgrading. Adding a page means adding a markdown file; nothing else.
 */

import { readdirSync, readFileSync, writeFileSync, mkdirSync, cpSync, existsSync, rmSync } from "node:fs";
import { join, basename } from "node:path";
import { marked } from "marked";

import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const CONTENT = join(ROOT, "content");
const SITE = join(ROOT, "site");
const OUT = join(ROOT, "docs");

/**
 * docs/ is what gets published, so `status: draft` pages stay out of it, and
 * with them out of the nav, sitemap and search index. `--drafts` puts them
 * back for a local preview (npm run build -- --drafts, then npm run serve).
 * CI rebuilds without them, so a drafts build that gets committed fails the
 * docs/ check.
 */
const DRAFTS = process.argv.includes("--drafts");

/** Modules in reading order. A page declares which one it belongs to. */
const MODULES = [
  { id: "start", title: "Start here" },
  { id: "foundations", title: "LLM foundations" },
  { id: "rag", title: "Retrieval & advanced RAG" },
  { id: "evaluation", title: "Evaluation & judging" },
  { id: "optimization", title: "Inference optimization" },
  { id: "orchestration", title: "Orchestration frameworks" },
  { id: "agents", title: "Agents & safety" },
  { id: "training", title: "Training & adaptation" },
  { id: "operations", title: "Deployment & operations" },
  { id: "business", title: "Market & business" },
  { id: "practice", title: "Practice & interviews" },
  { id: "reference", title: "Reference" },
];

/* ------------------------------------------------------------------ parse */

/** Minimal `key: value` frontmatter. No YAML dependency for six fields. */
function parseFrontmatter(raw) {
  if (!raw.startsWith("---")) return { meta: {}, body: raw };
  const end = raw.indexOf("\n---", 3);
  if (end === -1) return { meta: {}, body: raw };
  const meta = {};
  for (const line of raw.slice(4, end).split("\n")) {
    const match = /^([a-z_]+):\s*(.*)$/i.exec(line.trim());
    if (match) meta[match[1]] = match[2].trim().replace(/^["']|["']$/g, "");
  }
  return { meta, body: raw.slice(end + 4) };
}

function slugify(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, "")
    .trim()
    .replace(/\s+/g, "-");
}

/* -------------------------------------------------------------- rendering */

/**
 * Mermaid blocks are handed to the browser as-is. Rendering them at build time
 * would need a headless browser, which is a lot of machinery for diagrams that
 * also need to re-render when the reader flips the theme.
 */
function makeRenderer(headings) {
  const renderer = new marked.Renderer();
  // Heading ids must be unique per page: a repeated heading (two "Example"s)
  // would otherwise share one id, and anchors and the TOC would hit the first.
  const usedIds = new Map();

  renderer.code = ({ text, lang }) => {
    if (lang === "mermaid") {
      return `<pre class="mermaid">${escapeHtml(text)}</pre>`;
    }
    // A ```widget fence names a calculator in site/widgets.js. The fallback
    // paragraph is what a reader without JavaScript sees, and it points at the
    // code block that computes the same thing -- so nothing is lost, only the
    // slider. widgets.js replaces the whole node when it runs.
    // A ```lab fence names an experiment in site/labs.js. Unlike a widget
    // (which moves a slider over a formula) a lab runs the page's actual
    // algorithm on text the reader types, so the fallback points at the prose
    // rather than at a code block -- there may not be one.
    if (lang === "lab") {
      const name = escapeHtml(text.trim().split(/\s+/)[0]);
      return `<div class="lab" data-lab="${name}">` +
        `<p class="lab__fallback">Interactive experiment \u2014 needs JavaScript.</p></div>`;
    }
    // A ```sim fence names a simulation in site/sims.js. Where a lab is a
    // sandbox you drive, a sim plays a mechanism forward in TIME -- scenario
    // tabs, a step timeline, and a caption that narrates each frame. It earns
    // its place only when the mechanism actually unfolds in stages.
    if (lang === "sim") {
      const name = escapeHtml(text.trim().split(/\s+/)[0]);
      return `<div class="sim" data-sim="${name}">` +
        `<p class="sim__fallback">Interactive simulation — needs JavaScript.</p></div>`;
    }
    if (lang === "widget") {
      const name = escapeHtml(text.trim().split(/\s+/)[0]);
      return `<div class="widget" data-widget="${name}">` +
        `<p class="widget__fallback">Interactive calculator \u2014 needs JavaScript. ` +
        `The code beside it computes the same numbers.</p></div>`;
    }
    const cls = lang ? ` class="language-${lang}"` : "";
    return `<pre class="code"><code${cls}>${escapeHtml(text)}</code></pre>`;
  };

  // A normal function, not an arrow: parseInline needs `this.parser`.
  renderer.heading = function ({ tokens, text, depth }) {
    const plain = text.replace(/<[^>]+>/g, "").replace(/`/g, "");
    const base = slugify(plain);
    const seen = usedIds.get(base) || 0;
    usedIds.set(base, seen + 1);
    const id = seen ? `${base}-${seen}` : base;
    if (depth === 2 || depth === 3) headings.push({ id, text: plain, depth });
    return `<h${depth} id="${id}"><a class="anchor" href="#${id}">#</a>${this.parser.parseInline(tokens)}</h${depth}>`;
  };

  // Tables carry most of the comparison content here, and several are wide.
  // Wrapping each one lets it scroll inside itself instead of the page.
  renderer.table = (token) => {
    const head = token.header.map((c) => `<th>${marked.parseInline(c.text)}</th>`).join("");
    const rows = token.rows
      .map((row) => `<tr>${row.map((c) => `<td>${marked.parseInline(c.text)}</td>`).join("")}</tr>`)
      .join("");
    return `<div class="table-scroll"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  };

  return renderer;
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]
  );
}

/* ------------------------------------------------------------------ build */

/** Author links as `page.md` so they resolve on GitHub; the site serves .html.
 *  Sibling-page links only — anything with a slash or scheme is left alone. */
function siteLinks(md) {
  return md.replace(/\]\(([a-z0-9-]+)\.md(#[^)]*)?\)/gi, (_, p, hash) => `](${p}.html${hash || ""})`);
}

function loadPages() {
  const pages = [];
  for (const file of readdirSync(CONTENT).filter((f) => f.endsWith(".md"))) {
    const raw = readFileSync(join(CONTENT, file), "utf8");
    const { meta, body } = parseFrontmatter(raw);
    const slug = meta.slug || basename(file, ".md");
    const headings = [];
    const html = marked.parse(siteLinks(body), { renderer: makeRenderer(headings), gfm: true });
    pages.push({
      slug,
      file,
      title: meta.title || slug,
      module: meta.module || "start",
      order: Number(meta.order ?? 999),
      summary: meta.summary || "",
      status: meta.status || "draft",
      level: meta.level || "",
      html,
      headings,
      // Plain text drives the search index; markup would swamp it.
      text: body.replace(/```[\s\S]*?```/g, " ").replace(/[#*`>|]/g, " "),
    });
  }
  return pages.sort((a, b) => a.order - b.order || a.title.localeCompare(b.title));
}

function navHtml(pages, current) {
  const parts = [];
  for (const mod of MODULES) {
    const inModule = pages.filter((p) => p.module === mod.id);
    if (!inModule.length) continue;
    parts.push(`<div class="nav-group"><div class="nav-group-title">${mod.title}</div><ul>`);
    for (const page of inModule) {
      const active = page.slug === current ? ' class="active"' : "";
      const badge =
        page.status === "draft" ? '<span class="badge draft">draft</span>' : "";
      parts.push(`<li><a href="${page.slug}.html"${active}>${page.title}${badge}</a></li>`);
    }
    parts.push("</ul></div>");
  }
  return parts.join("");
}

function tocHtml(headings) {
  if (headings.length < 3) return "";
  const items = headings
    .map((h) => `<li class="d${h.depth}"><a href="#${h.id}">${escapeHtml(h.text)}</a></li>`)
    .join("");
  return `<nav class="toc" aria-label="On this page"><div class="toc-title">On this page</div><ul>${items}</ul></nav>`;
}


// ---------------------------------------------------------------------------
// Crawler and share-preview metadata.
//
// The site is static and served from GitHub Pages, so nothing generates these
// at request time -- they are written into every page at build time. Without
// them the pages are reachable but effectively undiscoverable: no canonical
// URL, no sitemap, and every shared link renders as a bare URL.
//
// SITE_URL comes from package.json "homepage" so each handbook has one source
// of truth for its own address.
// ---------------------------------------------------------------------------
const PKG = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8"));
const SITE_URL = (PKG.homepage || "").replace(/\/?$/, "/");

function absUrl(slug) {
  return SITE_URL + (slug === "index" ? "" : slug + ".html");
}

function seoBlock(page, siteName) {
  if (!SITE_URL) return "";
  const url = absUrl(page.slug);
  const title = `${page.title} · ${siteName}`;
  const desc = page.summary || "";
  const jsonLd = {
    "@context": "https://schema.org",
    "@type": "TechArticle",
    headline: page.title,
    description: desc,
    url,
    isPartOf: { "@type": "WebSite", name: siteName, url: SITE_URL },
    inLanguage: "en",
  };
  return [
    `<link rel="canonical" href="${escapeHtml(url)}">`,
    `<meta property="og:type" content="article">`,
    `<meta property="og:site_name" content="${escapeHtml(siteName)}">`,
    `<meta property="og:title" content="${escapeHtml(title)}">`,
    `<meta property="og:description" content="${escapeHtml(desc)}">`,
    `<meta property="og:url" content="${escapeHtml(url)}">`,
    `<meta property="og:image" content="${escapeHtml(SITE_URL + "social-card.png")}">`,
    `<meta property="og:image:width" content="1200">`,
    `<meta property="og:image:height" content="630">`,
    `<meta name="twitter:card" content="summary_large_image">`,
    `<meta name="twitter:image" content="${escapeHtml(SITE_URL + "social-card.png")}">`,
    `<meta name="twitter:title" content="${escapeHtml(title)}">`,
    `<meta name="twitter:description" content="${escapeHtml(desc)}">`,
    `<script type="application/ld+json">${JSON.stringify(jsonLd)}</script>`,
  ].join("\n");
}

function writeSitemap(pages) {
  if (!SITE_URL) return 0;
  const urls = ["index", ...pages.map((p) => p.slug).filter((s) => s !== "index")];
  const body = urls
    .map((slug) =>
      // No <lastmod>: it is optional, and a build-date stamp would change
      // docs/sitemap.xml every calendar day, breaking the staleness gate on
      // every PR. Add a per-page `updated:` frontmatter field if a real
      // modification date is ever wanted here.
      `  <url>\n    <loc>${absUrl(slug)}</loc>\n` +
      `    <changefreq>monthly</changefreq>\n    <priority>${slug === "index" ? "1.0" : "0.8"}</priority>\n  </url>`
    )
    .join("\n");
  writeFileSync(
    join(OUT, "sitemap.xml"),
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${body}\n</urlset>\n`
  );
  writeFileSync(
    join(OUT, "robots.txt"),
    `User-agent: *\nAllow: /\n\nSitemap: ${SITE_URL}sitemap.xml\n`
  );
  return urls.length;
}

function render(template, page, pages) {
  const prevNext = (() => {
    const index = pages.findIndex((p) => p.slug === page.slug);
    const prev = pages[index - 1];
    const next = pages[index + 1];
    const link = (p, rel) =>
      p ? `<a class="pager ${rel}" href="${p.slug}.html"><span>${rel}</span>${p.title}</a>` : "";
    return `<div class="pager-row">${link(prev, "previous")}${link(next, "next")}</div>`;
  })();

  return template
    .replaceAll("{{title}}", escapeHtml(page.title))
    .replaceAll("{{summary}}", escapeHtml(page.summary))
    .replaceAll("{{nav}}", navHtml(pages, page.slug))
    .replaceAll("{{toc}}", tocHtml(page.headings))
    .replaceAll("{{content}}", page.html)
    .replaceAll("{{pager}}", prevNext)
    .replaceAll("{{seo}}", seoBlock(page, "LLM Handbook"))
    .replaceAll("{{slug}}", page.slug);
}

function build() {
  const all = loadPages();
  const pages = DRAFTS ? all : all.filter((p) => p.status !== "draft");
  if (!pages.length) {
    console.error("no content found in content/");
    process.exit(1);
  }

  mkdirSync(OUT, { recursive: true });
  const template = readFileSync(join(SITE, "template.html"), "utf8");

  for (const page of pages) {
    writeFileSync(join(OUT, `${page.slug}.html`), render(template, page, pages));
  }

  // The first page doubles as the site index.
  const home = pages.find((p) => p.slug === "index") || pages[0];
  writeFileSync(join(OUT, "index.html"), render(template, home, pages));

  // Remove HTML whose source markdown is gone. Without this, deleting a page
  // leaves it published forever -- still served, still indexed, and impossible
  // to correct because nothing regenerates it.
  const live = new Set([...pages.map((p) => `${p.slug}.html`), "index.html"]);
  let removed = 0;
  for (const file of readdirSync(OUT).filter((f) => f.endsWith(".html"))) {
    if (!live.has(file)) {
      rmSync(join(OUT, file));
      removed++;
      console.log(`removed orphan: docs/${file}`);
    }
  }

  // Search runs client-side over this index; at handbook scale a prebuilt JSON
  // is faster and simpler than any server.
  writeFileSync(
    join(OUT, "search-index.json"),
    JSON.stringify(
      pages.map((p) => ({
        slug: p.slug,
        title: p.title,
        module: p.module,
        summary: p.summary,
        headings: p.headings.map((h) => h.text),
        text: p.text.replace(/\s+/g, " "),
      }))
    )
  );

  for (const asset of ["style.css", "app.js", "widgets.js", "labs.js", "sims.js", "simdefs.js", "social-card.png"]) {
    if (existsSync(join(SITE, asset))) cpSync(join(SITE, asset), join(OUT, asset));
  }
  // Pages would otherwise run the output through Jekyll and drop _-prefixed paths.
  writeFileSync(join(OUT, ".nojekyll"), "");
  const sitemapCount = writeSitemap(pages);

  const drafts = all.filter((p) => p.status === "draft").length;
  console.log(`built ${pages.length} pages -> docs/  (${drafts} draft${drafts === 1 ? "" : "s"} ${DRAFTS ? "included, preview only: do not commit" : "left out"}, ${removed} orphan${removed === 1 ? "" : "s"} removed)`);
}

build();
