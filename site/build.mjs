// Builds the site into dist/: static files as they are, pages/*.html and content/*.md in the layout.
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { Marked } from "marked";

const here = new URL("./", import.meta.url);
const read = (path) => readFileSync(new URL(path, here), "utf8");
const ORIGIN = "https://vtube.donsb.xyz";
const REPO = "https://github.com/donskyblock/VTUBEStudio-Linux";
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const hash = (path) => createHash("sha256").update(read(path)).digest("hex").slice(0, 8);

const DOCS = [
  ["index", "Getting started"],
  ["avatars", "Avatars and scenes"],
  ["tracking", "Tracking"],
  ["virtual-camera", "Virtual camera"],
  ["troubleshooting", "Troubleshooting"],
  ["phone-protocol", "Phone protocol"],
];

rmSync(new URL("dist", here), { recursive: true, force: true });
cpSync(new URL("static", here), new URL("dist", here), { recursive: true });
mkdirSync(new URL("dist/docs", here), { recursive: true });

const layout = read("pages/_layout.html");
const css = `/style.css?v=${hash("static/style.css")}`;
const js = `/app.js?v=${hash("static/app.js")}`;

function page({ path, title, description, body, kind = "" }) {
  const values = { title: esc(title), description: esc(description), canonical: ORIGIN + path, origin: ORIGIN, repo: REPO, css, js, kind };
  return layout.replace(/\{\{(\w+)\}\}/g, (_, key) => (key === "body" ? body : values[key])).replaceAll("%REPO%", REPO);
}

function markdown(source) {
  const toc = [];
  const seen = new Map();
  const marked = new Marked({
    renderer: {
      heading({ tokens, depth }) {
        const html = this.parser.parseInline(tokens);
        const text = html.replace(/<[^>]+>/g, "").replace(/&\w+;/g, "");
        let id = text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
        const n = seen.get(id) ?? 0;
        seen.set(id, n + 1);
        if (n) id += `-${n}`;
        if (depth === 2) toc.push([id, text]);
        return depth === 1 ? `<h1>${html}</h1>\n` : `<h${depth} id="${id}"><a href="#${id}">${html}</a></h${depth}>\n`;
      },
      code({ text, lang }) {
        const copy = lang === "sh" ? `<button class="copy" data-copy="${esc(text)}">Copy</button>` : "";
        return `<div class="code">${copy}<pre tabindex="0"><code>${esc(text)}</code></pre></div>\n`;
      },
      table(token) {
        const row = (cells, tag) => `<tr>${cells.map((c) => `<${tag}>${this.parser.parseInline(c.tokens)}</${tag}>`).join("")}</tr>`;
        return `<div class="table"><table><thead>${row(token.header, "th")}</thead><tbody>${token.rows.map((r) => row(r, "td")).join("")}</tbody></table></div>\n`;
      },
    },
  });
  return { html: marked.parse(source), toc };
}

function frontmatter(source) {
  const match = /^---\n([\s\S]*?)\n---\n/.exec(source);
  const meta = Object.fromEntries((match?.[1] ?? "").split("\n").filter(Boolean).map((l) => [l.slice(0, l.indexOf(":")), l.slice(l.indexOf(":") + 1).trim()]));
  return [meta, match ? source.slice(match[0].length) : source];
}

const urls = ["/", "/about"];
DOCS.forEach(([slug, name], i) => {
  // The protocol page is the file in the repository, so the two can't disagree.
  const [meta, source] =
    slug === "phone-protocol"
      ? [{ title: "Phone protocol", description: "The CBOR-over-TCP format for sending face and body tracking from a phone to VTube Studio for Linux." }, read("../docs/phone-protocol.md")]
      : frontmatter(read(`content/${slug}.md`));
  const { html, toc } = markdown(source);
  const href = (s) => (s === "index" ? "/docs/" : `/docs/${s}`);
  const side = DOCS.map(([s, n]) => `<li><a href="${href(s)}"${s === slug ? ' aria-current="page"' : ""}>${n}</a></li>`).join("");
  const near = [DOCS[i - 1], DOCS[i + 1]].map((d, k) => (d ? `<a href="${href(d[0])}"><small>${k ? "Next" : "Previous"}</small>${d[1]}</a>` : "<span></span>")).join("");
  const contents = toc.length > 1 ? `<nav class="toc" aria-label="On this page"><strong>On this page</strong><ul>${toc.map(([id, t]) => `<li><a href="#${id}">${t}</a></li>`).join("")}</ul></nav>` : "";
  const body = `<div class="docs"><nav class="side" aria-label="Docs"><ul>${side}</ul></nav><main id="main" class="prose">${html}<nav class="near" aria-label="More docs">${near}</nav></main>${contents}</div>`;
  writeFileSync(new URL(`dist/docs/${slug}.html`, here), page({ path: href(slug), title: `${meta.title} · VTube Studio for Linux`, description: meta.description, body, kind: "is-docs" }));
  urls.push(href(slug));
});

{
  const [meta, source] = frontmatter(read("content/about.md"));
  writeFileSync(new URL("dist/about.html", here), page({ path: "/about", title: `${meta.title} · VTube Studio for Linux`, description: meta.description, body: `<main id="main" class="prose solo">${markdown(source).html}</main>`, kind: "is-docs" }));
}
for (const name of readdirSync(new URL("pages", here)).filter((n) => !n.startsWith("_"))) {
  const [meta, body] = frontmatter(read(`pages/${name}`));
  writeFileSync(new URL(`dist/${name}`, here), page({ path: name === "index.html" ? "/" : `/${name.replace(".html", "")}`, ...meta, body }));
}
writeFileSync(new URL("dist/sitemap.xml", here), `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls.map((u) => `<url><loc>${ORIGIN}${u}</loc></url>`).join("\n")}\n</urlset>\n`);
console.log(`Built ${urls.length + 1} pages.`);
