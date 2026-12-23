// Post-build step: inline the JS bundle and CSS into dist/index.html.
// Some embedding browsers (proxy shells, sandboxed previews) refuse external
// <script type="module"> subresources; an inline module script runs everywhere.
import { readFile, writeFile } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const readSync = (p) => readFileSync(p, "utf8");

const dist = join(dirname(fileURLToPath(import.meta.url)), "..", "dist");
let html = await readFile(join(dist, "index.html"), "utf8");

html = html.replace(/<script type="module" crossorigin src="([^"]+)"><\/script>/g, (_, src) => {
  const js = readSync(join(dist, src.replace(/^\.?\//, "")));
  return `<script type="module">\n${js}\n</script>`;
});

html = html.replace(/<link rel="stylesheet" crossorigin href="([^"]+)">/g, (_, href) => {
  const css = readSync(join(dist, href.replace(/^\.?\//, "")));
  return `<style>\n${css}\n</style>`;
});


await writeFile(join(dist, "index.html"), html);
console.log("[inline-dist] inlined bundle into dist/index.html");
