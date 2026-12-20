import http from "node:http";
import { readFile } from "node:fs/promises";
import { extname } from "node:path";
const mime = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css",
  ".js": "text/javascript",
  ".wasm": "application/wasm",
  ".gz": "application/octet-stream",
  ".txt": "text/plain",
  ".svg": "image/svg+xml",
};
const root = new URL("../docs/", import.meta.url);
const server = http.createServer(async (req, res) => {
  try {
    let path =
      new URL(req.url, "http://localhost").pathname
        .replace(/^\/phonon\//, "/")
        .slice(1) || "index.html";
    if (path.endsWith("/")) path += "index.html";
    if (
      !/^((31m|40m|small|compare)\/(cpu\/|models\/)?)?[\w.-]+$/.test(path) ||
      !mime[extname(path)]
    )
      throw Error();
    const b = await readFile(new URL(path, root));
    res.writeHead(200, {
      "Content-Type": mime[extname(path)],
      "Content-Length": b.length,
    });
    res.end(b);
  } catch {
    res.writeHead(404);
    res.end();
  }
});
server.listen(Number(process.env.PORT ?? 8080), "127.0.0.1", () =>
  console.log("http://127.0.0.1:" + server.address().port + "/"),
);
