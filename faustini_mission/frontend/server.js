/**
 * Node.js Frontend Server (Port 3000)
 * Serves static UI from ./public and proxies /api/* requests to FastAPI (Port 8000).
 */

const http = require("http");
const fs = require("fs");
const path = require("path");

const PORT = process.env.PORT || 3000;
const FASTAPI_HOST = process.env.FASTAPI_HOST || "127.0.0.1";
const FASTAPI_PORT = process.env.FASTAPI_PORT || 8001;
const PUBLIC_DIR = path.join(__dirname, "public");

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".svg": "image/svg+xml",
};

function proxyToFastAPI(req, res) {
  const options = {
    hostname: FASTAPI_HOST,
    port: FASTAPI_PORT,
    path: req.url,
    method: req.method,
    headers: { ...req.headers, host: `${FASTAPI_HOST}:${FASTAPI_PORT}` },
  };

  const proxyReq = http.request(options, (proxyRes) => {
    res.writeHead(proxyRes.statusCode || 502, proxyRes.headers);
    proxyRes.pipe(res, { end: true });
  });

  proxyReq.on("error", (err) => {
    res.writeHead(502, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        error: "FastAPI backend unreachable on port " + FASTAPI_PORT,
        details: err.message,
      })
    );
  });

  req.pipe(proxyReq, { end: true });
}

const server = http.createServer((req, res) => {
  if (req.url.startsWith("/api/")) {
    return proxyToFastAPI(req, res);
  }

  let reqPath = req.url.split("?")[0];
  if (reqPath === "/") reqPath = "/index.html";

  const safePath = path.normalize(reqPath).replace(/^(\.\.[/\\])+/, "");
  const filePath = path.join(PUBLIC_DIR, safePath);

  if (!filePath.startsWith(PUBLIC_DIR) || !fs.existsSync(filePath)) {
    res.writeHead(404, { "Content-Type": "text/plain" });
    return res.end("404 Not Found");
  }

  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Node.js Frontend running at http://127.0.0.1:${PORT}`);
  console.log(`Proxying /api/* -> http://${FASTAPI_HOST}:${FASTAPI_PORT}`);
});
