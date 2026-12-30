// Cross-origin isolation for a static host (GitHub Pages can't set headers): every response this page and its workers
// get comes back with COOP / COEP, so SharedArrayBuffer and WebAssembly threads work (index.html registers it).
// It also keeps the page and its WebAssembly, so they open without a network (index.html keeps the models).
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", ev => ev.waitUntil(self.clients.claim()));
self.addEventListener("fetch", ev => {
  const r = ev.request;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  const own = r.method === "GET" && r.url.startsWith(self.registration.scope);
  const net = fetch(r).then(res => {
    if (res.status === 0) return res;  // opaque: as it is
    const h = new Headers(res.headers);
    h.set("Cross-Origin-Opener-Policy", "same-origin");
    h.set("Cross-Origin-Embedder-Policy", "require-corp");
    h.set("Cross-Origin-Resource-Policy", "cross-origin");
    const out = new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
    if (own && res.ok) {
      const copy = out.clone();
      ev.waitUntil(caches.open("tinyasr-page").then(c => c.put(r.url, copy)).catch(() => {}));
    }
    return out;
  });
  ev.waitUntil(net.catch(() => {}));  // an answer that comes too late for this visit is kept for the next one
  ev.respondWith(own ? orKept(net, r.url) : net);
});
// the network's answer, or the kept copy when there's none within 3 s
async function orKept(net, url) {
  const first = await Promise.race([net.catch(() => null), new Promise(done => setTimeout(done, 3000))]);
  return first || await caches.match(url).catch(() => null) || net;
}
