// ================================================================
// Service Worker — Offline Tile & App-Shell Cache
// Caches OpenStreetMap/Carto map tiles and core app shell assets
// so the map and local ML routing UI still load when offline.
// Strategy: cache-first for map tiles, network-first (with cache
// fallback) for app shell & GET API responses.
// ================================================================

const TILE_CACHE = 'fleetopt-tiles-v1';
const APP_CACHE  = 'fleetopt-app-v1';
const PRECACHE_URLS = [
    '/',
    '/api/nodes',
];

const TRANSPARENT_TILE_PNG =
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=';

function isMapTileUrl(url) {
    return (
        url.hostname.endsWith('tile.openstreetmap.org') ||
        url.hostname.includes('basemaps')
    );
}

function isCacheableResponse(resp) {
    return resp && (resp.ok || resp.type === 'opaque');
}

// Install — pre-cache core shell (best-effort) and activate immediately
self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(APP_CACHE)
            .then((cache) => Promise.allSettled(PRECACHE_URLS.map((u) => cache.add(u))))
            .finally(() => self.skipWaiting())
    );
});

// Activate — prune outdated caches and claim all clients immediately
self.addEventListener('activate', (event) => {
    const validCaches = new Set([TILE_CACHE, APP_CACHE]);
    event.waitUntil(
        caches.keys()
            .then((keys) =>
                Promise.all(keys.filter((k) => !validCaches.has(k)).map((k) => caches.delete(k)))
            )
            .then(() => self.clients.claim())
    );
});

// Fetch — cache-first for map tiles, network-first with cache fallback for app GETs
self.addEventListener('fetch', (event) => {
    if (event.request.method !== 'GET') return;

    const url = new URL(event.request.url);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return;

    // 1. Cache-first for map tiles
    if (isMapTileUrl(url)) {
        event.respondWith(
            caches.open(TILE_CACHE).then((cache) =>
                cache.match(event.request).then((cachedResponse) => {
                    if (cachedResponse) {
                        return cachedResponse;
                    }

                    return fetch(event.request)
                        .then((networkResponse) => {
                            if (isCacheableResponse(networkResponse)) {
                                cache.put(event.request, networkResponse.clone());
                            }
                            return networkResponse;
                        })
                        .catch(() =>
                            // Offline and tile not cached — return transparent 1x1 PNG
                            new Response(
                                Uint8Array.from(atob(TRANSPARENT_TILE_PNG), (c) => c.charCodeAt(0)),
                                { headers: { 'Content-Type': 'image/png' } }
                            )
                        );
                })
            )
        );
        return;
    }

    // 2. Network-first (and populate cache) for all other GET requests
    event.respondWith(
        fetch(event.request)
            .then((networkResponse) => {
                if (isCacheableResponse(networkResponse)) {
                    const copy = networkResponse.clone();
                    caches.open(APP_CACHE).then((cache) => cache.put(event.request, copy));
                }
                return networkResponse;
            })
            .catch(() =>
                caches.match(event.request).then((cached) => cached || Response.error())
            )
    );
});
