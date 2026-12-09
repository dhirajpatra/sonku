// Minimal Sonku admin-API client for the Matter bridge. Plain fetch, no deps.
export const pctToLevel = pct => Math.min(254, Math.max(1, Math.round(pct / 100 * 254)));
export const levelToPct = level => Math.min(100, Math.max(0, Math.round(level / 254 * 100)));

export function groupManualCode(digits) {
    const d = String(digits).replace(/\D/g, "");
    return d.length === 11 ? `${d.slice(0, 4)}-${d.slice(4, 7)}-${d.slice(7)}` : String(digits);
}

/** Sonku lives on this machine or LAN: never send that traffic to a web proxy. */
export function ensureDirectLocal() {
    const add = "127.0.0.1,localhost";
    for (const key of ["no_proxy", "NO_PROXY"]) {
        const cur = (process.env[key] || "").split(",").map(s => s.trim()).filter(Boolean);
        for (const host of add.split(",")) if (!cur.includes(host)) cur.push(host);
        process.env[key] = cur.join(",");
    }
}

export class SonkuLink {
    constructor({ base = "http://127.0.0.1:8000", user = "admin", pass = "" } = {}) {
        this.base = String(base).replace(/\/+$/, "");
        this.auth = "Basic " + Buffer.from(`${user}:${pass}`).toString("base64");
    }

    async #call(path, { method = "GET", body = undefined } = {}) {
        const headers = { Authorization: this.auth };
        if (method !== "GET") {
            headers["X-Sonku"] = "1";
            headers["Content-Type"] = "application/json";
        }
        const res = await fetch(this.base + path, {
            method,
            headers,
            body: body === undefined ? undefined : JSON.stringify(body),
            signal: AbortSignal.timeout(5000),
        });
        if (!res.ok) throw new Error(`Sonku answered HTTP ${res.status} for ${path}`);
        return res.headers.get("content-type")?.includes("json") ? res.json() : null;
    }

    /** { volume 0-100, paused bool } or null when Sonku is unreachable. */
    async status() {
        try {
            const s = await this.#call("/api/status");
            return { volume: s?.audio?.volume ?? 100, paused: !!s?.robot?.paused };
        } catch {
            return null;
        }
    }

    async setVolume(pct) {
        await this.#call("/api/audio/volume", { method: "POST", body: { volume: Math.min(100, Math.max(0, Math.round(pct))) } });
    }

    async setPaused(paused) {
        await this.#call(`/api/control/${paused ? "pause" : "resume"}`, { method: "POST" });
    }
}
