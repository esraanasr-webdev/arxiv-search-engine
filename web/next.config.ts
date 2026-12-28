import type { NextConfig } from "next";

// The browser talks only to Next.js. Requests to /api are forwarded to the
// Python search engine (src/api.py).
const nextConfig: NextConfig = {
  turbopack: { root: __dirname },
  async rewrites() {
    return [
      { source: "/api/:path*", destination: "http://127.0.0.1:5001/api/:path*" },
    ];
  },
};

export default nextConfig;
