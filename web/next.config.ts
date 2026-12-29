import type { NextConfig } from "next";

// Searches go through app/api/search/route.ts to the Python engine.
const nextConfig: NextConfig = {
  turbopack: { root: __dirname },
  env: { NEXT_PUBLIC_ON_VERCEL: process.env.VERCEL ? "1" : "0" },
};

export default nextConfig;
