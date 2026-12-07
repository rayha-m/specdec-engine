import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  // Relative asset paths, so the built page works wherever it's served from:
  // Vercel, the FastAPI server itself, or a Colab proxy URL.
  base: "./",
  server: {
    // `npm run dev` forwards API calls to a local server on port 8000, so the
    // page and the API look like one site (no cross-origin setup needed).
    proxy: { "/health": "http://localhost:8000", "/generate": "http://localhost:8000" },
  },
  test: { environment: "node" },
});
