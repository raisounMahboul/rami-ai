import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the page runs on port 5173 and passes every /api call on to the Python server.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, strictPort: true, proxy: { "/api": "http://127.0.0.1:8000" } },
});
