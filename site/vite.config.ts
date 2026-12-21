import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The portfolio page. `base: "./"` lets the built page live in any folder, e.g. on GitHub Pages.
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5174, strictPort: true },
});
