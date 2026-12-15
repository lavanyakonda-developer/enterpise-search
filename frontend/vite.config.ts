import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The UI calls /api/*; in development Vite forwards those requests to the FastAPI server.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
