import { defineConfig } from 'vite';

// https://vitejs.dev/config/
export default defineConfig({
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'three-core', test: /three\.core\.js/ },
            { name: 'three-renderer', test: /three\.module\.js/ },
          ],
        },
      },
    },
  },
  server: {
    allowedHosts: [
      // Allow all subdomains of trycloudflare.com
      '.trycloudflare.com'
    ]
  }
});