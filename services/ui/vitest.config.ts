import { defineConfig } from 'vitest/config';
// eslint-disable-next-line @typescript-eslint/no-unsafe-call
export default defineConfig({
  define: { HAIL_UI_DEV: false },
  test: { environment: 'jsdom', globals: false },
});
