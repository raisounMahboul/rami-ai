// The browser's memory for this page. Inside a frame on another site, some browsers refuse it with an error:
// then the game still works, it only forgets the game when the page is reloaded.
export const storage = {
  get(key: string): string | null {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key: string, value: string) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // not saved
    }
  },
};
